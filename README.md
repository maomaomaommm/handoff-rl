# Silent Handoff Distortion Diagnostic

Stage 1 measures how often an orchestrator loses information when it answers from budget-constrained worker reports. It compares default handoffs, a raw document dump, and an oracle over resampled handoff teams on the same frozen evidence for each example. It runs inference and evaluation only.

## Run on vLLM

Install the client on Python 3.10 or newer. Run the launcher in an environment with vLLM and eight H200 GPUs.

```sh
python3 -m pip install -e .
./scripts/download_loong.sh
./scripts/serve_vllm_h200.sh
```

In a second terminal, select an initial set of examples that fit your model's context window.

```sh
python3 scripts/run_diagnostic.py \
  --input data/loong/loong.jsonl --doc-path data/loong/doc \
  --output-dir outputs/loong --types paper --levels 1 --sets 1 \
  --limit 10 --seed 42 --agents 4 --candidates 8 --rounds 3 \
  --handoff-tokens 200 --concurrency 64
```

- `--agents`, `--candidates`, `--rounds`, and `--handoff-tokens` set `K`, `M`, `P`, and `B`. Each worker samples all `M` candidates in one request. Each candidate participates in exactly `P` of the `M × P` team evaluations.
- The main client uses `--base-url`, `--model`, and `OPENAI_API_KEY` (or `--api-key`). Local vLLM defaults to `EMPTY`. The launcher accepts `MODEL`, `MAX_MODEL_LEN`, `HOST`, and additional vLLM flags.
- Judge mode defaults to the main endpoint and model. Set `--judge-base-url` and `--judge-model` for a separate judge. Use `JUDGE_API_KEY` for its credentials and `--judge-score-100` to record optional ratings. `--eval-mode exact` uses whitespace- and case-normalized text equality or checks a structured reference against parsed JSON.
- Thinking is disabled by default for generation. `--no-disable-thinking` allows the model's default behavior and `--strip-thinking` removes Qwen-style tags from returned text. A separate judge endpoint uses its own defaults unless you pass `--judge-disable-thinking`.
- The raw arm uses vLLM's `/tokenize` endpoint to check the full chat prompt plus the answer budget. An oversized example stops the run with its token counts. Increase the model's supported context or select shorter examples. `--max-context-tokens` can impose a lower cap.

The [Loong upstream repository](https://github.com/MozerWang/Loong#evaluate-long-context-llms) documents the original benchmark and document archive. The [Qwen3-8B model card](https://huggingface.co/Qwen/Qwen3-8B#processing-long-texts) documents how to configure its extended context.

## Generic JSONL

Use `--dataset generic --input examples.jsonl`. Each row has an ID, a question, a reference answer, and a list of documents. Documents may be plain strings or objects with `content` and optional `doc_id` and `title`. Optional row fields include `task`, `level`, `set`, `instruction`, and `prompt_template`.

```json
{"example_id":"example-1","question":"What is the revised fee?","answer":"12","documents":[{"title":"Initial notice","content":"The fee was 10."},"The amendment changes the fee to 12."],"task":"comparison","level":1}
```

## Results and resuming

The output directory holds five JSONL checkpoints from `01_default_handoffs.jsonl` through `05_evaluations.jsonl`. Re-run with the same settings and output directory to resume from the first incomplete stage for each example. `summary.json` and `summary.md` summarize the current selection overall, by task type, and by level. Use a new output directory when changing the model, scoring rules, or experiment configuration.

The oracle succeeds if at least one sampled team answers correctly. The handoff gap is oracle accuracy minus default accuracy. Example signal yield counts examples with both successful and failed sampled teams. Agent signal yield counts worker groups whose candidate mean rewards differ.

## Stage 2 worker LoRA training on H200

Stage 2 trains only the workers on frozen evidence. Each worker report has a 200-token budget by default, and the base orchestrator stays frozen. The three algorithms share the same prompts, split, budgets, optimizer, and evaluation protocol.

| `--algo` | Training credit |
| --- | --- |
| `handoff_grpo` | Each candidate's mean reward across balanced random teams, centered within its worker group |
| `shared_grpo` | Centered team reward broadcast to all workers in the aligned team |
| `judge_gated_grpo` | Centered team reward gated by a judge who sees only the question and one report |

Install the optional training extra in the trainer environment. The target stack uses Python 3.12, CUDA 13 PyTorch 2.11, Transformers 5.8, Accelerate 1.13, and PEFT. Serve inference from a vLLM 0.20 environment. The rollout server and trainer need access to the adapter checkpoint directory at the same absolute path. [vLLM runtime LoRA documentation](https://docs.vllm.ai/en/stable/features/lora/)

```sh
python3 -m pip install -e '.[rl]'
./scripts/download_loong.sh

# Rollout and frozen synthesis, on GPUs 0 and 1.
CUDA_VISIBLE_DEVICES=0,1 ./scripts/serve_vllm_rl.sh
```

On eight H200s you can reserve GPUs 2 and 3 for a separate judge and train on GPUs 4–7. In another terminal, start the optional judge.

```sh
CUDA_VISIBLE_DEVICES=2,3 vllm serve Qwen/Qwen3-32B \
  --host 127.0.0.1 --port 8001 --tensor-parallel-size 2 \
  --dtype bfloat16 --max-model-len 8192 --generation-config vllm
```

In the trainer terminal, choose the holdout once and reuse the same dataset filters and split settings for each algorithm. This example reserves 10 examples with seed 42 and uses the remaining examples for training.

```sh
CUDA_VISIBLE_DEVICES=4,5,6,7 torchrun --standalone --nproc-per-node=4 scripts/train_rl.py \
  --input data/loong/loong.jsonl --doc-path data/loong/doc --types paper --levels 1 \
  --test-limit 10 --seed 42 --output-dir outputs/rl/handoff_grpo --algo handoff_grpo \
  --agents 4 --candidates 8 --rounds 3 --handoff-tokens 200 \
  --batch-size 2 --gradient-accumulation-steps 2 --steps 100 --eval-every 10 \
  --judge-base-url http://localhost:8001/v1 --judge-model Qwen/Qwen3-32B
```

On four H200s, use `CUDA_VISIBLE_DEVICES=2 python3 scripts/train_rl.py` for single-GPU training, or `CUDA_VISIBLE_DEVICES=2,3 torchrun --standalone --nproc-per-node=2 scripts/train_rl.py` for DDP. Use the same training options. Omit the two judge endpoint flags to score with the frozen base on the rollout server, or point them at an independent judge. Train each baseline with its own output directory.

- Use `--test-ids path/to/ids.txt` for a fixed holdout. It accepts one ID per line or a `.jsonl` file with `example_id` or `id` fields, including a Stage 1 evaluation checkpoint. `--train-limit` samples from the eligible training examples after removing the holdout.
- Each step collects up to `batch-size × gradient-accumulation-steps` examples. By default, two optimizer updates reuse the same rollout and fixed old-policy logprobs. `--normalize-std` standardizes centered advantages. `--length-overflow-penalty` applies only to reports with a `length` finish reason. `--max-train-prompt-tokens` skips over-cap prompts during training and logs skipped counts.
- Training evaluates the full held-out set before the first step, at `--eval-every` intervals, and at the final step. Example-level JSONL logs live under `rollouts/` and `eval/`. Each `adapters/step_XXXX/` holds the PEFT adapter and `trainer_state.pt`. The run's `metrics.jsonl` records training and Pass@1 metrics.
- Resume with the same settings and `--resume-from outputs/rl/handoff_grpo`. This selects the latest checkpoint and reuses completed rollout or evaluation stages. Increase `--steps` to extend the run.

## Stage 2 Pass@1 and cross-orchestrator transfer

Evaluation takes one greedy handoff from each worker and makes one greedy synthesis call to the frozen orchestrator. Use the same holdout, evidence partition, token budgets, and scorer as in training. Omit `--adapter-path` for the base worker and use a separate output directory for each policy. When `--input` already contains only held-out examples, omit both split flags.

```sh
python3 scripts/eval_handoff.py \
  --input data/loong/loong.jsonl --doc-path data/loong/doc --types paper --levels 1 \
  --test-limit 10 --seed 42 --agents 4 --handoff-tokens 200 \
  --adapter-path outputs/rl/handoff_grpo/adapters/step_0100 \
  --judge-base-url http://localhost:8001/v1 --judge-model Qwen/Qwen3-32B \
  --output-dir outputs/eval/handoff_grpo
```

For zero-shot transfer, add `--orchestrator-base-url http://localhost:8002/v1 --orchestrator-model Qwen/Qwen3-14B` with that model already served, and use a new output directory. The original worker endpoint still serves the same LoRA adapter. Set `ORCHESTRATOR_API_KEY` and `JUDGE_API_KEY` if the respective endpoints require credentials. The rollout launcher defaults to loopback because it enables runtime adapter management.

## Offline tests

```sh
PYTHONPATH=src python3 -m unittest
PYTHONPATH=src python3 -m pytest  # optional, install with python3 -m pip install -e '.[test]'
```

The unittest suite uses the standard library, local fixtures, and `MockLLMClient`.
