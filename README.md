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

## Offline tests

```sh
PYTHONPATH=src python3 -m unittest
PYTHONPATH=src python3 -m pytest  # optional, install with python3 -m pip install -e '.[test]'
```

The unittest suite uses the standard library, local fixtures, and `MockLLMClient`.
