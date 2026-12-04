# Stage 2 Design: Handoff-Attribution GRPO & Fair Baselines

## Goal
Implement a clean, minimal, apples-to-apples RL training pipeline on frozen multi-document evidence `E_1 ... E_K` to improve **single-shot (`temp=0.0`, Pass@1) sub-agent handoff quality** under a hard token budget `B` (default 200), comparing three credit-assignment algorithms under the exact same setup:
1. **`handoff_grpo` (Ours)**: Same-evidence `n=M` candidate sampling + `M * P` symmetric random team matchings scored by the **frozen base Orchestrator** -> exact marginal value `v_hat[i][m]` and group-centered advantage `v_hat[i][m] - mean(v_hat[i])`.
2. **`shared_grpo` (Baseline 1 — Shared Team Advantage)**: `M` aligned team rollouts `(h_1^(m), ..., h_K^(m))` scored by the frozen Orchestrator -> team advantage `r_m - mean(r)` broadcast identically to all `K` workers in team `m`.
3. **`judge_gated_grpo` (Baseline 2 — Single-Report Judge-Gated, LEAD-RL style)**: Same `M` team rollouts and team advantage `A_m = r_m - mean(r)` as `shared_grpo`, gated by an isolated per-report Judge utility score `u_i^(m) in {0, 1}` (seeing only the question and `h_i^(m)`, not teammates' reports): `u * A_m` if `A_m > 0`, `(1 - u) * A_m` if `A_m < 0`.

## Hard-Budget & Frozen-Orchestrator Principles
- **Frozen Orchestrator**: The Orchestrator ALWAYS uses the base model (never the updated worker LoRA), preventing private protocol drift and enabling zero-shot cross-orchestrator transfer.
- **Hard Bandwidth Budget**: Enforce `max_tokens=B` on worker handoffs. **Zero continuous brevity bonus inside budget `B`** (preventing GRPO length collapse). Optional `--length-overflow-penalty` (default `0.0`) applies *only* when `finish_reason == "length"`.
- **Unnormalized Group-Centered Advantage (Default)**: `adv = v_hat - mean(v_hat)` (Dr.GRPO / RLOO style, avoids amplifying noise on near-zero variance groups), with optional `--normalize-std` flag. Zero-variance groups are skipped automatically (zero gradient).

## Server Architecture (Flexible 4xH200 or 8xH200)
Target container environment: Python 3.12, `torch 2.11+cu130` (native PyTorch `sdpa` attention—no `flash_attn` required), `transformers 5.8`, `accelerate 1.13`, `vllm 0.20`, plus `peft` (pure-Python install).
- **Rollout & Synthesis Server (vLLM)**: Runs base model (`Qwen/Qwen3-8B`, TP=2 on 2xH200) with `--enable-prefix-caching --enable-lora` and `VLLM_ALLOW_RUNTIME_LORA_UPDATING=True`.
  - Frozen Orchestrator queries `model=<base_model>`.
  - Sub-agent queries `model=<current_lora_name>` (or `<base_model>` at step 0), hot-swapped via vLLM's `/v1/load_lora_adapter` and `/v1/unload_lora_adapter` HTTP endpoints after each RL step—zero server restarts!
- **Independent Judge Server (optional separate vLLM)**: e.g. `Qwen3-32B` (TP=2 on 2xH200, `MAX_MODEL_LEN=8192`) via `--judge-base-url` & `--judge-model`.
- **GRPO Policy Trainer (`torchrun` DDP or single-GPU)**: Runs on remaining 1–4xH200 with `bf16` + `attn_implementation="sdpa"` + `gradient_checkpointing` + PEFT LoRA (`r=32, lora_alpha=64`, all linear projections `q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj`).
  - **Memory-Safe Sliced Logits**: Compute completion token log-probabilities **only** on the `<= B` completion tokens (using `logits_to_keep=completion_len + 1` when supported or slicing `hidden_states` before `lm_head`), never materializing full `[seq_len, vocab_size]` logits for 30K-token prompts!
  - **Zero-Memory Reference Logprobs**: Compute `ref_logprobs` via `with torch.no_grad(), model.disable_adapter():` on the exact same base weights!
  - **Unbiased KL Estimator**: `kl = exp(ref_logp - new_logp) - (ref_logp - new_logp) - 1`, GRPO clipped surrogate loss `L = -mean(min(ratio * adv, clip(ratio, 1-eps, 1+eps) * adv) - beta * kl)`.

## New Modules & Files to Add
Keep all existing Stage 1 files working and backwards-compatible! Add:
```text
src/handoff_rl/
├── data/
│   └── splits.py               # Leak-free train/test splitting (exclude test IDs from file or seed/limit)
├── llm/
│   └── client.py               # Extend VLLMClient with optional `model` override per call + `load_lora_adapter` / `unload_lora_adapter`
└── rl/
    ├── __init__.py
    ├── config.py               # RLConfig dataclass (algo, lr, kl_beta, clip_eps, batch_size, steps, etc.)
    ├── attribution.py          # Pure functions for handoff_grpo, shared_grpo, judge_gated_grpo advantages
    ├── rollout.py              # Async rollout collector producing HandoffSample(prompt_messages, completion_text, advantage, metadata)
    ├── loss.py                 # Pure PyTorch GRPO clipped surrogate + Schulman KL + sliced-logits completion logprobs
    ├── trainer.py              # LoRA GRPO training loop (single GPU & torchrun DDP, gradient accumulation, adapter hot-swap, periodic Pass@1 test eval, metrics.jsonl)
    └── eval_pass1.py           # Clean fair Pass@1 evaluator (temp=0.0, 1 handoff/worker, 1 frozen orchestrator call, supports cross-orchestrator transfer via --orchestrator-base-url / --orchestrator-model)

scripts/
├── train_rl.py                 # Main RL training CLI entrypoint
├── eval_handoff.py             # Standalone fair Pass@1 & Cross-Orchestrator Transfer evaluation CLI
└── serve_vllm_rl.sh            # vLLM launcher with --enable-lora --enable-prefix-caching and VLLM_ALLOW_RUNTIME_LORA_UPDATING=True

tests/
├── test_rl_attribution.py      # Unit tests for all 3 algorithms (handoff_grpo, shared_grpo, judge_gated_grpo), gating math, zero-variance skipping
├── test_rl_loss.py             # Offline PyTorch (or pure-math fallback if torch absent on Mac) tests for GRPO loss, clipping, KL >= 0, sliced logits equivalence
└── test_rl_rollout_e2e.py      # End-to-end offline rollout + adapter swap + fair Pass@1 eval test using MockLLMClient
```

## Key Correctness Requirements
1. **Strict Zero Leakage**: `splits.py` must verify `set(train_ids).isdisjoint(set(test_ids))` and raise `ValueError` if any overlap exists.
2. **Exact Tokenization Alignment**: During training, format `(prompt_messages, completion_text)` with `tokenizer.apply_chat_template(..., add_generation_prompt=True)` for the prompt prefix and tokenize `completion_text` (plus EOS if `finish_reason == "stop"`) so loss masks cover **strictly** the completion tokens (mask=0 on all prompt tokens).
3. **Training Prompt Cap**: Support `--max-train-prompt-tokens` (default `32768`) to skip ultra-long single-worker prompts during backward pass (logged in metrics), while NEVER filtering the held-out test set.
4. **Resumability**: Save step checkpoints (`adapters/step_XXXX`, `trainer_state.pt`, `metrics.jsonl`) so training can resume cleanly from `--resume-from`.
5. **Offline Tests on Mac**: All new unit & mock E2E tests must pass on Mac (`PYTHONPATH=src python3 -m unittest`) with zero network calls and graceful skipping/pure-python fallback if `torch`/`peft` aren't installed locally on Mac (if `torch` IS installed locally, run full tensor gradient checks!).
