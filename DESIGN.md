# Stage 1 Design: Silent Handoff Distortion Diagnostic

## Goal
Empirically verify and quantify **Silent Handoff Distortion** in Orchestrator–Worker multi-agent systems before launching RL training, by measuring 3 core numbers on the exact same frozen multi-document evidence `E_1 ... E_K`:
1. **Default Handoff (`Pass@1`)**: Each sub-agent reads its assigned documents `E_i` and produces 1 budget-constrained report (`max_tokens=B`, `temperature=0.0`); the Orchestrator answers from the `K` reports.
2. **Raw Trace Dump (No Compression)**: All raw documents `E_1 ... E_K` are concatenated directly into the Orchestrator (respecting model context limit) without sub-agent compression.
3. **Frozen-`E` Resampled & Symmetrically Cross-Paired Oracle**: Freezing `E_1 ... E_K`, each sub-agent samples `M` candidate reports (`n=M`, `temperature=0.9`, `max_tokens=B`, same prompt). We construct `M * P` symmetric random team pairings across the `K` sub-agents and run the Orchestrator on each pairing. We measure:
   - **Oracle Acc on Frozen `E`**: Fraction of examples where at least 1 of the `M * P` pairings succeeds.
   - **Handoff Gap**: `Oracle Acc - Default Acc` (errors where the evidence was already present in `E`, lost purely in the handoff).
   - **RL Signal Yield**: Fraction of examples (and sub-agent groups) with non-zero intra-group advantage variance (neither all-0 nor all-1 across the `M * P` pairings), confirming GRPO will receive clean training signal.

## Project Structure
```text
handoff-rl/
├── AGENTS.md
├── DESIGN.md
├── README.md
├── proposal.md
├── pyproject.toml
├── src/
│   └── handoff_rl/
│       ├── __init__.py
│       ├── data/
│       │   ├── __init__.py
│       │   ├── types.py          # DocumentItem, MultiDocExample
│       │   ├── loong.py          # Exact MozerWang/Loong loader (financial/paper/legal)
│       │   ├── generic_jsonl.py  # Generic multi-doc JSONL loader
│       │   └── partition.py      # Balanced K-way document partitioning across sub-agents
│       ├── llm/
│       │   ├── __init__.py
│       │   └── client.py         # AsyncOpenAI vLLM client (n=M support, retries, semaphore) + MockLLMClient
│       └── diagnostic/
│           ├── __init__.py
│           ├── prompts.py        # Natural, simple prompts (sub-agent, orchestrator, raw-dump, judge)
│           ├── matching.py       # Symmetric randomized matching (M*P pairings) + marginal advantage math
│           ├── evaluator.py      # LLM-as-judge (binary 0/1 + 0-100 optional) + exact-match mode
│           ├── runner.py         # Resumable 4-stage cached pipeline (JSONL checkpoints)
│           └── report.py         # Summary metrics JSON + clean Markdown table (overall & by task/level)
├── scripts/
│   ├── run_diagnostic.py         # Main CLI entrypoint
│   ├── serve_vllm_h200.sh        # 8xH200 vLLM launcher with --enable-prefix-caching
│   └── download_loong.sh         # Helper to fetch MozerWang/Loong dataset
└── tests/
    ├── test_matching.py          # Verify M*P count, exact P appearances per candidate, zero-mean advantage
    ├── test_loong_loader.py      # Verify financial/paper/legal parsing on fixture files
    └── test_diagnostic_e2e.py    # Full offline end-to-end diagnostic run using MockLLMClient
```

## Key Technical Details

### 1. Exact Loong Dataset Compatibility (`src/handoff_rl/data/loong.py`)
Follow `MozerWang/Loong`'s exact document resolution rules:
- Input JSONL (`loong.jsonl`) fields per row: `id`, `type` (`financial` | `paper` | `legal`), `level` (1..4), `set` (optional), `doc` (list of doc names), `instruction`, `question`, `prompt_template`, `answer`, `shuffle_doc` (optional).
- Document lookup under `doc_path / doc_type`:
  - `financial`: if `str(level).strip() != '4'`, match glob `*2024-{doc_name}*.txt`, else `*{doc_name}*.txt`; format header `《{stem.split('-')[-1]}》\n{content}`.
  - `paper`: read `doc_path / 'paper' / doc_name`; title from first line stripped of `#`.
  - `legal`: load cached `doc_path / 'legal' / 'legal.json'`; if `str(level) == '4'` and `'阅读以上判决文书，我将给你若干份判决结果：' in instruction`, use `legal_js[doc_name]['content']`, else `content + result`; header `《判决文书{idx + 1}》\n{content}`.
- Support filtering by `--types`, `--levels`, `--sets`, `--limit`, `--seed`.

### 2. Symmetric Randomized Matching (`src/handoff_rl/diagnostic/matching.py`)
Given `K` sub-agents, each with `M` candidate handoffs `[0, ..., M-1]`, and `P` matching rounds:
- For each round `p in range(P)`:
  - For each sub-agent `i in range(K)`, generate an independent random permutation `perm[i]` of `range(M)` (using seeded RNG).
  - For `m in range(M)`, form team tuple `(perm[0][m], perm[1][m], ..., perm[K-1][m])`.
- Total team evaluations = `M * P` (independent of `K`).
- Mathematical invariant: every candidate `(i, m)` appears in **exactly `P`** team tuples.
- Marginal value of candidate `(i, m)`: `v_hat[i][m] = mean(r_b for all tuples b containing (i, m))`.
- Group-relative advantage: `adv[i][m] = v_hat[i][m] - mean(v_hat[i])`. (If std or variance is 0, advantage is 0.0.)

### 3. Resumable Caching (`src/handoff_rl/diagnostic/runner.py`)
Write separate JSONL files inside `--output-dir`:
- `01_default_handoffs.jsonl`: per-example default handoffs (`K` reports), orchestrator answer, token counts.
- `02_raw_dump.jsonl`: per-example raw dump orchestrator answer, input char/token stats.
- `03_resampled_handoffs.jsonl`: per-example `K x M` candidate reports + token counts (generated with `n=M`, `temperature=0.9`, `max_tokens=B`).
- `04_cross_paired_answers.jsonl`: per-example `M * P` team tuples + orchestrator answers.
- `05_evaluations.jsonl`: per-example binary `0/1` scores for default, raw dump, and all `M * P` pairings, plus computed per-agent advantages and signal yield flags.
- `summary.json` & `summary.md`: clean final report.

### 4. H200 Readiness
- Async concurrency (`--concurrency 64`) so 8xH200 vLLM saturates batch throughput.
- Support separate `--judge-base-url` / `--judge-model` (defaulting to the same vLLM endpoint if omitted) and `--eval-mode judge|exact`.
- Support `--strip-thinking` option for Qwen3 thinking tags (`<think>...</think>`) when extracting final handoff / final answer if needed, while cleanly keeping default non-thinking mode (`extra_body={"chat_template_kwargs": {"enable_thinking": False}}` configurable via `--disable-thinking`).
