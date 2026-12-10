# Project Progress & ICML Roadmap (`handoff-rl`)

> **Core Aesthetic & Non-Negotiable Principles**:
> 1. **Simple, intuitive, first-principles method + rock-solid experiments.**
> 2. **Zero defensive writing** and **zero ad-hoc / task-specific protocol patches**.
> 3. GitHub repo: `https://github.com/maomaomaommm/handoff-rl` (local: `/Users/luhan/.gemini/antigravity/scratch/handoff-rl`).

---

## 1. Completed Milestones & Exact Empirical Results

### A. Stage 1 Phenomenon Diagnosis ("Silent Handoff Distortion" Proven)
- **`Loong` (200 questions, `Qwen3-8B` worker/orch, independent `Qwen3-32B` judge, 96.01% judge agreement with 8B)**:
  - `Default Pass@1` ($B=200$, avg ~101 tokens): **17.0%** (Financial: **26.4%**, Legal: **15.5%**, Level 1: **52.4%**, Level 2: **13.5%**)
  - `Raw Trace Dump` (131K context, avg 90.7K tokens): **15.5%** (21.0% overflow; 20.9% on non-overflow 158 items)
  - `Frozen-E Oracle` (24 cross-paired teams, exact same frozen evidence): **34.5%** (**+17.5 pp**; Financial **56.0% / +29.7 pp**, Level 2 **50.0% / +36.5 pp**, Signal Yield **29.5%–54.8%**)
- **`MuSiQue` (200 dev questions, $K=4, B=64$, 0% overflow, `Qwen3-32B` judge, 2 min runtime)**:
  - `Default Pass@1`: **19.5%** | `Raw Dump`: **32.5%** | `Frozen-E Oracle`: **46.0%** (**+26.5 pp**; 4-hop: **18.8% → 56.2% / +37.5 pp**, Signal Yield **41.0%–53.1%**)
- **`2WikiMultihopQA` Real Multi-Turn Search Tool Exploration (200 stratified dev questions across 4 types, 430,225-doc open Wikipedia BM25 corpus, `Qwen3-32B` Orchestrator + $K=4$ `Qwen3-8B` Search Workers running up to 3 `<search>` turns [avg 9.00 tool calls & 5,579 raw trace tokens/question, 0% overflow], `Qwen3-32B` judge)**:
  - **Stage 0 Search Exploration (`55.5s` wall-clock, 100% clean plan parse, 0/1,800 fallbacks)**: `any_gold_hit_rate` = **97.5% (195/200)**, `all_gold_hit_rate` = **65.5% (131/200)**, `multi_worker_gold_split_rate` on `bridge_comparison` = **68.75% (33/48)**.
  - **Stage 1 `B=64` Non-Thinking (`92.0` total visible tokens = `60.6×` compression, `0%` empty)**:
    - Overall `/200`: `Default Pass@1` **48.5% (97)** | `Raw Tool-Trace Dump` **56.5% (113, 0% overflow)** | `Frozen-E Oracle` **68.5% (137, +20.0 pp over Default, +12.0 pp over un-truncated Raw Dump!)** | Signal Yield **37.5%**.
    - `bridge_comparison` `/50`: `Default` **48.0% (24)** | `Raw Dump` **66.0% (33)** | `Frozen-E Oracle` **92.0% (46, +44.0 pp Handoff Gap, +26.0 pp over Raw Dump!)** | Signal Yield **76.0%**.
    - Full-Gold-Hit slice `/131`: `Default` **54.2% (71)** → `Raw Dump` **67.2% (88)** → `Oracle` **71.0% (93, +16.8 pp pure handoff loss)**.
  - **Stage 1 `think384` Private Thinking (`50.3` total visible tokens = `110.9×` compression, `57.0%` empty pre-RL)**:
    - Overall `/200`: `Default` **45.0% (90)** | `Raw Dump` **57.0% (114)** | `Oracle` **68.0% (136, +23.0 pp Gap)** | Signal Yield **40.5%**.

### B. Stage 2 RL & Zero-Shot Cross-Orchestrator Transfer (`Qwen3-8B` LoRA Workers, `Qwen3-32B` Independent Judge)
1. **`Loong` (`financial + legal`, 772 train / 149 held-out test, 60 steps, $K=4, B=200$, non-thinking)**:
   - **8B Orchestrator**: `handoff_grpo_v3` climbed strictly monotonically **20.13% → 26.17%** (+6.04 pp; Level 1+2 **29.79% → 38.30%**, +8.51 pp), while `shared_grpo_v1` oscillated/regressed (**24.16% → 22.82%**; Level 1+2 **32.98%**). Margin: **+3.36 pp** overall, **+5.32 pp** Level 1+2.
   - **Zero-Shot Transfer → `Qwen3-32B` Orchestrator**: Base **24.16%** (L1+2 **32.98%**) | `shared_grpo` **26.17%** (L1+2 **38.30%**) | **`handoff_grpo` 29.53%** (L1+2 **44.68%**, **+11.70 pp** over Base, **+6.38 pp** over Shared; Legal doubled **12.07% → 25.86%**).
   - **Zero-Shot Cross-Family Transfer → `Qwen2.5-72B-Instruct` Orchestrator**: Base **21.5%** (L1+2 **29.8%**) | `shared_grpo` **24.2%** (L1+2 **34.0%**) | **`handoff_grpo` 27.5%** (L1+2 **40.4%**, **+10.6 pp** over Base, **+6.4 pp** over Shared; Legal doubled **8.6% → 17.2%**).
2. **`MuSiQue` (1,000 3-hop + 1,000 4-hop train / 500 dev test, $K=4$, `--worker-thinking --handoff-tokens 384`, 160 steps)**:
   - **Convergence speed (8B Orch)**: At Step 60, `handoff_grpo` **27.2%** vs `shared_grpo` **21.0%** (**+6.2 pp**) vs `judge_gated` **21.6%**; at Step 80, `handoff_grpo` **29.4%** vs `shared_grpo` **23.4%** (**+6.0 pp**). By Step 160 on 8B Orch, both hit the ~27% single-shot 8B synthesis ceiling (`26.4%` vs `27.6%` vs `25.6%`).
   - **Zero-Shot Transfer → `Qwen3-32B` Orchestrator (500 test items)**:
     - Base 8B: **20.0%** (3+4-hop **16.5%**, 4-hop **17.9%**)
     - `judge_gated_grpo` (LEAD-RL, Step 160): **21.8%** (3+4-hop **20.6%**, 4-hop **21.8%**, despite longest visible notes 25.0 tokens & lowest empty rate 2.55%!)
     - `shared_grpo` (Step 80 / 160): **27.4% / 26.8%** (3+4-hop **25.2% / 27.5%**, 4-hop **28.2% / 32.1%** — degraded vs 8B Orch!)
     - **`handoff_grpo` (Step 80 / 160)**: **30.0% / 29.6%** (3+4-hop **28.4% / 30.7%**, 4-hop **30.8% / 35.9%** — doubled Base, beat `shared_grpo` on every slice by +13–14 items, beat LEAD-RL by +39 items / **+7.8 pp**!).
   - *(Note on `MuSiQue -> Qwen2.5-72B` run: 8B server accidentally ran with 131K YaRN instead of native 32K RoPE, tripling empty handoffs from 7.8% → 22.2%; if revisiting 72B on MuSiQue, feed the clean 32K `handoffs.jsonl` from `eval_musique_transfer32b` directly.)*
3. **`2WikiMultihopQA` Real Multi-Turn Search Stage 2 RL (2,000 train / 500 stratified held-out test, 430,225-doc Wikipedia BM25 corpus, 21,611 frozen `<search>` tool calls [`749.6s` total exploration], frozen `Qwen3-32B` Orchestrator & Judge, $K=4, B=64$ non-thinking, `length_overflow_penalty=0.0`, 125 steps = 1 epoch on 4×H200)**:
   - **Wall-clock & De-confounding Mechanism**:
     - Runtime on 4×H200: `Handoff CF` **1h44m47s** (58 teams/item) vs `Handoff Latin` **1h45m10s** (24 teams) vs `Judge-gated (LEAD-RL)` **1h36m23s** vs `Shared` **1h24m41s**. Zero tool calls during RL!
     - Non-zero advantage rate on zero-gold-hit distractor search workers (`/507` groups): **`Handoff CF` 13.41%** (lowest; half of `Latin` **27.02%**, below `Shared` **17.36%** and `Judge-gated` **22.09%**), while using ~50% fewer active training samples/step (`55–65` vs `96–122`) to achieve higher accuracy.
   - **In-Domain `Qwen3-32B` Orchestrator Single-Shot `Pass@1` (500 test items; `32B Raw Tool-Trace Dump` [avg 5,383 tokens, 0% overflow] = `288/500 = 57.60%`)**:
     - `Base` (Step 0, `58.9×` compression): **47.20% (236/500)**
     - `Judge-gated (LEAD-RL)` (Step 100 / 125): **52.80% / 54.20% (271/500)** *(never reached Raw Dump; strong on `bridge_comparison` `71.20%` at s125, but collapsed on `inference` `34.40%`)*
     - `Shared GRPO` (Step 100 / 125): **52.40% / 55.20% (276/500)** *(never reached Raw Dump)*
     - `Handoff Latin` (Step 100 / 125): **59.20% (296) / 57.80% (289)** *(beat Raw Dump)*
     - **`Handoff CF` (Ours, Step 75 / 100 / 125)**: **59.60% (298) / 60.00% (300) / 58.80% (294)** — **BEAT 0%-overflow `Raw Tool-Trace Dump` (`57.60%`) across Steps 75–125 (up to +12 items / +2.40 pp at `22.4×` fewer tokens!), beating `Shared` by +7.60 pp (s100) / +3.60 pp (s125) and `LEAD-RL` by +7.20 pp (s100) / +4.60 pp (s125)**!
   - **Zero-Shot Cross-Family Transfer → `Qwen2.5-72B-Instruct` Orchestrator (500 test items; `72B Raw Dump` = `328/500 = 65.60%`)**:
     - `Base`: **245/500 (49.00%)** | `bridge_comparison`: **60.00%** | `inference`: **28.80%** | Full-Gold `/318`: **54.40%**
     - `Judge-gated (LEAD-RL)` (s75 / s125): **294 (58.80%) → 275 (55.00%)** *(regressed −3.80 pp by s125! Full-Gold `60.38%`)*
     - `Shared GRPO` (s75 / s125): **279 (55.80%) → 287 (57.40%)** *(Full-Gold `64.78%`)*
     - `Handoff Latin` (s75 / s125): **284 (56.80%) → 287 (57.40%)** *(Full-Gold `64.78%`)*
     - **`Handoff CF` (Ours, s75 / s125)**: **304 (60.80%) → 309/500 (61.80%)** — **+12.80 pp (+64 items) over Base, +4.40 pp (+22 items) over BOTH `Shared` & `Latin`, +6.80 pp (+34 items) over `LEAD-RL`!** Beat `72B Raw Dump` on `comparison` (`92.80% vs 87.20%`) and **tied `72B Raw Dump` on `bridge_comparison` (`94/125 = 75.20%`)** at `22.4×` compression!
   - **Anchor Count (`P=1` Single-Anchor C3-style vs `P=2` Multi-Anchor) & Bandwidth Pareto Curve (`B=32, 64, 128` vs `Raw Dump`)**:
     - **Single-Anchor Starvation Proven (`P=1` vs `P=2` at `B=64`, Step 125)**: Single-anchor `P=1` (`29` teams/item, 1h05m) dropped to **55.00% (275/500)** on `32B` (**−3.80 pp / −19 items** below `P=2` `58.80%`) and **56.40% (282/500)** on `72B` (**−5.40 pp / −27 items** below `P=2` `61.80%`), directly confirming parallel multi-hop AND-gate starvation under single-anchor continuation!
     - **Bandwidth Pareto Curve (`P=2`, Step 125)**:
       - `B=32` (`126.7` tokens/item = **`42.5×` compression**, 1h26m): **`57.80%` (289/500)** on `32B` (**STILL beats `32B Raw Dump` `57.60%` at `42.5×` compression!**); **`60.40%` (302/500, +66 items over Base `B=32`)** on `72B`, and **`78.40%` (98/125) on `72B bridge_comparison` (+3.20 pp ABOVE `72B Raw Dump` `75.20%`!)**.
       - `B=64` (`240.1` tokens/item = **`22.4×` compression**, 1h45m): **`58.80%` (peak `60.00%`)** on `32B`; **`61.80%` (309/500)** on `72B` (best overall).
       - `B=128` (`189.0` tokens/item = **`28.5×` compression**, `0.6%` truncation, 1h32m): **`58.60%` (293/500)** on `32B` (also beats `32B Raw Dump`); **`58.00%` (290/500)** on `72B` (showing a tight `B=64` bottleneck acts as a density regularizer against per-token credit dilution).
   - **Verified Server Shared Model Inventory (`/inspire/hdd/global_public/public_models/`)**:
     - `meta-llama/Llama-3.1-8B-Instruct` (cross-family 8B worker backbone), `Qwen/Qwen2.5-3B-Instruct` (small 3B edge worker backbone), `Qwen/Qwen2.5-7B-Instruct`, `Qwen/Qwen3-14B`.

### C. Key Algorithmic Discovery & Verification from $K=8$ Width Scaling (`commit 62460d4`)
- In the initial $K=8$ run (`pairing_mode="latin"`, simultaneous shuffling of all 8 workers with $P=3$ + `--normalize-std`), `handoff_grpo` dropped (`24.60%` vs `shared_grpo` `25.40%` on 32B) and bloated visible reports to `27.44 tokens`.
- **Root cause**: At $K=8$, ~5–6 out of 8 workers hold only distractor paragraphs. Simultaneous shuffling confounded candidate $m$ vs $m'$ with changing teammates (`50.97%` of distractor worker groups received non-zero task-reward advantages).
- **Clean fix (`commit 62460d4`) & Verified $K=8$ Results (`handoff_grpo_cf`, `--pairing-mode counterfactual --rounds 2`, 120 steps)**:
  - **Mechanism verified**: Across 9,308 worker groups without annotated supporting paragraphs, non-zero task-reward signal groups dropped from **50.97%** (`Latin`, 4,744) / **41.50%** (`Shared`) / **41.41%** (`Judge-gated`) down to **18.21%** (`Handoff CF`, 1,695) — a **−32.76 pp** elimination of teammate-confounding noise (the remaining 18.21% under strictly fixed teammates & greedy orchestrator reflects true causal distraction/abstention impact).
  - **Negligible wall-clock overhead**: Evaluating 114 deduplicated counterfactual teams vs 24 Latin teams added only **+16 min (+5.8%)** over 120 steps (`4h56m` vs `4h40m`) thanks to vLLM prefix caching.
  - **Bloat eliminated**: Visible report length compressed from `27.44` (`Latin`) back to **`22.93` tokens** (`2.28%` empty rate).
  - **#1 on $K=8 \to$ `Qwen3-32B` Zero-Shot Transfer (500 test items, Step 120)**:
    - `Base`: **89/500 (17.80%)** | 3+4-hop: **29/218 (13.30%)** | 4-hop: **11/78 (14.10%)**
    - `Judge-gated`: **111/500 (22.20%)** | 3+4-hop: **41/218 (18.81%)** | 4-hop: **16/78 (20.51%)**
    - `Handoff Latin`: **123/500 (24.60%)** | 3+4-hop: **56/218 (25.69%)** | 4-hop: **16/78 (20.51%)**
    - `Shared`: **127/500 (25.40%)** | 3+4-hop: **56/218 (25.69%)** | 4-hop: **19/78 (24.36%)**
    - **`Handoff CF`**: **132/500 (26.40%)** | 3+4-hop: **62/218 (28.44%, +2.75 pp over Shared & Latin, +9.63 pp over Judge-gated)** | 4-hop: **24/78 (30.77% at s80) / 22/78 (28.21% at s120)**.
  - *(Candid note: Across all algorithms on static 20-paragraph `MuSiQue`, $K=8$ remains below $K=4$ [`26.4%` vs `29.0%–30.0%`] because splitting fixed short paragraphs twice as thin adds zero external evidence while halving intra-worker bridge co-occurrence and doubling distractor notes. Thus $K=8$ serves cleanly as our High-Distractor Stress Test & Counterfactual-vs-Latin Attribution Ablation.)*

---

## 2. Next Immediate Tasks for ICML (Target: 70%+ Accept Bar)

1. **[PRIORITY 1 — MUST-HAVE FOR ICML] True Tool-Use Search Exploration Benchmark (`BrowseComp-Plus` / Local Wiki Search on `FRAMES` or `2Wiki`)**:
   - Build Stage 0 local search tool exploration (`Rollout & Freeze` real multi-step search traces $E_1 \dots E_K$ into JSONL + log tool exploration wall-clock cost), run Stage 1 Diagnostic, then run Stage 2 RL (`Handoff CF` vs `Shared` vs `Judge-gated` vs `32B Distillation SFT`). Directly proves the "expensive tool exploration vs cheap handoff resampling" claim.
2. **[PRIORITY 2] Complete Main-Table Baselines (`Loong` `Judge-gated` + `Handoff CF` + Strong-Teacher `32B Distillation SFT` across benchmarks) + Core Ablations**:
   - Distill `Qwen3-32B` single-doc summaries into `Qwen3-8B` LoRA SFT (`scripts/train_sft.py`).
   - Run `Handoff CF` & `Judge-gated` on `Loong` so `Loong`, `MuSiQue`, and `Tool-Search` all have full 5-way comparison (`Base`, `32B SFT`, `Shared`, `Judge-gated`, `Handoff CF`).
   - Bandwidth Pareto curve ($B \in \{32, 64, 128, 256\}$ vs `Raw Dump`) & $P \in \{1, 2, 3\}$ ablation.
4. **[PRIORITY 3] Statistical Rigor & Second Backbone + Behavioral Diagnostic**:
   - 3 seeds (`mean ± std`) on main table + 2nd worker backbone (`Qwen3-4B` or `Llama-3.1-8B`).
   - Query-Adaptive Evidence Selection diagnostic (same document bundle, two different downstream questions → quantify dynamic evidence switching).
