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
