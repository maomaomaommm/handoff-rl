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

### C. Key Algorithmic Discovery & Fix from $K=8$ Width Scaling (`commit 62460d4`)
- In the initial $K=8$ run (`pairing_mode="latin"`, simultaneous shuffling of all 8 workers with $P=3$ + `--normalize-std`), `handoff_grpo` dropped (`24.6%` vs `shared_grpo` `25.4%` on 32B) and bloated visible reports to `27.4 tokens`.
- **Root cause**: At $K=8$, 5–6 out of 8 workers hold pure distractors (true causal effect = 0). Simultaneous shuffling across all 8 workers confounded candidate $m$ vs $m'$ with changing teammates; `--normalize-std` amplified that teammate-confounding variance into full `±1~2` fake gradients on all 6 distractor workers.
- **Clean fix (`commit 62460d4`)**: Restored original **Common-Teammate Counterfactual Attribution (`--pairing-mode counterfactual`, default)**: for each of $P$ anchor teams, hold teammates $h_{-i}^{(p)}$ strictly fixed while varying $h_i^{(1..M)}$ (deduplicated evaluations $\le P(1 + K(M-1))$). Distractor workers now get integer-exact constant totals → **exact `0.0` advantage & 0 false gradient**.

---

## 2. Currently Running / Next Immediate Tasks for ICML (Target: 70%+ Accept Bar)

1. **[IN FLIGHT / NEXT ON SERVER] Verify `handoff_grpo_cf` (`--pairing-mode counterfactual --rounds 2`) on $K=8$ (`MuSiQue`)**:
   - Single run (`outputs/rl_musique_k8_think/handoff_grpo_cf`, 120 steps + 32B transfer), comparing directly against already-completed `shared_grpo` (`25.4%`), `judge_gated_grpo` (`22.2%`), and confounded `latin` (`24.6%`).
2. **[PRIORITY 1 — MUST-HAVE FOR ICML] True Tool-Use Search Exploration Benchmark (`BrowseComp-Plus` / Local Wiki Search on `FRAMES` or `2Wiki`)**:
   - Build local search tool exploration stage (`Rollout & Freeze` real multi-step search traces $E_1 \dots E_K$ into JSONL), then run `handoff_grpo` (counterfactual) vs `shared_grpo` vs `judge_gated_grpo` vs `32B Distillation SFT`. Directly substantiates the "expensive tool exploration vs cheap handoff resampling" claim.
3. **[PRIORITY 2] Strong-Teacher Distillation SFT Baseline + Core Ablations**:
   - Distill `Qwen3-32B` single-doc summaries into `Qwen3-8B` LoRA SFT.
   - Bandwidth Pareto curve ($B \in \{32, 64, 128, 256\}$ vs `Raw Dump`) & $P \in \{1, 2, 3\}$ ablation (`counterfactual` vs `latin`).
4. **[PRIORITY 3] Statistical Rigor & Second Backbone + Behavioral Diagnostic**:
   - 3 seeds (`mean ± std`) on main table + 2nd worker backbone (`Qwen3-4B` or `Llama-3.1-8B`).
   - Query-Adaptive Evidence Selection diagnostic (same document bundle, two different downstream questions → quantify dynamic evidence switching).
