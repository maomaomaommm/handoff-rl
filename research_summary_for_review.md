# Research Memo: Handoff-Layer Credit Assignment RL for Orchestrator–Worker Multi-Agent Systems

> **Purpose of this document**: A complete, unvarnished summary of our problem formulation, method, related-work positioning, all completed H200 experiments (both wins and weaknesses), and open strategic decisions for targeting **ICML**.
> **Author's taste / constraints**: Strongly prefer **simple, intuitive, first-principles methods** backed by **rock-solid experiments**. Strictly **no defensive writing** and **no ad-hoc/over-engineered patches**.

---

## 1. Problem & Core Idea

### 1.1 The Bottleneck: Silent Handoff Distortion
In Orchestrator–Worker (hub-and-spoke) multi-agent systems, an orchestrator delegates parallel document-reading or tool-use subtasks to $K$ sub-agents to keep raw noisy context out of the orchestrator's window. While this isolates upstream noise, it introduces a severe bottleneck at the **bottom-up handoff interface** ($\text{Sub-agents} \to \text{Orchestrator}$):
1. **Raw Trace Dumping fails**: Passing full upstream logs/documents ($60\text{K}$–$100\text{K}+$ tokens) back to the orchestrator either overflows the context window or causes severe attention dilution.
2. **Naive Budget-Constrained Summarization causes "Silent Handoff Distortion"**: Under a tight token budget $B$, each sub-agent cannot see what its teammates found. Trained for standalone fluency, base LLMs waste tokens on procedural filler (often hitting mid-sentence truncation) and drop boundary conditions, exact figures, scopes, exceptions, or source conflicts that flip the orchestrator's joint synthesis.

### 1.2 Why Existing Multi-Agent RL Credit Assignment Struggles Here
To train sub-agents for decision-sufficient handoffs using downstream task success ($r \in \{0, 1\}$):
1. **Shared Team Advantage (`shared_grpo`, e.g., WideSeek-R1)**: Broadcasts the same team-level advantage to all $K$ sub-agents, causing high-variance credit/blame smearing.
2. **Single-Report Judge Gating (`judge_gated_grpo`, e.g., LEAD-RL)**: Uses an LLM rubric judge to score each worker's report in isolation to gate team advantage. Fundamentally blind to cross-agent complementarity (bridge entities, cross-source conflicts).
3. **Full-Trajectory Counterfactual Replay (e.g., C3)**: Re-runs downstream tool calls/environment interactions from intermediate points—prohibitively expensive for long-horizon agent workflows.

### 1.3 Our Method: Judge-Free Handoff-Attribution GRPO (`handoff_grpo`)
We exploit a structural **compute asymmetry** in Orchestrator–Worker architectures: upstream exploration/reading $E_1, \dots, E_K$ is expensive, whereas generating short handoffs $h_i$ (sharing the exact Prefix KV-Cache of $E_i$) and synthesizing $K$ short reports in the orchestrator is cheap pure-text inference. Moreover, $(h_1, \dots, h_K)$ is the sole information bottleneck connecting upstream evidence to downstream synthesis.

1. **Freeze Exploration & Orchestrator**: Cache each worker's local evidence $E_1, \dots, E_K$ and keep the Orchestrator **frozen** (base model, no LoRA) to prevent private protocol drift and enable zero-shot cross-orchestrator transfer.
2. **Same-Evidence Multi-Candidate Sampling + Symmetric Randomized Matching**:
   - Each worker $i$ generates $M$ candidate handoffs $\{h_i^{(1)}, \dots, h_i^{(M)}\}$ from the **exact same prompt** and frozen $E_i$ (`n=M`, `temperature=0.9`, hard `max_tokens=B`), sharing Prefix KV-Cache.
   - Globally construct $P$ random permutation rounds across all $K$ workers = **$M \times P$ joint team evaluations** (independent of $K$), where every candidate $h_i^{(m)}$ appears in **exactly $P$** teams paired with random teammate candidates.
   - Run the frozen Orchestrator on each of the $M \times P$ teams to get exact downstream rewards $r_b \in \{0, 1\}$.
   - Compute exact marginal value $\hat{v}_i^{(m)}$ over the $P$ appearances and group-centered advantage $A_i^{(m)} = \hat{v}_i^{(m)} - \bar{v}_i$ (zero gradient automatically on all-0 or all-1 groups).
3. **Hard-Budget LoRA GRPO**:
   - Update only the worker LoRA (`r=32`, all 7 linear projections) using Clipped GRPO + Schulman KL (zero-VRAM reference logprobs via `model.disable_adapter()`, sliced logits over completion tokens only, grad-norm clip `1.0`, KL/ratio log-diff clamp).
   - **Zero continuous brevity bonus inside budget $B$** (preventing GRPO length collapse on tied groups).
   - Runtime vLLM LoRA hot-swapping (`/v1/load_lora_adapter`) lets one vLLM instance serve both the frozen base Orchestrator and the evolving worker LoRA with zero restarts.

---

## 2. Related Work Landscape (2025–2026)

- **Recent Handoff Diagnosis (Aug–Oct 2026)**:
  - *Facts Without Rules: Boundary Metadata Collapse in Multi-Agent LLM Handoffs* (Aug 2026)
  - *When 'Must' Becomes 'Maybe': Erosion of Workflow Constraints in LLM Agent Handoffs* (Oct 2026)
  - *Lost in the Handoff: Contract-Aware Compliance Checking for Multi-Agent LLM Systems* (Late 2026, external contract ledger)
  - *Takeaway*: Confirms handoff distortion is a hot frontier problem; existing work focuses on diagnosis or static external ledgers, not judge-free RL policy optimization at the handoff bottleneck.
- **Multi-Agent RL Credit Assignment**:
  - **LEAD-RL (2026)**: Single-report rubric judge gating team advantage; reports `+2.49 pp` over shared team credit on BrowseComp (up to `+6.78 pp` on specific val slices).
  - **C3 (*The Trace Is the State*, 2026)**: Exact counterfactual continuation; reports `+2.9 pp` average over MAGRPO across 4 math benchmarks (`+8.3 pp` on MATH500).
  - **M-GRPO (2025/26)** & **WideSeek-R1 (2026)**: Hierarchical / width-scaling MARL; WideSeek-R1 uses shared team advantage.

---

## 3. All Completed Experimental Results (8×H200)

Base model for all experiments: **`Qwen/Qwen3-8B`** (non-thinking by default, `enable_thinking=False`). Independent judge: **`Qwen/Qwen3-32B`** (non-thinking). Codebase: `https://github.com/maomaomaommm/handoff-rl`.

### 3.1 Experiment 1 — Stage 1 Phenomenon Diagnosis on `Loong` (200 Questions)
- **Setup**: 200 questions (`financial`, `legal`, `paper`, levels 1–3, `seed=42`). Average raw input: **90,712 tokens/question** (158 non-overflow questions avg **62,814 tokens**). Split across $K=4$ workers, hard handoff budget $B=200$ tokens (actual avg ~101–104 tokens/worker; ~26.5% hit truncation). $M=8, P=3$ (24 cross-paired teams/question).
- **Judge reliability**: Independent `Qwen3-32B` agreed with `Qwen3-8B` on **96.01%** of 5,158 evaluated answers.
- **Results (Independent `Qwen3-32B` Judge)**:

| Slice | N | Default Pass@1 | Raw Dump (131K) | Raw Overflow | Frozen-$E$ Oracle (24 teams) | Handoff Gap | Signal Yield |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Overall** | 200 | **17.0%** | **15.5%** | 21.0% | **34.5%** | **+17.5 pp** | 29.5% |
| Financial | 91 | 26.4% | 22.0% | 31.9% | **56.0%** | **+29.7 pp** | 47.3% |
| Legal | 58 | 15.5% | 15.5% | 5.2% | **27.6%** | **+12.1 pp** | 24.1% |
| Paper | 51 | 2.0% | 3.9% | 19.6% | 3.9% | +2.0 pp | 3.9% |
| Level 1 | 42 | 52.4% | 42.9% | 23.8% | **73.8%** | **+21.4 pp** | 54.8% |
| Level 2 | 52 | 13.5% | 19.2% | 23.1% | **50.0%** | **+36.5 pp** | 46.2% |
| Level 3 | 106 | 4.7% | 2.8% | 18.9% | 11.3% | +6.6 pp | 11.3% |

- **Key qualitative failure modes observed in real flip cases**:
  1. *Financial L2*: Worker 1 held 3 companies' reports (incl. BYD 143B RMB) but default handoff only reported one 7.1B company and prematurely claimed it was highest; resampled candidate (+0.583 adv) listed all 3 companies and flipped the answer to BYD.
  2. *Legal L1*: Worker 4 default handoff falsely stated "no matching case"; resampled candidate (+0.875 adv) cited `《判决文书14》`, winning 3/3 of its teams.
  3. *Paper L3*: Worker 2 wasted 200 tokens on irrelevant titles and truncated mid-title; resampled candidate reordered and kept the full target citation `[36]`.

---

### 3.2 Experiment 2 — Stage 2 RL on `Loong` (`financial + legal`, Levels 1–3)
- **Split**: Strict zero-leakage split — **772 train** / **149 held-out test** (91 financial + 58 legal; 94 Level 1+2 + 55 Level 3). Independent `Qwen3-32B` judge for both training rewards and test Pass@1.
- **Iteration notes**:
  - `v1` (30 steps, `lr=1e-5, kl_beta=0.04`, no std norm): KL stayed ~0.005 (barely moved), +2.0 pp.
  - `v2` (80 steps, `lr=5e-5, kl_beta=0.005`, no grad clip): jumped +4.02 pp by Step 20 (Level 1+2: `+8.51 pp`), then unclipped Schulman KL exploded (`KL=230.94` at Step 18, `56.57` at Step 54) and flattened the curve at 24.16%.
  - **Fix**: Added `clip_grad_norm_(1.0)` + `clamp(-10, 10)` on `log_ref_ratio` and `lr=2e-5`. KL spikes completely eliminated (`max KL = 0.90`).
- **Clean Head-to-Head Results (60 steps, `lr=2e-5, kl_beta=0.005, normalize_std, policy_epochs=1`, 8 examples/step)**:

| Step | Method | Overall (149) | Level 1+2 (94) | Financial (91) | Legal (58) | Level 3 (55) |
|---:|---|---:|---:|---:|---:|---:|
| 0 | `handoff_grpo_v3` | 20.13% (30) | 29.79% (28) | 23.08% (21) | 15.52% (9) | 3.64% (2) |
| 0 | `shared_grpo_v1` | 24.16% (36) | 34.04% (32) | 29.67% (27) | 15.52% (9) | 7.27% (4) |
| 15 | `handoff_grpo_v3` | 24.16% (36) | 35.11% (33) | 25.27% (23) | 22.41% (13) | 5.45% (3) |
| 15 | `shared_grpo_v1` | 20.81% (31) | 29.79% (28) | 24.18% (22) | 15.52% (9) | 5.45% (3) |
| 30 | `handoff_grpo_v3` | 24.83% (37) | 37.23% (35) | 25.27% (23) | 24.14% (14) | 3.64% (2) |
| 30 | `shared_grpo_v1` | 21.48% (32) | 30.85% (29) | 24.18% (22) | 17.24% (10) | 5.45% (3) |
| 45 | `handoff_grpo_v3` | 25.50% (38) | 36.17% (34) | 27.47% (25) | 22.41% (13) | 7.27% (4) |
| 45 | `shared_grpo_v1` | 24.16% (36) | 32.98% (31) | 28.57% (26) | 17.24% (10) | 9.09% (5) |
| **60** | **`handoff_grpo_v3`** | **26.17% (39)** | **38.30% (36)** | **29.67% (27)** | **20.69% (12)** | 5.45% (3) |
| **60** | **`shared_grpo_v1`** | 22.82% (34) | 32.98% (31) | 26.37% (24) | 17.24% (10) | 5.45% (3) |

- **Observations**:
  - `handoff_grpo_v3` climbed **strictly monotonically** (`20.1% -> 24.2% -> 24.8% -> 25.5% -> 26.2%`, **+6.04 pp** overall, **+8.51 pp** on Level 1+2), beating `shared_grpo_v1` by **+3.36 pp** overall and **+5.32 pp** on Level 1+2.
  - `shared_grpo_v1` oscillated and regressed from its Step 0 baseline (`24.16% -> 22.82%`).
  - **Compute asymmetry confirmed**: Running 3× more orchestrator evaluations (24 vs 8 per question) only increased total wall-clock time by ~25% (`4h15m` vs `3h22m`).
  - **Caveat**: Step 0 evaluations on 149 questions showed ±3-question judge/batching variance (`30` vs `36`).

---

### 3.3 Experiment 3 — Zero-Shot Cross-Orchestrator Transfer on `Loong` (8B Worker → Unseen `Qwen3-32B` Orchestrator)
Plugged the exact Step 60 LoRA adapters (trained with an 8B Orchestrator) zero-shot into a **frozen `Qwen3-32B` Orchestrator** on the same 149 held-out Loong questions:

| Worker (8B) → Orchestrator (32B) | Overall (149) | Level 1+2 (94) | Financial (91) | Legal (58) |
|---|---:|---:|---:|---:|
| Base `Qwen3-8B` | 24.16% (36) | 32.98% (31) | 31.87% (29) | 12.07% (7) |
| `shared_grpo_v1` (Step 60) | 26.17% (39) | 38.30% (36) | **34.07% (31)** | 13.79% (8) |
| **`handoff_grpo_v3` (Step 60)** | **29.53% (44)** | **44.68% (42)** | 31.87% (29) | **25.86% (15)** |

- **Strongest result so far**: On Level 1+2, zero-shot transfer to a 4× larger orchestrator jumped **+11.70 pp** over Base (`32.98% -> 44.68%`) and **+6.38 pp** over `shared_grpo` (`38.30% -> 44.68%`). Legal doubled (`12.07% -> 25.86%`).

---

### 3.4 Experiment 4 — Stage 1 Phenomenon Diagnosis on `MuSiQue` (200 Dev Questions, `B=64`)
- **Setup**: 200 answerable dev questions (20 Wikipedia paragraphs/question, ~3K–4K tokens total, **0% overflow**), $K=4$ workers, $B=64$ tokens, $M=8, P=3$, `Qwen3-32B` judge. Runtime: **2 min 06 sec** on 4×H200!
- **Results**:

| Slice | N | Default Pass@1 | Raw Dump | Frozen-$E$ Oracle | Handoff Gap | Signal Yield |
|---|---:|---:|---:|---:|---:|---:|
| **Overall** | 200 | **19.5%** | **32.5%** | **46.0%** | **+26.5 pp** | **41.0%** |
| 2-hop | 117 | 21.4% | 32.5% | 46.2% | +24.8 pp | 38.5% |
| 3-hop | 51 | 15.7% | 33.3% | 39.2% | +23.5 pp | 39.2% |
| **4-hop** | 32 | **18.8%** | **31.2%** | **56.2%** | **+37.5 pp** | **53.1%** |

---

### 3.5 Experiment 5 — Stage 2 RL on `MuSiQue` (`B=64`, Accidentally 100% 2-hop Train / 500 Dev Test)
- **Setup**: 2,000 train (first 2,000 rows of `train.jsonl` — accidentally **100% 2-hop** because MuSiQue is sorted by hop count!) / 500 dev test (282 2-hop, 140 3-hop, 78 4-hop). 100 steps (`16 examples/step`), `B=64`, `lr=2e-5, kl_beta=0.005, normalize_std`. Total runtime for all 3 methods combined: **2h46m**.
- **Results (500 Test Questions)**:

| Method | Step 0 | Step 25 | Step 50 | Step 75 | Step 100 (Overall) | Step 100 (3-hop) | Step 100 (4-hop) | Median KL (Max) | Test Len (0 → 100) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `handoff_grpo` | 22.2% | 23.2% | 26.8% | 24.8% | **27.8% (139)** | 27.1% | 24.4% | **0.124 (0.74)** | 21.5 → **38.7** |
| `shared_grpo` | 22.0% | 26.4% | **28.4%** | 28.2% | 27.4% (137) | **28.6%** | **25.6%** | 0.248 (2.21) | 21.4 → 50.5 |
| `judge_gated_grpo` | 22.4% | 22.0% | 23.4% | 23.4% | 24.8% (124) | 18.6% | 23.1% | 0.297 (0.88) | 21.5 → 29.8 |

- **Takeaways**:
  - **`judge_gated_grpo` (LEAD-RL) clearly failed** (`24.8%`, 3-hop regressed `21.4% -> 18.6%`, `-8.5 pp` behind `handoff_grpo`).
  - **`handoff_grpo` tied `shared_grpo` on accuracy** (`27.8%` vs `27.4%`, peak `28.4%`), though `handoff_grpo` had 2× lower KL and used 23% fewer tokens (`38.7` vs `50.5`). Why? Training was 100% 2-hop, and at `B=64` (starting from 21 tokens), `shared_grpo` simply bloated report length to 50.5 tokens to brute-force 2-hop.

---

### 3.6 Experiment 6 — Stage 2 RL on `MuSiQue` (True 3/4-hop Train + Tight `B=32`, 500 Dev Test)
- **Setup**: Fixed train split to **1,000 3-hop + 1,000 4-hop**, tightened budget to **`B=32`** to block length-bloating shortcuts. Same 500 dev test set, 100 steps.
- **Results (500 Test Questions / 218 Hard 3+4-hop Questions)**:

| Step | Metric | `handoff_grpo` | `shared_grpo` | `judge_gated_grpo` |
|---:|---|---:|---:|---:|
| 0 | Overall (500) / **3+4-hop (218)** | 22.2% / **19.3%** | 21.4% / **18.3%** | 21.6% / **18.3%** |
| 25 | Overall (500) / **3+4-hop (218)** | 22.0% / **20.6%** | 20.2% / **20.6%** | 22.2% / **17.4%** |
| **50** | Overall (500) / **3+4-hop (218)** | **26.0%** / **25.2%** (4-hop **28.2%**) | 20.4% / 19.3% (4-hop 17.9%) | 24.6% / 19.7% (4-hop 17.9%) |
| 75 | Overall (500) / **3+4-hop (218)** | 24.8% / **24.8%** | 22.6% / 21.1% | 22.6% / 19.3% |
| **100** | Overall (500) / **3+4-hop (218)** | **25.0%** / **22.5%** | 24.2% / 21.1% | 23.8% / 19.3% |

- **Truncation & KL**:
  - `handoff_grpo` beat both baselines at Steps 50, 75, and 100 on 3+4-hop (peaking at **+5.9 pp** over `shared_grpo` and **+5.5 pp** over `judge_gated_grpo` at Step 50; 4-hop **+10.3 pp**).
  - **Honest weakness**: From Step 50 → 100, `handoff_grpo` drifted down (`26.0% -> 25.0%`, 3+4-hop `25.2% -> 22.5%`) as `finish_reason == "length"` truncation jumped from `24.05% -> 35.60%` (because `length_overflow_penalty = 0.0` let it push past 32 tokens and get cut mid-entity). Final Step 100 margins narrowed to `+0.8 pp` overall / `+1.4 pp` 3+4-hop over `shared_grpo`.

---

## 4. Honest Assessment & Open Strategic Questions

### What is Working vs. What is Worrisome
- **Working**:
  1. The phenomenon (**Silent Handoff Distortion**) is undeniably real and massive across both `Loong` (`+17.5 pp`, financial `+29.7 pp`) and `MuSiQue` (`+26.5 pp`, 4-hop `+37.5 pp`).
  2. `handoff_grpo` consistently outperforms `judge_gated_grpo` (LEAD-RL) and shows cleaner KL + stronger zero-shot transfer to a 32B Orchestrator (`+11.7 pp` over Base, `+6.4 pp` over Shared on Loong Level 1+2).
- **Worrisome (for ICML bar)**:
  1. Across all non-thinking single-shot runs (`Loong`, `MuSiQue B=64`, `MuSiQue B=32`), single-shot Pass@1 consistently plateaus at only **`+4 to +6 pp` above Base**, leaving **15–30 pp** of the Frozen-$E$ Oracle gap unclaimed.
  2. On `MuSiQue` final Step 100, the margin between `handoff_grpo` and `shared_grpo` is too thin (`+0.4 pp` at `B=64`, `+0.8–1.4 pp` at `B=32`) to survive tough ICML reviewers.

### Currently Running Test & Two Strategic Paths Ahead
- **Currently running (Path 1 test)**: **`--worker-thinking`** (*Think Privately, Handoff Compactly*). Allows the sub-agent to use private `<think>...</think>` reasoning inside its isolated context (`max_tokens=384`, `length_overflow_penalty=0.25`) and strips `<think>` before passing only the compact handoff to the frozen non-thinking Orchestrator. Hypothesis: forcing 0-thinking direct extraction handicapped the 8B worker from identifying bridge entities / caveats before compressing.
- **Alternative Pivot (Path 2, if Path 1 still plateaus)**: **Initial Compact Handoff + 1-Round Targeted Clarification on Frozen KV-Cache**. Use our empirical single-shot RL results to show that one-way blind compression hits a hard information-theoretic ceiling even with exact credit assignment, then allow the Orchestrator—upon seeing gaps/conflicts across the $K$ compact handoffs—to issue 1 ultra-short targeted clarifying question answered in ~0.5s directly off the workers' frozen Prefix KV-Cache (zero re-search!), trained with budget-aware RL.

### Questions for Review / Critique
1. Given our exact experimental trajectory above, **why** do you think non-thinking single-shot `handoff_grpo` only recovers ~20–25% of the Frozen-$E$ Oracle gap, and why did `shared_grpo` catch up by Step 100 on `MuSiQue`?
2. Should we stick with **Path 1** (pure single-shot handoff RL, e.g., with private `<think>`, stronger base/orchestrator, or better benchmark like `BrowseComp-Plus` / `FRAMES`), or pivot to **Path 2** (compact handoff + 1-round targeted clarification on frozen KV-Cache)?
3. Keeping the author's strict preference (**simple, intuitive method + rock-solid experiments, zero defensive writing, zero ad-hoc hacks**), what is the single highest-leverage change to turn this into a clear **ICML Accept**?
