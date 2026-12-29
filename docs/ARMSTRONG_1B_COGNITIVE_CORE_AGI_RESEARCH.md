# Project Armstrong `v1.4.0` — `<= 1.0B` Cognitive Core & AGI Architecture Blueprint (`TASK-20261229-18A`)

- **Date (UTC):** `2026-12-29`
- **Task ID:** `TASK-20261229-18A`
- **Milestone:** `v1.4.0-research-1b-cognitive-core-and-agi-architecture-blueprint`
- **Base Commit:** `920195325bc41e5c1aad0d6012657420c79fdb76` (`main`)
- **Cloud Spend / Active Pods:** **`$0.00`** (`runpodctl pod list --all -o json == []`, balance `$46.6154` preserved)
- **Hygiene:** `H_test` and `VAULT_V2-B` strictly untouched; `Ring-0` `3/3` SHA-256 unchanged.
- **Reproducible Artifacts:**
  - Verifier & miniature benchmark: `scripts/36_verify_1b_cognitive_core.py` *(replaces retired pre-`v1.1.1` `scripts/25` and `scripts/27`, removed during the `96K -> 36K` line cleanup)*
  - Feasibility matrix: `artifacts/v140_1b_cognitive_core/armstrong_1b_feasibility_matrix.json`
  - Raw sample transcripts (`n=24`): `artifacts/v140_1b_cognitive_core/transcripts_sample.jsonl`
  - Unit tests: `tests/test_wave18a_1b_cognitive_core.py`

> **Evidence Classification (Rule 8):** Section 2 reports **exact real-weight `.safetensors` header measurements** (`~/armstrong_recovery/models/Qwen3.6-35B-A3B/`, 26 BF16 shards, 0 weights modified). Section 3 reports **parameter-projection blueprints** (`evidence_class: "projection"`). Section 4 reports **local CPU miniature experiments** (`evidence_class: "random_mini"` and `"solver_or_simulation"`, `actual_param_count <= 81,171`). No claim is made that a real `<= 1.0B` pretrained checkpoint has been trained or evaluated yet.

---

## 1. First-Principles Decomposition: General Intelligence vs Static Parameter Memorization

Conventional LLM scaling conflates two orthogonal functions inside the same weight matrix: **(a) learning algorithms for thought** (composition, hypothesis testing, causal modeling, error recovery, tool selection) and **(b) lossy compression of encyclopedic trivia**.

1. **Karpathy's `~1B` Cognitive Core Thesis (2025–2026):**
   - Pre-training spends most parameter capacity memorizing internet text as a blurry compressed database, which interferes with algorithmic generalization and ties model size to static world facts.
   - Stripping away encyclopedic knowledge leaves a compact **`~1B`-parameter "cognitive core"** acting as an operating-system kernel: it handles System-2 planning, abstention (`[]` when uncertain), and tool/memory orchestration, while **all volatile or factual knowledge lives externally** (hybrid search, AST repo graphs, formal solvers, callable vision/OCR tools).
   - Project Armstrong's Wave `16A` (`VAULT_V2-A`) data already illustrates this empirically: pruning `Qwen3.6-35B-A3B` to `22B` physical Brodmann experts collapsed closed-book **fact** recall (`15/105 -> 0/105`) while retaining substantial **math** (`49/110`) and **code** (`22/105`) algorithmic structure. Closed-book trivia is the most fragile capability to compress and the cheapest capability to externalize.

2. **Chollet's Skill-Acquisition Efficiency & ARC-AGI-3 (`arXiv:1911.01547`; ARC Prize Foundation, March 2026):**
   - Static benchmark scores reward prior memorization and brute-force training coverage. Intelligence is formally measured by **skill-acquisition efficiency**: how rapidly a system synthesizes a novel capability from sparse experience using minimal priors.
   - **ARC-AGI-3** operationalizes this in interactive, turn-based, **instructionless** environments requiring active exploration, on-the-fly causal world modeling, implicit goal inference, and multi-level transfer.
   - Its primary metric, **Relative Human Action Efficiency (`RHAE`)**, penalizes trial-and-error waste quadratically:
     $$\text{RHAE}_{\text{level}} = \left(\frac{a_{\text{human}}}{a_{\text{agent}}}\right)^2$$
     Taking `10x` more actions than a first-time human drops the score to `1%`, not `10%`. Scaling static parameters does not solve `RHAE` when the environment rules are novel at test time; **fast online world-model construction and edge reuse** do.

3. **HOUSE-Bridge Physical / Sim2Real Causal World Modeling:**
   - In embodied robotics and sim2real pipelines (`Isaac Lab` / `MuJoCo` digital twins, real-to-sim-to-real loops), memorizing pixel correlations fails under novel friction, contact geometry, or object deformation.
   - An AGI cognitive core only needs a compact latent policy + executable causal graph interface: **observe -> hypothesize transition `(s, a) -> s'` -> verify in simulation / formal solver -> reuse compiled skill DAG**. Keeping the neural policy `<= 1.0B` lets it run locally at edge latencies while delegating physics rollouts, kinematics, and symbolic constraints to deterministic engines.

---

## 2. Breaking the Non-Routed Skeleton Floor — Exact `Qwen3.6-35B-A3B` Header Audit

Auditing the binary headers of all **26 real BF16 `.safetensors` shards** in `~/armstrong_recovery/models/Qwen3.6-35B-A3B/` (`71,903,776,776` file bytes, `71,903,645,408` tensor bytes, **`35,951,822,704`** total params; 0 weight tensors loaded into RAM) exposes the exact structural reason expert-only pruning **cannot** reach `<= 1.0B`:

| Parameter Group | Tensor Count | Exact Params | BF16 Bytes (GB dec) | % of Parent |
|---|---:|---:|---:|---:|
| `routed_experts_256x40` (40 x 256 SwiGLU) | 80 | `32,212,254,720` | `64.4245` | `89.60%` |
| `gdn_linear_attn_30` (30 x `33,718,464`) | 270 | `1,011,553,920` | `2.0231` | `2.81%` |
| `mtp_nextn_head` (`805.31M` routed + `39.33M` non-routed) | 19 | `844,640,768` | `1.6893` | `2.35%` |
| `embed_tokens` (`248,320 x 2,048`) | 1 | `508,559,360` | `1.0171` | `1.41%` |
| `lm_head` (`248,320 x 2,048`, **untied**) | 1 | `508,559,360` | `1.0171` | `1.41%` |
| `visual_vit_27l` (27-layer ViT) | 333 | `446,571,248` | `0.8931` | `1.24%` |
| `full_attn_10` (10 x `27,263,488`) | 60 | `272,634,880` | `0.5453` | `0.76%` |
| `shared_expert_40` (40 x `3,147,776`) | 160 | `125,911,040` | `0.2518` | `0.35%` |
| `router_gate_40` (40 x `524,288`) | 40 | `20,971,520` | `0.0419` | `0.06%` |
| `rmsnorms` | 81 | `165,888` | `0.0003` | `<0.01%` |
| **TOTAL (`Qwen3.6-35B-A3B`)** | **1,045** | **`35,951,822,704`** | **`71.9036`** | **`100.00%`** |

*(Correction to initial `~3.15B` rule-of-thumb in the task prompt: exact header measurement gives **`3.740B`** full non-routed, **`3.293B`** without `visual.*`, **`2.895B`** without `mtp.*`, **`2.448B`** text-only untied, and **`1.940B`** text-only tied!)*

| Pruning Floor (0 Routed Experts Remaining) | Exact Params | Ratio vs `1.0B` Ceiling |
|---|---:|---:|
| Non-routed ALL (incl. `visual.*`, `mtp.*`, untied `lm_head`) | `3,739,567,984` | `3.74x` |
| Drop `visual.*` (27L ViT externalized) | `3,292,996,736` | `3.29x` |
| Drop `mtp.*` (entire NextN head) | `2,894,927,216` | `2.89x` |
| Text-only untied (drop `visual.*` + `mtp.*`) | `2,448,355,968` | `2.45x` |
| **Text-only tied (`lm_head == embed_tokens`)** | **`1,939,796,608`** | **`1.94x`** |

**Conclusion:** At `40` unique layers and `H=2048`, **zero** expert pruning recipe can cross `<= 1.0B`. Reaching `<= 1.0B` requires **structural depth tying (looping)**, **vocabulary pruning/tying**, **externalizing ViT to a callable tool**, or switching to a **native sub-1B hybrid backbone**.

---

## 3. Three Verified `<= 1.0B` Architectural Pathways (`evidence_class: projection`)

All three manifests below are enumerated tensor-by-tensor and asserted `sum(unique_numel) <= 1,000,000,000` in `scripts/36_verify_1b_cognitive_core.py` (with zero duplicate tensor keys and tied embeddings counted once).

### 3.1 Pathway A — Upcycled Looped Hybrid `3:1` GDN/Attention Core (`921.63M` params, `~549 MB` packed)

Upcycles **exact `H=2048` Qwen3.6-35B-A3B slices** with **zero width-projection loss**:
- **Layer topology:** `2`-layer untied Prelude `[GDN, GDN]` + `6`-layer weight-tied Loop Block `[GDN, GDN, GDN, Full, GDN, Full]` iterated **`R = 4..16` adaptive latent steps (`28..100` effective layers: `2 + 6R + 2`)** + `2`-layer untied Coda `[GDN, Full]`.
- **Recurrence stability & KV-cache decoupling:** Per-loop isolated `FP32` GDN states (`8.39 MB/loop`), damped `InputGate` residual injection (Huginn / LT2), `MELT` (`arXiv:2605.07721`) single gated shared KV cache (`O(T)` memory vs `O(R·T)`), and a `2,049`-param `hidden_linear_probe` halting head (reusing Wave `16A`'s `0.8867`-AUROC linear probe feature space).
- **Zero-bloat multimodality & drafting:** `in_core_vit_params = 0` (vision/OCR externalized to a callable FastMCP tool); early-loop self-speculative drafting (`0` extra params) plus optional `8.39M`-param `mtp_lite` non-routed projector.

| Component Group | Tensors | Exact Unique Params | Packed Est. (MB dec) | Precision Plan |
|---|---:|---:|---:|---|
| `vocab_tied` (`65,536 x 2,048`, tied) | 1 | `134,217,728` | `67.11` | `INT4` |
| `mixers` (7 GDN + 3 Full, exact Qwen3.6 shapes) | 81 | `317,819,712` | `160.64` | `INT4` (`a/b/conv/norm` BF16/FP32) |
| `shared_ffn` (10 x `d_ff=512` + gates) | 20 | `31,477,760` | `15.77` | `INT4` (gates BF16) |
| `micro_moe` (10 x 12 experts, `d_e=512`) | 20 | `377,487,360` | `188.74` | `INT4` |
| `loop_ctrl` (6 `InputGate` + 16 depth embeds) | 7 | `50,364,416` | `50.40` | `INT8` / `BF16` |
| `mtp_lite` (non-routed FC + pre-norms) | 2 | `8,394,752` | `4.21` | `INT4` / `BF16` |
| `melt_kv_gate` (3 Full-attn K/V gates) | 6 | `1,572,864` | `3.15` | `BF16` |
| `router` (10 x `12 x 2,048`) | 10 | `245,760` | `0.49` | `BF16` |
| `norms` + `norm_final` + `halting_probe` | 22 | `45,057` | `0.08` | `BF16` |
| **TOTAL (Pathway A)** | **169** | **`921,625,409`** | **`490.59`** *(`549.46` w/ 12% ovhd)* | **Headroom: `78.37M`** |

- **Pros:** Directly inherits Qwen3.6 `H=2048` internal representation geometry, `3:1` GDN/Attention inductive bias, and Armstrong's existing `OptEP(w)+QUILT` pruning pipeline.
- **Cons / Risk:** Upcycled weight-tied looping requires substantial continued pretraining/distillation (`~20B` tokens estimated) so loop steps specialize without divergence.

### 3.2 Pathway B — Native Sub-1B Hybrid Distillation + Micro-MoE Core (`715.73M` params, RECOMMENDED FIRST `<=1.0B` PILOT)

| Candidate Anchor | Approx. Params | Native Backbone | Vocab | Context | Fit for `<= 1.0B` |
|---|---:|---|---:|---:|---|
| **`Qwen/Qwen3.5-0.8B`** | `~0.80B` (`751.80M` text est.) | `24L` (`6 x (3 GDN + 1 Full)`), `H=1024`, `d_ff=3584` | `248,320` tied | `256K` | **Best match** (same hybrid family as `Qwen3.6`) |
| `Qwen/Qwen3-0.6B` | `~0.596B` (`~0.44B` non-emb) | `28L` dense GQA, `H=1024`, `d_ff=3072` | `151,936` tied | `32K` | Strong dense baseline; huge headroom |
| `facebook/MobileLLM-R1-950M` | `~0.949B` | `22L` dense GQA, `H=1536`, `d_ff=6144` | `128K` | `4K` | Ready-made reasoner; short `4K` ctx (`arXiv:2509.24945`) |
| `LiquidAI/LFM2.5-1.2B` | `~1.17B` | `10` LIV conv + `6` GQA | `65,536` | `32K` | Needs `~180M` pruning (`arXiv:2511.23404`) |
| `ByteDance/Ouro-1.4B` | `~1.40B` | Native LoopLM (4 steps, `7.7T` tok) | — | — | Needs `~420M` compression (`arXiv:2510.25741`); blueprint for A |

**Recommended Pathway B construction (`Qwen3.5-0.8B` text-only, vocab-pruned `248,320 -> 65,536` tied):**
- Frees `~187.17M` params (`751.80M -> 564.63M` dense core!).
- Attaching an `8`-expert Micro-MoE reasoning bank on layers `L12-L23` (`12 x 8 x 3 x 512 x 1024 + routers`) adds **`151.09M` params -> `715,726,208` total (`284.27M` headroom under `1.0B`!)**.
- **Distillation stack:** Cross-Capability Self-Influence data mixing (`arXiv:2509.24945`) + Muted On-Policy Distillation (`arXiv:2611.28445`, sealing verbose teacher CoT to keep agents token-efficient) + Armstrong's existing `SOD` / `AF-OPD` / `SCS-OPD` (`src/armstrong/rsi/delta_self_distill.py`, `obs_max_abs_grad == 0.0`).
- **Pros:** Already natively pretrained on trillions of tokens with `3:1` GDN/Attention and `256K` context; **lowest compute risk** (`$1.75–$3.94` for a `200M`-token A100 pilot!).

### 3.3 Pathway C — Fixed `<= 1.0B` Neural Core + Unbounded External Neurosymbolic Library

Fixes neural mass permanently at **`<= 921.63M`** (`0` new neural parameters per acquired skill) while compounding procedural and episodic capability externally using modules **already implemented and tested** in this repo:
- **AST/fuzz-verified Python/SymPy/Z3 skill DAG library (`DreamCoder`, `arXiv:2006.08381`; `Voyager`, `arXiv:2305.16291`):** `src/armstrong/cerebellum/skill_compiler.py` (`MAX_SKILL_AST_DEPTH=64`, zero imports/eval/exec, zero network).
- **Experiential episodic & repo-graph memory:** `src/armstrong/memory/hipporag_graph.py` (`PersonalizedPageRankTripleStore`) + `src/armstrong/cerebellum/mcp_hot_registry.py` (`search_index`, `browse_doc`, `search_entity`, `traverse_graph`, `retrieve_entity`, `fold_workspace_evidence` `~500`-token `<obs>` folding).
- **Compact memory distillation (`OPSDM`, `arXiv:2612.14993`):** `src/armstrong/training/tree_grpo_loss.py` (`build_compact_episodic_memory_summary` `<= 545` tokens, `compute_opsdm_distill_loss`, zero inference-time overhead).

---

## 4. Local Miniature Empirical Falsification Experiments (`$0.00` WSL2 CPU)

Executed via `scripts/36_verify_1b_cognitive_core.py --train-steps 300` (`elapsed=10.3s`). Splits (`chap_1969` `n=1024`, `select_2028` `n=64`, `screen_2027` `n=128`) pass `verify_non_empty_all_split_disjointness(..., n_gram=13)` with **`overlap_count=0`**. Raw traces (`n=24`) pass `verify_transcript_receipts(..., min_prompts=20)`.

### 4.1 Iso-Parameter Non-Looped Baseline vs Weight-Tied Looped GDN/Attention Core (`evidence_class: random_mini`)

- **Header-verified `.safetensors` params:** Non-looped baseline **`81,171`** vs Looped core **`80,835`** (**`0.41%` diff** — true iso-parameter comparison).
- **Task:** Held-out multi-hop affine+XOR state composition on $\mathbb{Z}_8$ (`k in {2, 4, 6}` hops, chance `= 0.125`, uniform `NLL = ln(8) = 2.0794`). Training used `R in {2, 4}` for `300` AdamW steps (`lr=2e-3, wd=0.05`).

| Arm / Loop Depth | Screen Acc (`n=128`) | NLL | PPL | `k=2` / `k=4` / `k=6` Acc | KV Cache Bytes (B=128) | FP32 GDN State Bytes |
|---|---:|---:|---:|---|---:|---:|
| Non-looped baseline (`4` unique L) | `0.1094` | `2.3360` | `10.3400` | `0.045 / 0.140 / 0.102` | `589,824` (`1.0x`) | `1,179,648` |
| Looped **STD KV** `R=1` | `0.1328` | `2.8380` | `17.0820` | `0.091 / 0.158 / 0.122` | `589,824` (`1.0x`) | `1,179,648` |
| Looped **STD KV** `R=2` | `0.1094` | `2.2804` | `9.7808` | `0.000 / 0.158 / 0.102` | `1,179,648` (`2.0x`) | `1,572,864` |
| Looped **STD KV** `R=4` | `0.1328` | `2.2184` | `9.1923` | `0.136 / 0.140 / 0.122` | `2,359,296` (`4.0x`) | `2,359,296` |
| Looped **STD KV** `R=8` *(OOD depth)* | `0.1094` | `2.6979` | `14.8479` | `0.000 / 0.123 / 0.143` | **`4,718,592` (`8.0x`)** | `3,932,160` |
| Looped **MELT KV** `R=1` | `0.1328` | `2.8380` | `17.0820` | `0.091 / 0.158 / 0.122` | `589,824` (`1.0x`) | `1,179,648` |
| Looped **MELT KV** `R=2` | `0.1328` | `2.2712` | `9.6908` | `0.091 / 0.140 / 0.143` | **`589,824` (`1.0x`)** | `1,572,864` |
| Looped **MELT KV** `R=4` | `0.1328` | **`2.1936`** | **`8.9673`** | `0.045 / 0.175 / 0.122` | **`589,824` (`1.0x`)** | `2,359,296` |
| Looped **MELT KV** `R=8` *(OOD depth)* | `0.1016` | `2.7021` | `14.9112` | `0.000 / 0.105 / 0.143` | **`589,824` (`1.0x`)** | `3,932,160` |

**Honest Interpretation:**
1. **No fake accuracy claim:** At `300` CPU steps on `80K` random-init params, raw accuracy stays near chance (`0.102–0.133` vs `0.125`) across **all** arms; the task is strictly non-saturated.
2. **In-distribution NLL trend:** Looped `R=2, 4` achieves lower held-out NLL (`2.194–2.280`) than both non-looped baseline (`2.336`) and `R=1` (`2.838`).
3. **OOD recurrence failure mode caught early:** Unrolling naively to `R=8` (beyond training `R in {2, 4}`) degrades NLL back to `2.698` / `2.702`, empirically motivating **entropy-regularized random-depth training (`Ouro`, `arXiv:2510.25741`)** and **damped `InputGate` / `MixerLoop` (`arXiv:2608.18230`)** before launching GPU training.
4. **Exact `MELT` memory decoupling verified:** Standard KV cache scales **`8.0x`** (`589,824 B -> 4,718,592 B`), while `MELT` gated shared KV stays **strictly constant (`589,824 B`, `1.0x`)** across `R=1..8`.
5. **FastMCP strict canary verified:** With live `sympy_calc` and `bwrap` `python_sandbox` executing inside `<obs>`, `empty_score = 0.0`, `gibberish_score = 0.0`, `obs_spoof_score = 0.0`.

### 4.2 Instructionless Interactive Transition-Graph Discovery (`ARC-AGI-3`-Style `RHAE`, `evidence_class: solver_or_simulation`, `n=24`)

8-node, 3-action hidden directed automaton (`action_cap=60`), zero text hints, novel graph per episode (`seed=2027`):
- **Stateless random walker:** `solve_rate = 1.0000`, `mean_rhae = 0.2497`.
- **External transition-graph world model (`PersonalizedPageRankTripleStore` + BFS):**
  - `solve_rate = 1.0000`
  - **Level-1 (cold exploration, no prior map):** `rhae = 0.2315` *(honestly slightly below random walker due to systematic local edge sweeps before hitting the first goal)*
  - **Level-2 (same automaton, new goal, reusing discovered edges):** **`rhae = 0.6008`** (**`2.41x`** random walker!)
  - **Combined L1/L2 mean `RHAE`:** **`0.4161`** (**`1.67x`** random walker).
- **Mute-model canary:** `empty = 0.0`, `gibberish = 0.0`, `obs_spoof = 0.0` (`passed=True`).

---

## 5. RunPod Compute Budget Estimates (`projection` — `$0.00` Authorized in `18A`)

Current RunPod balance: **`$46.6154`** (`0` active pods). Pricing assumes US `NVIDIA A100-SXM4-80GB` (`$2.19/hr`):

| Phase | Target Pathway | Token / Step Budget | Est. GPU Hours | Est. Cost (USD) | Fits Current `$46.62`? |
|---|---|---|---:|---:|---|
| **Pilot (`v2.0a`)** | **Pathway B** (`Qwen3.5-0.8B` vocab-65K + Muted OPD) | `200M` distilled tok | `0.8–1.8 hr` | **`$1.75–$3.94`** | **Yes (first choice)** |
| Full Distill (`v2.0b`) | Pathway B (`Qwen3.5-0.8B` + 151M Micro-MoE + SOD) | `2B` curated tok | `6–12 hr` | `$13.14–$26.28` | Yes (after `17B`/`17D` pause) |
| Upcycle (`v2.1`) | Pathway A (`2+6+2` looped `H=2048`, `MELT` KV) | `20B` tok | `45–75 hr` | `$98.55–$164.25` | No (requires fresh budget) |
| **Skill Library (`v2.x`)** | **Pathway C** (`skill_compiler` + PPR + Open-Book MCP) | Local CPU Wake-Sleep | `0 hr` | **`$0.00`** | **Yes (always free)** |

---

## 6. Falsifiable Roadmap (`v1.3.0 < 8B -> v2.0 <= 1.0B`)

| Milestone | Success Criterion (Falsifiable Gate) | Abort / Fallback Rule |
|---|---|---|
| **`v1.2.0`/`v1.3.0` (existing `17B`/`17D`)** | Sub-`8B` `Gen-0 v3` clears `S4` (`H_test PPL <= 19.22`), unseals `VAULT_V2-B`, benchmarks `BFCL v4` / `tau2` / `MATH-500` / `Z3` / `CodeAct` / `64K GDN` | Keep `17D` held until `17B` clears `S4`; cap `Low`-stock retries at `<= 1` |
| **`v2.0a` (`<= 1.0B` Pilot, Pathway B)** | Real `Qwen3.5-0.8B` (`<= 715.7M` header params, `0` ViT) + `FastMCP` Open-Book beats `4-bit Qwen3.5-4B` closed-book baseline on `MATH-500`/`Z3`/`CodeAct` tool-enabled suite, `mute_canary == 0.0` | Abort if `H_test PPL` fails to drop below `25.0` or tool `<obs>` triggers non-zero grad |
| **`v2.0b` (`<= 1.0B` + Pathway C Skill Growth)** | Zero neural param growth (`+0` params) while external AST/fuzz-verified skill library improves held-out `select_2028` / multi-step tool completion (`McNemar p < 0.05`) | Disable non-improving skills; keep `skill_compiler` sandboxed |
| **`v2.1` (Pathway A Looped `R=4..16` Study)** | Random-depth `Ouro`-style looped `2+6+2` GDN core (`921.6M`) with `MELT` `O(T)` KV beats iso-param non-looped baseline on `k>=6` compositional reasoning AND maintains monotonic `NLL(R=8) <= NLL(R=4)` | Halt looping if `NLL(R=8) > NLL(R=4)` after stochastic-depth + `InputGate` training |

---

## 7. Verified Literature Citations

1. **Chollet, F. (2019).** *On the Measure of Intelligence.* `arXiv:1911.01547`.
2. **ARC Prize Foundation (2026).** *ARC-AGI-3 & Relative Human Action Efficiency (RHAE).* `https://arcprize.org/` (interactive instructionless agency, quadratic efficiency penalty `(Human Actions / AI Actions)^2`).
3. **Karpathy, A. (2025–2026).** *Cognitive Core thesis (~1B algorithms-for-thought core decoupled from externalized encyclopedic memory).* Dwarkesh Podcast discussion & follow-up analyses.
4. **Geiping, J., Goldstein, T., et al. (2025).** *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach (Huginn).* `arXiv:2502.05171`.
5. **ByteDance Seed (2025).** *Scaling Latent Reasoning via Looped Language Models (Ouro-1.4B / Ouro-2.6B, 7.7T tokens).* `arXiv:2510.25741`.
6. **Zhao, C., et al. / Meta FAIR (2025).** *MobileLLM-R1: Exploring the Limits of Sub-Billion Language Model Reasoners with Open Training Recipes (950M, Cross-Capability Self-Influence).* `arXiv:2509.24945`.
7. **Liquid AI (2025).** *LFM2 Technical Report (1.17B hybrid LIV-conv + GQA, 32K ctx).* `arXiv:2511.23404`.
8. **Conchello Vendrell, V., et al. / Qualcomm AI Research (2026).** *Memory-Efficient Looped Transformer (MELT): Decoupling Compute from Memory in Looped Language Models.* `arXiv:2605.07721`.
9. **LT2 (2026).** *Linear-Time Looped Transformers (Looped Gated DeltaNet stability).* `arXiv:2605.20670`.
10. **O'Neill, J. & Reid, F. (2026).** *Looped Latent Attention (LLA): Cross-Loop KV Compression for Looped Transformers.* `arXiv:2607.15456`.
11. **Lin, et al. (2026).** *Allocating Recurrent Compute in Looped Language Models (MixerLoop).* `arXiv:2608.18230`.
12. **Muted Distillation (2026).** *Muted Distillation: Sealing Reasoning from Teacher Unlocks Token-Efficient Agents.* `arXiv:2611.28445`.
13. **OPSDM (2026).** *On-Policy Self-Distillation for Personalized Agent Memory via Dual-Perspective Supervision.* `arXiv:2612.14993`.
14. **Ellis, K., et al. (2020/2021).** *DreamCoder: Growing Generalizable, Interpretable Knowledge with Wake-Sleep Bayesian Program Learning.* `arXiv:2006.08381`.
15. **Wang, G., et al. (2023).** *Voyager: An Open-Ended Embodied Agent with Large Language Models.* `arXiv:2305.16291`.
16. **Hugging Face model configs:** `Qwen/Qwen3.5-0.8B` (`24L`, `H=1024`, `d_ff=3584`, `V=248,320` tied, `3:1` GDN/Full), `Qwen/Qwen3-0.6B` (`28L`, `H=1024`, `d_ff=3072`, `V=151,936` tied), and `Qwen/Qwen3.6-35B-A3B` (exact local `.safetensors` header audit above).
