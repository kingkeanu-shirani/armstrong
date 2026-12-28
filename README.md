# Project Armstrong (`v1.1.4` — Commit `dfadc9f0`)

A 6-organ neuromorphic cognitive architecture and air-gapped Recursive Self-Improvement (RSI) pipeline carved from `Qwen/Qwen3.6-35B-A3B` (`35.95B` total / `~3B` active MoE).

> **Release status:** `v1.1.4` is a verified R&D checkpoint (`$38.17` total `v1.1.0`–`v1.1.4` RunPod spend, `60/60` audit ledger issues closed, `129` clean-clone CI tests passing). **Sub-8.0B public weights are held back under pre-registered Stopping Rule `S4`** (`28.61` PPL vs. `<= 19.22` ceiling). Sealed `VAULT_V2-B` (`n = 640`) remains unopened for `v1.2.0`.

---

## Verified Results (`real_weights_gpu`)

### 1. Mid-Tier `6,092`-Expert Clean `REAP` (`~22.9B` Active-Equivalent)
Evaluated on frozen Ring-0 `VAULT_V2-A` (`n = 320`, `1,024`-token cap, `enable_thinking = False`):

| Model Arm | Physical Size | Overall (`n=320`) | Math (`n=110`) | Code (`n=105`) | Fact (`n=105`) | `H_test` PPL (`n=256`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen/Qwen3.6-35B-A3B` (Parent) | `35.952B` (`71.90 GB`) | **38.75%** (`124/320`) | 63.64% (`70/110`) | **37.14%** (`39/105`) | **14.29%** (`15/105`) | **12.81** |
| **Armstrong `6,092E` Clean `REAP 85/38/75`** | `~22.9B` (`40.5%` routed pruned) | 33.75% (`108/320`, `87.1%` ret.) | **69.09%** (`76/110`, `+5.45 pp`) | 27.62% (`29/105`) | 2.86% (`3/105`) | 15.81 |
| Armstrong `6,092E` Legacy `Brodmann` | `22.895B` model / `22.916B` header (`36.3%` excised, `45.86 GB`) | 22.19% (`71/320`) | 44.55% (`49/110`) | 20.95% (`22/105`) | 0.00% (`0/105`) | — |
| Random `6,092E` Control | `~22.9B` | 11.25% (`36/320`) | — | — | — | — |

- **`S2` Passed:** Clean `REAP` beat matched random pruning by **`+22.50 pp`** (McNemar `n10 = 79, n01 = 7`, $p = 1.52 \times 10^{-16}$).
- **Local `.safetensors` Header Inventory (`~/armstrong_recovery`):** Parent `35.952B` (`71.90 GB`), legacy `armstrong-18b-a3b-brodmann` `22.895B` model / `22.916B` total incl. ghost routers (`36.3%` excised, `45.83 GB`), and legacy `armstrong-18b-a3b-uniform128` `19.835B` model / `19.856B` total (`44.8%` excised, `39.71 GB`). `beyblado5/armstrong-18b-a3b-brodmann-v070-rsi` remains retired (`DEPRECATED_DIVERGED_STAGE2`); see `artifacts/provenance/historical_truth_reset.json` for withdrawn pre-`v1.1.1` claims.

### 2. Sub-`8.0B` `Gen-0 v2` (`7.385B`, `5.24 GB` Self-Contained `.safetensors`)
- **Footprint:** `7,385,071,984` logical parameters (`5.2400 GB` `.safetensors`, `5.2632 GB` dir), zero external SSD lookup tables. Retains all `40` `3:1` Gated DeltaNet (`FP32` recurrent state) + Full-Attention layers, an intact `27`-layer `ViT` vision encoder, and a `64`-expert `MTP-64` speculative head (`42.69%` greedy 2nd-token acceptance).
- **Perplexity Recovery:** Replacing `8:1` expert merging with `1,240` unmerged `INT4` singletons + group-shared `ShLoRA` adapters (`291.9M` `BF16` params, `0.5839 GB`) cut cold-reloaded `H_test` perplexity by **`87.89%`** (`236.25` -> `28.61`).
- **Root-Cause Attribution:** `93.4%` of the pre-recovery `H_select` PPL jump (`12.24` -> `58.04` `BF16`) came from `87.9%` expert pruning rather than `INT4` quantization (`+3.30` PPL), triggering `512`-token loops on `Select` (`0/56` `tool_call` math; `1/240` non-code `Select`, `uopsd_pairs = 0`).
- **Why Weights Are Held (`S4`):** `28.6054` PPL exceeded our pre-registered `<= 19.2181` release gate. No model weights are published on Hugging Face yet.

---

## 6-Organ Neuromorphic Architecture

1. **Brodmann Laminar Neocortex:** Keeps `85%` sensory (`L0–11`), prunes `62%` associative trivia (`L12–31`), and keeps `75%` prefrontal executive (`L32–39`) experts.
2. **Cortical Error Probe (`S1` Winner):** Linear hidden-state probe (`0.8867` AUROC on `n = 260` 40-layer transcripts) outperformed `prompt_only` (`0.8487`), `token_entropy` (`0.8122`), and `AccGhostMonitor` (`0.8030`); `AccGhostMonitor` is retired by default (`acc_ghost_enabled = False`).
3. **Thalamocortical `MTP-64` System 1/2 Switch + Basal Router:** Speculative gating over `FP32` Gated DeltaNet recurrent states.
4. **Hippocampal Memory & Consolidation:** `DentateGyrusSeparator` + `HippocampalConsolidator` episodic consolidation paired with `PersonalizedPageRankTripleStore` (`HippoRagMemory`) graph retrieval.
5. **Cerebellar `FastMCP` Skill Foundry:** `SymPy`, `Z3` SMT solver, and isolated Python (`bwrap`) sandbox.
6. **Air-Gapped Wake-Sleep RSI Daemon:** Physically deletes the `71.9 GB` parent checkpoint before Wake-Sleep (`0` external teacher VRAM, `0` bytes changed across all `4` base/ghost shards, `obs_max_abs_grad = 0.0`, `+1.7182` preflight `EpiC` contrast, `approx_kl = 0.0224–0.0227`).

---

## Audit & CI Integrity

- **60/60 Audit Issues Closed:** `40 CLOSED_VERIFIED`, `7 CLOSED_NEGATIVE_RESULT`, `13 CLAIM_WITHDRAWN`, `0 OPEN`, `0 PENDING_GPU` (backed by `60/60` Reviewer `verify.log` files and `63/63` cumulative defect-mutation catches; see [docs/FINAL_AUDIT_REPORT_V114.md](docs/FINAL_AUDIT_REPORT_V114.md), [docs/TECHNICAL_ISSUES_CLOSURE_LEDGER.md](docs/TECHNICAL_ISSUES_CLOSURE_LEDGER.md), and [docs/PREREGISTRATION.md](docs/PREREGISTRATION.md)).
- **Lean Codebase:** `39,177` Python lines (`src/armstrong` + `scripts`), down `59.23%` from `96,084` lines.
- **Clean-Clone Verification:** `129 passed, 2 skipped [UNTESTED_NO_CUDA], 0 failed`.

```bash
bash scripts/verify_clean_clone.sh
pytest -v
python scripts/33_run_real_layer_major_hselect_audit.py --parent-dir ~/armstrong_recovery/models/Qwen3.6-35B-A3B
```
