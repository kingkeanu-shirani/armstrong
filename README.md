# Project Armstrong (`v1.1.1` Audit Gap Closure)

**Armstrong** is a research architecture built on **`Qwen/Qwen3.6-35B-A3B`** (upstream Hugging Face model class `Qwen3_5MoeForConditionalGeneration`, pinned revision `345d467b117d1fd5eda9b879a5988de9ae5f47a7`: 40 hybrid 3:1 Gated DeltaNet + Full Attention layers, 256 routed + 1 shared expert/layer, `hidden_size=2048`, 27-layer `visual.*` ViT encoder `0.447B`, and `mtp.*` `NextN` Multi-Token Prediction head `0.845B`).

---

## Verified Local Checkpoint Inventory (`.safetensors` Header-Derived)

| Checkpoint | Shards | Model Params | Header Total Params (incl. 40 parent routers `0.021B`) | Excised vs Parent | Disk Bytes (Decimal / Binary) |
|---|---:|---:|---:|---:|---:|
| **`Qwen/Qwen3.6-35B-A3B`** (Parent) | 26 | `35.952B` (`text=34.661B`, `visual=0.447B`, `mtp=0.845B`) | `35.952B` | `0.0%` | `71.90 GB` / `66.97 GiB` |
| **`armstrong-18b-a3b-brodmann`** (legacy dir name) | 26 + ghost | `22.895B` | **`22.916B`** | `36.3%` | **`45.83 GB`** / `42.68 GiB` (`45.79 GB` model shards) |
| **`armstrong-18b-a3b-uniform128`** (legacy dir name) | 26 + ghost | `19.835B` | **`19.856B`** | `44.8%` | **`39.71 GB`** / `36.99 GiB` (`39.67 GB` model shards) |

> [!IMPORTANT]
> **Withdrawn Unverified Claims (`v1.1.1`):**
> - Historical claims of `~18B` / `40–50%` excised on Brodmann, `4.19 / 3.97 / 2.27 / 2.22 GiB` compressed sizes, `9.9x` / `LeapQuant` / `DeltaS` / `NVFP4` results, Gaussian alarm repair, ghost-receptor nociception (S1 never passed on real GPU errors), Gauntlet / Accept / public-vault gains, `24/24` and `6/6` promotions, AZR self-play, Meta-RSI, toy RLVR fix, `4/4` tool-call recovery, `0/8 -> 1/8` gain, the `0.981` noise-perturbation stability score, open-book RAG results (the 5,500-passage corpus is unused), cluster `veRL`/EP training, stock-runtime compatibility of custom laminar/packed `config.json`, and untested `vLLM` serving are **withdrawn** (see `artifacts/provenance/historical_truth_reset.json`).
> - `beyblado5/armstrong-18b-a3b-brodmann-v070-rsi` is marked **`DEPRECATED_DIVERGED_STAGE2`** (Stage-2 SFT loss `3.01 -> 10.96`, RLVR `approx_kl = 4.38e8`) and is unconditionally rejected as a base anchor.
> - All retired experimental folders, synthetic gauntlet runners, and unverified self-improvement modules have been deleted. No self-improvement loop exists in this repository.

---

## Core Architecture (Kept Production Packages)

| Subsystem | Module Path | Description |
|---|---|---|
| **Cortical Surgery & Streaming** | `armstrong.cortex` | Layer-major `.safetensors` streaming (`~/armstrong_recovery`), default non-contrastive `REAP` (`85/38/75` laminar schedule) & opt-in contrastive `CHAP` saliency profiling, pre-`topk` `-inf` router masking + renormalization (`CaleMoEMaskRuntime`), `NextN` `mtp.*` execution, `ViT` verification, and header-derived physical size checks for `model-base-*.safetensors` and `model-deltas-*.safetensors` shards. |
| **Integrity Firewall** | `armstrong.integrity` | Machine-validated `evidence_class` schema (`random_mini`, `real_weights_cpu`, `real_weights_gpu`, `projection`, `solver_or_simulation`), mute-model `0.0` canary, non-empty all-split & per-track disjointness, format-blind prompt AUROC (`<= 0.55`), header-derived byte/param budgets, and Ring-1 AST anti-fabrication firewall. |
| **Subcortical Monitors** | `armstrong.subcortical` | Default-off (`acc_ghost_enabled=False`, `enable_brain_layout_4=False`, `enable_late_layer_prefill_skip=False`) `AccGhostMonitor` (fail-closed on missing threshold file, quorum `< 2`, or router-hash mismatch), `MtpFreeEnergyMonitor`, `ThalamusSensoryGate`, and disjoint `D_fit -> D_tune_quorum -> D_test` calibration against `token_entropy`, `1 - max_prob`, and real `MTP-KL` (`PENDING_GPU`). |
| **Memory & Cerebellum** | `armstrong.memory`, `armstrong.cerebellum` | `PersonalizedPageRankTripleStore` graph store and MCP tool server (`SymPy`, `Z3`, `bwrap`-sandboxed Python). |
| **Evaluation & Ring-0** | `armstrong.rsi` | SHA-256-locked Ring-0 evaluator (`artifacts/ring0_sha256_manifest.json`) with `bwrap`-isolated code grading, content-addressed one-shot sealed `VAULT_V2` evaluation, and chunked `lm_head` held-out perplexity (`H_select` / `H_test`). |

---

## Quickstart (Safe, Reproducible, Non-Destructive)

```bash
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-lock.txt
pip install --no-deps -e .

# 1. Run clean-clone reproducibility & integrity verification (zero untracked files)
bash scripts/verify_clean_clone.sh

# 2. Run unit & integration suite (add -m real_weights to run streamed ~/armstrong_recovery checks)
pytest -v

# 3. Build uncontaminated training-only calibration/eval splits into a dedicated directory (never overwrites real probes)
python scripts/22b_build_clean_preairgap_splits.py --out-dir data/clean_v110

# 4. Run real-weight layer-major H_select audit against ~/armstrong_recovery (writes to artifacts/exploratory_pruning_v111 by default; never overwrites locked masks)
python scripts/33_run_real_layer_major_hselect_audit.py --parent-dir ~/armstrong_recovery/models/Qwen3.6-35B-A3B
```

See [docs/AUDIT_ISSUES_REGISTER_DF11903.md](docs/AUDIT_ISSUES_REGISTER_DF11903.md), [docs/TECHNICAL_ISSUES_CLOSURE_LEDGER.md](docs/TECHNICAL_ISSUES_CLOSURE_LEDGER.md), [docs/PREREGISTRATION.md](docs/PREREGISTRATION.md), and `.licenses/` for provenance, licensing (`Apache-2.0`; `GSM-Symbolic` is `CC-BY-NC-ND-4.0` non-commercial evaluation only), and pre-registered stopping rules.
