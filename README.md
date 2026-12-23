# Project Armstrong

> *"One small step for open-weight parameter budgets, one giant leap toward general intelligence."*

**Armstrong** is a neuromorphic cognitive architecture built on top of **`Qwen/Qwen3.6-35B-A3B`** (`Qwen3_5MoeForConditionalGeneration`: 40 hybrid layers of 3:1 Gated DeltaNet + Gated Full Attention, 256 routed experts + 1 shared expert per layer, 262K context, native ViT vision encoder, and `NEXTN` Multi-Token Prediction heads).

Instead of asking static neural weights to act simultaneously as an encyclopedia, pocket calculator, logician, and critic, Armstrong performs **Brodmann-style developmental MoE surgery**—excising roughly 40%–50% of total parameters (closed-book trivia and rote arithmetic circuits) while surrounding the surviving **~18B total / ~2.5B–3B active cortical core** with specialized biological subcortical loops.

---

## Anatomical Architecture

| Biological Subsystem | Module Path | Engineering Mechanism |
|---|---|---|
| **Laminar Neocortex** | `armstrong.cortex` | **Contrastive Hebbian / Anti-Hebbian Plasticity (CHAP)** across the 40 layers (10,240 routed experts). Preserves shared experts & top-5% universal "Super Experts", lightly trims Layers `0–11` & `32–39`, and deeply excises trivia/arithmetic experts in associative Layers `12–31`. Includes Cale/REAP closed-form top-$k$ router renormalization. |
| **Anterior Cingulate Cortex (ACC)** | `armstrong.subcortical.acc_ghost_monitor` | **Ghost-Receptor Nociception:** Retains the tiny `2048`-dim router rows of excised experts (~16 MB across the entire model) tagged as `GHOST_FACT` or `GHOST_CALC`. When pre-mask router probability mass hits excised receptors, ACC fires an epistemic interrupt *before* hallucinated tokens are emitted. |
| **Thalamocortical Loop & Basal Ganglia** | `armstrong.subcortical.mtp_free_energy`, `thalamus_gate`, `basal_router` | **Active Inference (`NEXTN` Free Energy):** Tracks Jensen-Shannon / KL divergence between Qwen 3.6's native MTP head and main LM head to toggle **System 1** fast reflex decoding vs. **System 2** counterfactual verification and compulsory MCP tool dispatch, with AST/diff observation compression. |
| **Hippocampal Complex** | `armstrong.memory` | **Dual Plasticity (`Titans` + `HippoRAG`):** High-surprise prediction errors update a fast-weight low-rank test-time memory adapter with adaptive weight decay alongside a Personalized PageRank entity-causality graph. |
| **Cerebellum** | `armstrong.cerebellum` | **Verified Skill Foundry:** Compiles multi-step deliberate Python/SymPy trajectories into typed, AST-audited, property-fuzzed deterministic MCP tools hot-mounted at runtime. |
| **Sleep Spindle Daemon** | `armstrong.sleep` | **Slow-Wave / REM Consolidation:** Offline replay recalibrates per-layer Ghost thresholds $\tau_l$, prunes flaky Cerebellar tools, and prepares QLoRA / GRPO preference pairs. |

---

## Hardware Profiles

1. **Local Workstation (`configs/armstrong_5090.yaml` — 1x NVIDIA RTX 5090 32 GB GDDR7):**
   - Layer-streamed BF16/FP8 CHAP saliency profiling (<12 GB peak VRAM).
   - Full neuromorphic runtime in Blackwell `NVFP4` / `FP8` (~11.5–14.5 GB cortical weights after surgery + ~14 GB headroom for 262K hybrid DeltaNet KV cache, Ghost monitor, Titans fast weights, and tree rollouts).
2. **Rented Cloud Cluster (`configs/cloud_rent_h100.yaml` — 4x–8x H100 / B200):**
   - Full-dataset BF16 CHAP profiling with Expert Parallelism (`EP=4`), teacher-rewritten MCP trajectory distillation, and multi-turn `veRL-tool` Tree-GRPO training (`scripts/cloud_h100_launch.sh`).

---

## Quickstart

```bash
pip install -e ".[dev]"

# 1. Run full unit & neuromorphic integration test suite (no GPU download required)
pytest -v

# 2. Generate Contrastive Calibration Probes (D_reason, D_trivia, D_arith)
python scripts/01_generate_probes.py --out-dir probes --count-per-split 200

# 3. Run a fast synthetic end-to-end cognitive loop smoke test (CHAP + Ghost ACC + SymPy/HippoRAG + Cerebellum)
armstrong-demo

# 4. Profile live Qwen/Qwen3.6-35B-A3B on your RTX 5090 (or rented H100s) and export Brodmann mask + Ghost table
python scripts/02_run_chap_profiler.py \
    --config configs/armstrong_5090.yaml \
    --probes-dir probes \
    --out-mask artifacts/brodmann_chap_mask.json

# 5. Physically strip excised expert MLP tensors from safetensors shards while preserving Ghost router rows
python scripts/03_pack_pruned_model.py \
    --model-dir /path/to/Qwen3.6-35B-A3B \
    --mask artifacts/brodmann_chap_mask.json \
    --out-dir checkpoints/armstrong-18b-a3b
```
