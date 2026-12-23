#!/usr/bin/env bash
# Project Armstrong — Rented 8x H100 / B200 Node Pipeline Launcher
# Runs full-precision BF16 CHAP profiling, physical expert surgery, and vLLM serving verification.
set -euo pipefail

CONFIG="${1:-configs/armstrong_5090.yaml}"
MODEL_DIR="${MODEL_DIR:-/workspace/models/Qwen3.6-35B-A3B}"
OUT_DIR="${OUT_DIR:-/workspace/checkpoints/armstrong-18b-a3b}"

echo "[Armstrong] Step 1/3: Generating 2,000 contrastive probes per split..."
python scripts/01_generate_probes.py --out-dir probes --count-per-split 2000

echo "[Armstrong] Step 2/3: Running full BF16 CHAP Saliency Profiling across GPUs..."
python scripts/02_run_chap_profiler.py \
  --config "${CONFIG}" \
  --probes-dir probes \
  --quant-mode bf16_auto \
  --batch-size 16 \
  --out-mask artifacts/brodmann_chap_mask.json

echo "[Armstrong] Step 3/3: Packing pruned ~18B-A3B cortical core + 16MB Ghost-Receptor table..."
python scripts/03_pack_pruned_model.py \
  --model-dir "${MODEL_DIR}" \
  --mask artifacts/brodmann_chap_mask.json \
  --out-dir "${OUT_DIR}"

echo "[Armstrong] Ready for veRL-tool Tree-GRPO training (see configs/cloud_rent_h100.yaml)."
