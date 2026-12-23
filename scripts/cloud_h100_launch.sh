#!/usr/bin/env bash
# Project Armstrong — Turnkey 8x H100 / B200 Cloud Surgery, Calibration & Hub Upload Launcher
# Runs:
#   1. Disjoint --real-hf probe generation (calibration seed=1969 vs held-out eval seed=2027)
#   2. Full BF16 CHAP Saliency Profiling -> artifacts/brodmann_chap_mask.json
#   3. Uniform-128 ablation mask derivation -> artifacts/uniform128_chap_mask.json
#   4. Physical safetensors packing for BOTH uniform-128 and Brodmann laminar checkpoints
#   5. Proof-1 Ghost-Receptor AUROC evaluation & threshold calibration on seed=2027 probes
#   6. Checkpoint integrity verification (--dry-run always) + optional private HF Hub push
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
CONFIG="${1:-configs/armstrong_5090.yaml}"
MODEL_DIR="${MODEL_DIR:-/workspace/models/Qwen3.6-35B-A3B}"
OUT_ROOT="${OUT_ROOT:-/workspace/checkpoints}"

CALIB_PROBES_DIR="${CALIB_PROBES_DIR:-probes}"
EVAL_PROBES_DIR="${EVAL_PROBES_DIR:-probes_eval_2027}"
CALIB_COUNT="${CALIB_COUNT:-2000}"
EVAL_COUNT="${EVAL_COUNT:-500}"
BATCH_SIZE="${BATCH_SIZE:-16}"
UNIFORM_EXPERTS="${UNIFORM_EXPERTS:-128}"

BRODMANN_MASK="artifacts/brodmann_chap_mask.json"
UNIFORM_MASK="artifacts/uniform128_chap_mask.json"
OUT_UNIFORM="${OUT_ROOT}/armstrong-18b-a3b-uniform128"
OUT_BRODMANN="${OUT_ROOT}/armstrong-18b-a3b-brodmann"

PUSH_TO_HF="${PUSH_TO_HF:-0}"
HF_REPO_BRODMANN="${HF_REPO_BRODMANN:-}"
HF_REPO_UNIFORM="${HF_REPO_UNIFORM:-}"

mkdir -p artifacts "${OUT_ROOT}"

echo "[Armstrong] Step 1/6: Generating disjoint --real-hf calibration (seed=1969) & eval (seed=2027) probes..."
"${PYTHON_BIN}" scripts/01_generate_probes.py \
  --out-dir "${CALIB_PROBES_DIR}" \
  --count-per-split "${CALIB_COUNT}" \
  --seed 1969 \
  --real-hf

"${PYTHON_BIN}" scripts/01_generate_probes.py \
  --out-dir "${EVAL_PROBES_DIR}" \
  --count-per-split "${EVAL_COUNT}" \
  --seed 2027 \
  --real-hf

echo "[Armstrong] Step 2/6: Running full BF16 CHAP Saliency Profiling..."
CHAP_EXTRA_FLAGS=()
if [[ -n "${CHAP_EXTRA_ARGS:-}" ]]; then
  read -r -a CHAP_EXTRA_FLAGS <<< "${CHAP_EXTRA_ARGS}"
fi
"${PYTHON_BIN}" scripts/02_run_chap_profiler.py \
  --config "${CONFIG}" \
  --probes-dir "${CALIB_PROBES_DIR}" \
  --quant-mode bf16_auto \
  --batch-size "${BATCH_SIZE}" \
  --max-len "${MAX_LEN:-512}" \
  --out-mask "${BRODMANN_MASK}" \
  ${CHAP_EXTRA_FLAGS[@]+"${CHAP_EXTRA_FLAGS[@]}"}
  --probes-dir "${CALIB_PROBES_DIR}" \
  --quant-mode bf16_auto \
  --batch-size "${BATCH_SIZE}" \
  --max-len "${MAX_LEN:-512}" \
  --out-mask "${BRODMANN_MASK}" ${CHAP_EXTRA_ARGS:-}

echo "[Armstrong] Step 3/6: Deriving uniform-${UNIFORM_EXPERTS} ablation mask from ${BRODMANN_MASK}..."
"${PYTHON_BIN}" - "${BRODMANN_MASK}" "${UNIFORM_MASK}" "${UNIFORM_EXPERTS}" <<'PY'
import sys
from armstrong.cortex.chap_surgery import BrodmannLaminarMask, LayerMaskSpec

src_path, dst_path, target_k_str = sys.argv[1], sys.argv[2], sys.argv[3]
target_k = int(target_k_str)

src_mask = BrodmannLaminarMask.load_json(src_path)
k_keep = min(target_k, src_mask.num_experts_per_layer)

uniform_mask = BrodmannLaminarMask(
    model_id=src_mask.model_id,
    num_layers=src_mask.num_layers,
    num_experts_per_layer=src_mask.num_experts_per_layer,
)

for l_idx, spec in sorted(src_mask.layers.items()):
    super_kept = list(spec.super_experts[:k_keep])
    active_set = set(super_kept)
    ranked = sorted(
        range(src_mask.num_experts_per_layer),
        key=lambda e: spec.chap_scores[e],
        reverse=True,
    )
    for exp_id in ranked:
        if len(active_set) >= k_keep:
            break
        active_set.add(exp_id)

    orig_fact = set(spec.ghost_fact_experts)
    orig_calc = set(spec.ghost_calc_experts)
    ghost_fact, ghost_calc, ghost_idle = [], [], []
    for exp_id in range(src_mask.num_experts_per_layer):
        if exp_id in active_set:
            continue
        if exp_id in orig_fact:
            ghost_fact.append(exp_id)
        elif exp_id in orig_calc:
            ghost_calc.append(exp_id)
        else:
            ghost_idle.append(exp_id)

    uniform_mask.layers[l_idx] = LayerMaskSpec(
        layer_idx=l_idx,
        active_experts=sorted(active_set),
        super_experts=sorted(super_kept),
        ghost_fact_experts=ghost_fact,
        ghost_calc_experts=ghost_calc,
        ghost_dormant_experts=ghost_idle,
        chap_scores=list(spec.chap_scores),
    )

uniform_mask.save_json(dst_path)
print(f"[Armstrong] Saved uniform-{k_keep} ablation mask -> {dst_path}")
PY

echo "[Armstrong] Step 4/6: Packing uniform-${UNIFORM_EXPERTS} & Brodmann laminar checkpoints..."
"${PYTHON_BIN}" scripts/03_pack_pruned_model.py \
  --model-dir "${MODEL_DIR}" \
  --mask "${UNIFORM_MASK}" \
  --out-dir "${OUT_UNIFORM}"

"${PYTHON_BIN}" scripts/03_pack_pruned_model.py \
  --model-dir "${MODEL_DIR}" \
  --mask "${BRODMANN_MASK}" \
  --out-dir "${OUT_BRODMANN}"

echo "[Armstrong] Step 5/6: Measuring Proof-1 Ghost-Receptor AUROC on held-out seed=2027 probes..."
"${PYTHON_BIN}" scripts/06_measure_ghost_auroc.py \
  --config "${CONFIG}" \
  --mask "${BRODMANN_MASK}" \
  --probes-dir "${EVAL_PROBES_DIR}" \
  --seed 2027 \
  --count-per-split "${EVAL_COUNT}" \
  --quant-mode bf16_auto \
  --batch-size "${BATCH_SIZE}" \
  --out-report artifacts/ghost_auroc_report.json \
  --out-thresholds artifacts/calibrated_ghost_thresholds.json

echo "[Armstrong] Step 6/6: Verifying packed checkpoints (--dry-run) & optional Hugging Face Hub push..."
"${PYTHON_BIN}" scripts/07_push_hf_checkpoint.py \
  --checkpoint-dir "${OUT_BRODMANN}" \
  --dry-run

"${PYTHON_BIN}" scripts/07_push_hf_checkpoint.py \
  --checkpoint-dir "${OUT_UNIFORM}" \
  --dry-run

if [[ "${PUSH_TO_HF}" == "1" ]]; then
  if [[ -n "${HF_REPO_BRODMANN}" ]]; then
    echo "[Armstrong] Pushing Brodmann checkpoint to ${HF_REPO_BRODMANN} (private)..."
    "${PYTHON_BIN}" scripts/07_push_hf_checkpoint.py \
      --checkpoint-dir "${OUT_BRODMANN}" \
      --repo-id "${HF_REPO_BRODMANN}" \
      --private \
      --commit-message "Upload verified Armstrong Brodmann laminar checkpoint"
  fi
  if [[ -n "${HF_REPO_UNIFORM}" ]]; then
    echo "[Armstrong] Pushing Uniform-${UNIFORM_EXPERTS} checkpoint to ${HF_REPO_UNIFORM} (private)..."
    "${PYTHON_BIN}" scripts/07_push_hf_checkpoint.py \
      --checkpoint-dir "${OUT_UNIFORM}" \
      --repo-id "${HF_REPO_UNIFORM}" \
      --private \
      --commit-message "Upload verified Armstrong uniform-${UNIFORM_EXPERTS} ablation checkpoint"
  fi
else
  echo "[Armstrong] Skipping HF Hub upload (set PUSH_TO_HF=1 and HF_REPO_BRODMANN / HF_REPO_UNIFORM to push)."
fi

echo "[Armstrong] Cloud surgery, Proof-1 AUROC calibration, and checkpoint verification complete."
