#!/usr/bin/env bash
# Project Armstrong — Single-Command 80 GB H100 Cloud Connectome + Air-Gapped Pure RSI Launcher (v0.7.0)
#
# Chains:
#   Stage 1: scripts/09_verify_real_checkpoint.py --enable-omega --enable-connectome
#            (live 40-layer sentinel Ghost calibration on disjoint seed=2026 -> sentinel_ghost_thresholds.json)
#   Stage 2: scripts/12_run_omega_train_and_cut.py --enable-connectome [--enable-gen2-gen3-cut]
#            (80 GB H100 VRAM-safe brain_v1 SFT + AZR/Tree-GRPO RLVR + trained checkpoint export)
#   Stage 3: ARMSTRONG_PURE_RSI_AIRGAP=1 scripts/15_run_real_checkpoint_pure_rsi.py
#            (22.89B single-checkpoint air-gapped 4-rung endogenous RSI + Vault McNemar + final_checkpoint)
#
# Compliance:
#   - NEVER runs `apt install nvidia-utils-*` or contacts remote SSH/RunPod hosts.
#   - Exports PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True.
#   - Enforces <=32-thread CPU partitioning when running on CPU.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

VARIANT="brodmann"
CHECKPOINT_DIR=""
BASE_MODEL_DIR=""
OUTPUT_DIR=""
GENERATIONS="5"
RUN_GEN2_GEN3=0
COMPRESS_AND_HEAL=""
V080_HYPER_COMPACT=0
V080_PACK_FORMAT="mixed2p5_uint8"
CLOUD_RUNPOD_V080=0
HF_SOURCE_REPO="beyblado5/armstrong-18b-a3b-brodmann-v070-rsi"
HF_TARGET_REPO="beyblado5/armstrong-18b-a3b-brodmann-v080-edge-2p5b"
MAX_CHECKPOINT_GB="5.00"
SYNTHETIC_SMOKE=0
DRY_RUN=0
THRESHOLD_CAL_SEED="2026"
EVAL_SEED="2027"

usage() {
  cat <<'EOF'
Usage: scripts/16_launch_cloud_connectome_pure_rsi.sh [OPTIONS]

Single-command 80 GB H100 cloud launcher chaining:
  Stage 1: 09_verify_real_checkpoint.py --enable-omega --enable-connectome --sentinel-filter (40L Ghost calibration)
  Stage 2: 12_run_omega_train_and_cut.py --enable-connectome (VRAM-safe SFT + AZR RLVR + optional Gen-2/Gen-3 cut)
  Stage 3: ARMSTRONG_PURE_RSI_AIRGAP=1 15_run_real_checkpoint_pure_rsi.py (Air-gapped 4-rung Pure RSI + Vault McNemar)
  Stage 4: (Optional --compress-and-heal 2.5bit|ternary) ARMSTRONG_PURE_RSI_AIRGAP=1 17_run_compression_self_heal_rsi.py

Options:
  --variant brodmann|uniform128  Packed checkpoint variant (default: brodmann)
                                   brodmann   -> checkpoints/armstrong-18b-a3b-brodmann
                                   uniform128 -> checkpoints/armstrong-18b-a3b-uniform128
  --checkpoint-dir PATH          Explicit packed checkpoint directory override
  --base-model-dir PATH          Optional unpruned Qwen3.6-35B-A3B base model directory
                                   (passed to Stage 1 base comparison; also packs checkpoint if missing)
  --output-dir PATH              Root output directory (default: artifacts/cloud_connectome_pure_rsi_<variant>)
  --generations INT              Number of air-gapped Pure RSI generations (default: 5)
  --run-gen2-gen3                Pass --enable-gen2-gen3-cut to Stage 2 (Gen-2 ~11.8B & Gen-3 ~9B cuts)
  --compress-and-heal MODE       Optional Stage 4 low-bit compression + 4-rung self-healing RSI (2.5bit|ternary)
  --v080-hyper-compact           Optional Stage 5 v0.8.0 Brain Layout 3.0 + physical uint8 pack + 5-rung Hyper-RSI
  --v080-pack-format FMT         Physical bitpack format (mixed2p5_uint8|hybrid_hub4_uint8|ternary_uint8)
  --cloud-runpod-v080            Delegate to unattended RunPod driver scripts/20_runpod_v080_edge_cloud_driver.py
  --hf-source-repo REPO          Source HF repo for --cloud-runpod-v080
  --hf-target-repo REPO          Target private HF repo for --cloud-runpod-v080
  --max-checkpoint-gb FLOAT      Physical checkpoint byte cap before HF push (default: 5.30)
  --dry-run                      Audit environment, print exact chained commands, and exit 0
  --synthetic-smoke              Run fast CPU end-to-end 3-stage synthetic smoke pipeline
  -h, --help                     Show this help message and exit
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --variant)
      [[ $# -ge 2 ]] || { echo "[Armstrong][ERROR] --variant requires brodmann|uniform128." >&2; exit 2; }
      VARIANT="$2"
      shift 2
      ;;
    --checkpoint-dir)
      [[ $# -ge 2 ]] || { echo "[Armstrong][ERROR] --checkpoint-dir requires a path." >&2; exit 2; }
      CHECKPOINT_DIR="$2"
      shift 2
      ;;
    --base-model-dir)
      [[ $# -ge 2 ]] || { echo "[Armstrong][ERROR] --base-model-dir requires a path." >&2; exit 2; }
      BASE_MODEL_DIR="$2"
      shift 2
      ;;
    --output-dir)
      [[ $# -ge 2 ]] || { echo "[Armstrong][ERROR] --output-dir requires a path." >&2; exit 2; }
      OUTPUT_DIR="$2"
      shift 2
      ;;
    --generations)
      [[ $# -ge 2 ]] || { echo "[Armstrong][ERROR] --generations requires an integer." >&2; exit 2; }
      GENERATIONS="$2"
      shift 2
      ;;
    --run-gen2-gen3)
      RUN_GEN2_GEN3=1
      shift
      ;;
    --compress-and-heal)
      [[ $# -ge 2 ]] || { echo "[Armstrong][ERROR] --compress-and-heal requires 2.5bit|ternary." >&2; exit 2; }
      COMPRESS_AND_HEAL="$2"
      shift 2
      ;;
    --v080-hyper-compact)
      V080_HYPER_COMPACT=1
      shift
      ;;
    --v080-pack-format)
      [[ $# -ge 2 ]] || { echo "[Armstrong][ERROR] --v080-pack-format requires mixed2p5_uint8|hybrid_hub4_uint8|ternary_uint8." >&2; exit 2; }
      V080_PACK_FORMAT="$2"
      shift 2
      ;;
    --cloud-runpod-v080)
      CLOUD_RUNPOD_V080=1
      shift
      ;;
    --hf-source-repo)
      [[ $# -ge 2 ]] || { echo "[Armstrong][ERROR] --hf-source-repo requires a repo ID." >&2; exit 2; }
      HF_SOURCE_REPO="$2"
      shift 2
      ;;
    --hf-target-repo)
      [[ $# -ge 2 ]] || { echo "[Armstrong][ERROR] --hf-target-repo requires a repo ID." >&2; exit 2; }
      HF_TARGET_REPO="$2"
      shift 2
      ;;
    --max-checkpoint-gb)
      [[ $# -ge 2 ]] || { echo "[Armstrong][ERROR] --max-checkpoint-gb requires a number." >&2; exit 2; }
      MAX_CHECKPOINT_GB="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --synthetic-smoke)
      SYNTHETIC_SMOKE=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[Armstrong][ERROR] Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

case "${VARIANT}" in
  brodmann)
    DEFAULT_CKPT="checkpoints/armstrong-18b-a3b-brodmann"
    DEFAULT_MASK="artifacts/cloud_phase2/brodmann_chap_mask.json"
    ;;
  uniform128)
    DEFAULT_CKPT="checkpoints/armstrong-18b-a3b-uniform128"
    DEFAULT_MASK="artifacts/cloud_phase2/uniform128_chap_mask.json"
    ;;
  *)
    echo "[Armstrong][ERROR] Unsupported --variant '${VARIANT}'. Expected 'brodmann' or 'uniform128'." >&2
    exit 2
    ;;
esac

if [[ -z "${CHECKPOINT_DIR}" ]]; then
  CHECKPOINT_DIR="${DEFAULT_CKPT}"
fi

if [[ -z "${OUTPUT_DIR}" ]]; then
  if [[ "${SYNTHETIC_SMOKE}" -eq 1 ]]; then
    OUTPUT_DIR="artifacts/cloud_connectome_pure_rsi_smoke"
  else
    OUTPUT_DIR="artifacts/cloud_connectome_pure_rsi_${VARIANT}"
  fi
fi

# Resolve Python interpreter cleanly (prefer local workspace .venv)
if [[ -n "${ARMSTRONG_PYTHON:-}" && -x "${ARMSTRONG_PYTHON}" ]]; then
  PYTHON_BIN="${ARMSTRONG_PYTHON}"
elif [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
  PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
elif [[ -x "/home/keanu/projects/armstrong/.venv/bin/python" ]]; then
  PYTHON_BIN="/home/keanu/projects/armstrong/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python3)"
else
  echo "[Armstrong][ERROR] Could not locate Python interpreter." >&2
  exit 1
fi

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

CPU_THREADS="${OMP_NUM_THREADS:-8}"
if ! [[ "${CPU_THREADS}" =~ ^[0-9]+$ ]] || [[ "${CPU_THREADS}" -lt 1 ]]; then
  CPU_THREADS=8
elif [[ "${CPU_THREADS}" -gt 32 ]]; then
  CPU_THREADS=32
fi
export OMP_NUM_THREADS="${CPU_THREADS}"
export MKL_NUM_THREADS="${CPU_THREADS}"
export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

STAGE1_DIR="${OUTPUT_DIR}/stage1_verify"
STAGE2_DIR="${OUTPUT_DIR}/stage2_omega"
STAGE3_DIR="${OUTPUT_DIR}/stage3_pure_rsi"
STAGE4_DIR="${OUTPUT_DIR}/stage4_compress_self_heal"
STAGE5_DIR="${OUTPUT_DIR}/stage5_v080_hyper_compact"
SENTINEL_JSON="${STAGE1_DIR}/sentinel_ghost_thresholds.json"
STAGE2_TRAINED_CKPT="${STAGE2_DIR}/trained_checkpoint"

if [[ "${CLOUD_RUNPOD_V080}" -eq 1 ]]; then
  DRIVER_CMD=(
    "${PYTHON_BIN}" "${REPO_ROOT}/scripts/20_runpod_v080_edge_cloud_driver.py"
    --source-repo "${HF_SOURCE_REPO}"
    --target-repo "${HF_TARGET_REPO}"
    --pack-format "${V080_PACK_FORMAT}"
    --pack-profile option_a
    --generations "${GENERATIONS}"
    --max-checkpoint-gb "${MAX_CHECKPOINT_GB}"
    --output-dir "${OUTPUT_DIR}"
  )
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    DRIVER_CMD+=(--dry-run)
  fi
  echo "[Armstrong][CLOUD-RUNPOD-V080] Delegating to unattended driver:"
  printf '  %q' "${DRIVER_CMD[@]}"
  echo ""
  exec "${DRIVER_CMD[@]}"
fi

STAGE5_CMD=()
if [[ "${V080_HYPER_COMPACT}" -eq 1 ]]; then
  case "${V080_PACK_FORMAT}" in
    mixed2p5_uint8|hybrid_hub4_uint8|ternary_uint8)
      ;;
    *)
      echo "[Armstrong][ERROR] Unsupported --v080-pack-format '${V080_PACK_FORMAT}'. Expected mixed2p5_uint8|hybrid_hub4_uint8|ternary_uint8." >&2
      exit 2
      ;;
  esac
  STAGE5_CMD=(
    "${PYTHON_BIN}" "${REPO_ROOT}/scripts/18_run_v080_neuromorphic_hyper_rsi.py"
    --pack-format "${V080_PACK_FORMAT}"
    --generations "${GENERATIONS}"
    --output-dir "${STAGE5_DIR}"
  )
  if [[ "${SYNTHETIC_SMOKE}" -eq 1 ]]; then
    STAGE5_CMD+=(--synthetic-smoke)
  else
    STAGE5_CMD+=(--checkpoint-dir "${STAGE3_DIR}/final_checkpoint")
  fi
fi

STAGE4_CMD=()
if [[ -n "${COMPRESS_AND_HEAL}" ]]; then
  case "${COMPRESS_AND_HEAL}" in
    2.5bit)
      COMP_PROFILE="mixed_2p5bit"
      ;;
    ternary)
      COMP_PROFILE="ternary_1p58bit"
      ;;
    *)
      echo "[Armstrong][ERROR] Unsupported --compress-and-heal '${COMPRESS_AND_HEAL}'. Expected '2.5bit' or 'ternary'." >&2
      exit 2
      ;;
  esac
  STAGE4_CMD=(
    "${PYTHON_BIN}" "${REPO_ROOT}/scripts/17_run_compression_self_heal_rsi.py"
    --compression-profile "${COMP_PROFILE}"
    --structural-cut "$( [[ "${RUN_GEN2_GEN3}" -eq 1 ]] && echo "gen3" || echo "none" )"
    --generations "${GENERATIONS}"
    --difficulty frontier
    --output-dir "${STAGE4_DIR}"
  )
  if [[ "${SYNTHETIC_SMOKE}" -eq 1 ]]; then
    STAGE4_CMD+=(--synthetic-smoke)
  else
    STAGE4_CMD+=(--checkpoint-dir "${STAGE3_DIR}/final_checkpoint")
  fi
fi

# Optional Stage 0: materialize packed checkpoint from --base-model-dir if missing
PACK_CMD=()
if [[ "${SYNTHETIC_SMOKE}" -eq 0 && -n "${BASE_MODEL_DIR}" && ! -d "${CHECKPOINT_DIR}" ]]; then
  PACK_CMD=(
    "${PYTHON_BIN}" "${REPO_ROOT}/scripts/03_pack_pruned_checkpoint.py"
    --model-dir "${BASE_MODEL_DIR}"
    --mask-json "${REPO_ROOT}/${DEFAULT_MASK}"
    --out-dir "${CHECKPOINT_DIR}"
  )
fi

# Stage 1: 40-Layer Sentinel Ghost Calibration + Proof-2 + Omega + Connectome Verification
STAGE1_CMD=(
  "${PYTHON_BIN}" "${REPO_ROOT}/scripts/09_verify_real_checkpoint.py"
  --enable-omega
  --enable-connectome
  --seed "${EVAL_SEED}"
  --threshold-calibration-seed "${THRESHOLD_CAL_SEED}"
  --sentinel-filter
  --output-dir "${STAGE1_DIR}"
  --out-sentinel-thresholds "${SENTINEL_JSON}"
)
if [[ "${SYNTHETIC_SMOKE}" -eq 1 ]]; then
  STAGE1_CMD+=(--synthetic --per-track 2 --max-new-tokens 16)
else
  STAGE1_CMD+=(--checkpoint-dir "${CHECKPOINT_DIR}" --per-track 20)
  if [[ -n "${BASE_MODEL_DIR}" ]]; then
    STAGE1_CMD+=(--base-model-dir "${BASE_MODEL_DIR}")
  fi
fi

# Stage 2: 80 GB H100 VRAM-Safe brain_v1 SFT + AZR/Tree-GRPO RLVR + Connectome (+ Optional Gen-2/Gen-3 Cut)
STAGE2_CMD=(
  "${PYTHON_BIN}" "${REPO_ROOT}/scripts/12_run_omega_train_and_cut.py"
  --enable-connectome
  --sentinel-thresholds "${SENTINEL_JSON}"
  --save-trained-checkpoint "${STAGE2_TRAINED_CKPT}"
  --output-dir "${STAGE2_DIR}"
  --seed "${EVAL_SEED}"
)
if [[ "${SYNTHETIC_SMOKE}" -eq 1 ]]; then
  STAGE2_CMD+=(--synthetic-smoke --sft-steps 2 --rlvr-steps 2 --eval-per-track 2)
else
  STAGE2_CMD+=(--checkpoint-dir "${CHECKPOINT_DIR}")
fi
if [[ "${RUN_GEN2_GEN3}" -eq 1 ]]; then
  STAGE2_CMD+=(--enable-gen2-gen3-cut)
fi

# Stage 3: Air-Gapped 22.89B Pure Endogenous 4-Rung RSI + Vault McNemar + Final Packed Checkpoint
STAGE3_CMD=(
  "${PYTHON_BIN}" "${REPO_ROOT}/scripts/15_run_real_checkpoint_pure_rsi.py"
  --sentinel-thresholds "${SENTINEL_JSON}"
  --threshold-calibration-seed "${THRESHOLD_CAL_SEED}"
  --output-dir "${STAGE3_DIR}"
  --generations "${GENERATIONS}"
)
if [[ "${SYNTHETIC_SMOKE}" -eq 1 ]]; then
  STAGE3_CMD+=(--synthetic-smoke --per-track 2)
else
  STAGE3_CMD+=(--checkpoint-dir "${STAGE2_TRAINED_CKPT}")
fi

echo "=============================================================================="
echo " Project Armstrong — v0.7.0 Cloud Connectome + Air-Gapped Pure RSI Pipeline"
echo "=============================================================================="
echo "  Repo Root              : ${REPO_ROOT}"
echo "  Python                 : ${PYTHON_BIN}"
echo "  Variant                : ${VARIANT}"
echo "  Checkpoint Dir         : ${CHECKPOINT_DIR}"
echo "  Base Model Dir         : ${BASE_MODEL_DIR:-<none>}"
echo "  Output Dir             : ${OUTPUT_DIR}"
echo "  Generations            : ${GENERATIONS}"
echo "  Run Gen-2/Gen-3 Cut    : ${RUN_GEN2_GEN3}"
echo "  Compress & Heal Mode   : ${COMPRESS_AND_HEAL:-<disabled>}"
echo "  v0.8.0 Hyper-Compact   : ${V080_HYPER_COMPACT} (${V080_PACK_FORMAT})"
echo "  Synthetic Smoke        : ${SYNTHETIC_SMOKE}"
echo "  Dry Run                : ${DRY_RUN}"
echo "  PYTORCH_CUDA_ALLOC_CONF: ${PYTORCH_CUDA_ALLOC_CONF}"
echo "  CPU Threads            : ${CPU_THREADS}"
echo "=============================================================================="

if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo "[Armstrong][DRY-RUN] Chained H100 execution plan:"
  if [[ ${#PACK_CMD[@]} -gt 0 ]]; then
    echo "  [Stage 0 — Pack Checkpoint]"
    printf '    %q' "${PACK_CMD[@]}"
    echo ""
  fi
  echo "  [Stage 1 — 40L Sentinel Ghost Calibration + Proof-2/Omega/Connectome]"
  printf '    %q' "${STAGE1_CMD[@]}"
  echo ""
  echo "  [Stage 2 — 80GB H100 VRAM-Safe SFT + AZR RLVR + Connectome]"
  printf '    %q' "${STAGE2_CMD[@]}"
  echo ""
  echo "  [Stage 3 — Air-Gapped 22.89B Pure Endogenous RSI (ARMSTRONG_PURE_RSI_AIRGAP=1)]"
  printf '    ARMSTRONG_PURE_RSI_AIRGAP=1'
  printf ' %q' "${STAGE3_CMD[@]}"
  echo ""
  if [[ ${#STAGE4_CMD[@]} -gt 0 ]]; then
    echo "  [Stage 4 — Air-Gapped ${COMPRESS_AND_HEAL} Compression + 4-Rung Self-Healing RSI (ARMSTRONG_PURE_RSI_AIRGAP=1)]"
    printf '    ARMSTRONG_PURE_RSI_AIRGAP=1'
    printf ' %q' "${STAGE4_CMD[@]}"
    echo ""
  fi
  if [[ ${#STAGE5_CMD[@]} -gt 0 ]]; then
    echo "  [Stage 5 — Air-Gapped v0.8.0 Brain Layout 3.0 + ${V080_PACK_FORMAT} Pack + 5-Rung Hyper-RSI (ARMSTRONG_PURE_RSI_AIRGAP=1)]"
    printf '    ARMSTRONG_PURE_RSI_AIRGAP=1'
    printf ' %q' "${STAGE5_CMD[@]}"
    echo ""
  fi
  exit 0
fi

cd "${REPO_ROOT}"

if [[ ${#PACK_CMD[@]} -gt 0 ]]; then
  echo "[Armstrong][Stage 0] Packing pruned checkpoint from ${BASE_MODEL_DIR} -> ${CHECKPOINT_DIR}..."
  "${PACK_CMD[@]}"
fi

if [[ "${SYNTHETIC_SMOKE}" -eq 0 && ! -d "${CHECKPOINT_DIR}" ]]; then
  echo "[Armstrong][ERROR] Packed checkpoint directory not found: ${CHECKPOINT_DIR}" >&2
  echo "[Armstrong][HINT] Provide --base-model-dir <path> to pack it automatically, or pass --synthetic-smoke." >&2
  exit 1
fi

echo "[Armstrong][Stage 1] Running 40L Sentinel Ghost Calibration + Proof-2/Omega/Connectome..."
"${STAGE1_CMD[@]}"

echo "[Armstrong][Stage 2] Running VRAM-Safe brain_v1 SFT + AZR RLVR + Connectome..."
"${STAGE2_CMD[@]}"

echo "[Armstrong][Stage 3] Running Air-Gapped Pure Endogenous RSI (ARMSTRONG_PURE_RSI_AIRGAP=1)..."
ARMSTRONG_PURE_RSI_AIRGAP=1 "${STAGE3_CMD[@]}"

if [[ ${#STAGE4_CMD[@]} -gt 0 ]]; then
  echo "[Armstrong][Stage 4] Running Air-Gapped ${COMPRESS_AND_HEAL} Compression + Self-Healing RSI..."
  ARMSTRONG_PURE_RSI_AIRGAP=1 "${STAGE4_CMD[@]}"
fi

if [[ ${#STAGE5_CMD[@]} -gt 0 ]]; then
  echo "[Armstrong][Stage 5] Running Air-Gapped v0.8.0 Neuromorphic Hyper-Compact RSI (${V080_PACK_FORMAT})..."
  ARMSTRONG_PURE_RSI_AIRGAP=1 "${STAGE5_CMD[@]}"
fi

echo "[Armstrong][DONE] Complete v0.8.0 Connectome + Pure/Hyper RSI pipeline finished -> ${OUTPUT_DIR}"
echo "  Final self-improved checkpoint ready for HF push: ${STAGE3_DIR}/final_checkpoint"
