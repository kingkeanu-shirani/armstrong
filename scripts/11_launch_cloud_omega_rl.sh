#!/usr/bin/env bash
# Project Armstrong — Turnkey Cloud Omega RL & Gen-2/Gen-3 Cut Launcher (H100 / RTX 5090)
#
# Runs the 4-stage `scripts/12_run_omega_train_and_cut.py` pipeline:
#   Stage 1: brain_v1 Cognitive-Grammar SFT Boundary Healing (<obs> zero-loss mask, #47467-safe)
#   Stage 2: AZR + Tree-GRPO/GiGPO RLVR Self-Play Loop (exact 0.0 <obs> gradient assertion)
#   Stage 3: Full Omega Verification (09_verify_real_checkpoint.py --enable-omega, seed=2027)
#   Stage 4: Optional Gen-2 (~11.8B) & Gen-3 (~9B) Iterative CHAP + SVD + Distillation + Packing
#
# Compliance:
#   - NEVER runs `apt install nvidia-utils-*` or contacts remote SSH/RunPod hosts.
#   - Sets PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True.
#   - Enforces <=32-thread CPU partitioning when running on CPU.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

VARIANT="brodmann"
CHECKPOINT_DIR=""
OUTPUT_DIR=""
RUN_GEN2_GEN3=0
ENABLE_CONNECTOME=0
SYNTHETIC_SMOKE=0
DRY_RUN=0
SFT_STEPS=""
RLVR_STEPS=""
EVAL_PER_TRACK=""
EVAL_SEED="2027"
REPORT_PATH=""

usage() {
  cat <<'EOF'
Usage: scripts/11_launch_cloud_omega_rl.sh [OPTIONS]

Turnkey H100 / RTX 5090 launcher for Project Armstrong's 4-stage Cloud Omega RL & Cut pipeline.

Options:
  --variant brodmann|uniform128  Checkpoint variant (default: brodmann)
                                   brodmann   -> checkpoints/armstrong-18b-a3b-brodmann
                                   uniform128 -> checkpoints/armstrong-18b-a3b-uniform128
  --checkpoint-dir PATH          Explicit checkpoint directory override
  --output-dir PATH              Output directory (default: artifacts/omega_cloud_run_<variant>)
  --run-gen2-gen3                Enable Stage 4 Gen-2 (~11.8B) & Gen-3 (~9B) CHAP+SVD cut & packing
  --enable-connectome            Enable v0.7.0 3D Connectome verification, ridge healing & Matryoshka packing
  --synthetic-smoke              Run fast CPU end-to-end 4-stage synthetic smoke verification
  --sft-steps INT                Override Stage 1 SFT steps
  --rlvr-steps INT               Override Stage 2 AZR/Tree-GRPO RLVR steps
  --eval-per-track INT           Override Stage 3 per-track evaluation count
  --seed INT                     Held-out evaluation seed (default: 2027; strictly rejects 1969)
  --report-path PATH             Override atomic JSON report path
  --dry-run                      Audit environment, print exact command, and exit without executing
  -h, --help                     Show this help message and exit
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --variant)
      if [[ $# -lt 2 ]]; then
        echo "[Armstrong][ERROR] --variant requires a value (brodmann|uniform128)." >&2
        exit 2
      fi
      VARIANT="$2"
      shift 2
      ;;
    --checkpoint-dir)
      if [[ $# -lt 2 ]]; then
        echo "[Armstrong][ERROR] --checkpoint-dir requires a path." >&2
        exit 2
      fi
      CHECKPOINT_DIR="$2"
      shift 2
      ;;
    --output-dir)
      if [[ $# -lt 2 ]]; then
        echo "[Armstrong][ERROR] --output-dir requires a path." >&2
        exit 2
      fi
      OUTPUT_DIR="$2"
      shift 2
      ;;
    --run-gen2-gen3)
      RUN_GEN2_GEN3=1
      shift
      ;;
    --enable-connectome)
      ENABLE_CONNECTOME=1
      shift
      ;;
    --synthetic-smoke)
      SYNTHETIC_SMOKE=1
      shift
      ;;
    --sft-steps)
      if [[ $# -lt 2 ]]; then
        echo "[Armstrong][ERROR] --sft-steps requires an integer." >&2
        exit 2
      fi
      SFT_STEPS="$2"
      shift 2
      ;;
    --rlvr-steps)
      if [[ $# -lt 2 ]]; then
        echo "[Armstrong][ERROR] --rlvr-steps requires an integer." >&2
        exit 2
      fi
      RLVR_STEPS="$2"
      shift 2
      ;;
    --eval-per-track)
      if [[ $# -lt 2 ]]; then
        echo "[Armstrong][ERROR] --eval-per-track requires an integer." >&2
        exit 2
      fi
      EVAL_PER_TRACK="$2"
      shift 2
      ;;
    --seed)
      if [[ $# -lt 2 ]]; then
        echo "[Armstrong][ERROR] --seed requires an integer." >&2
        exit 2
      fi
      EVAL_SEED="$2"
      shift 2
      ;;
    --report-path)
      if [[ $# -lt 2 ]]; then
        echo "[Armstrong][ERROR] --report-path requires a path." >&2
        exit 2
      fi
      REPORT_PATH="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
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
    ;;
  uniform128)
    DEFAULT_CKPT="checkpoints/armstrong-18b-a3b-uniform128"
    ;;
  *)
    echo "[Armstrong][ERROR] Invalid --variant '${VARIANT}'. Must be 'brodmann' or 'uniform128'." >&2
    exit 2
    ;;
esac

if [[ -z "${CHECKPOINT_DIR}" ]]; then
  CHECKPOINT_DIR="${DEFAULT_CKPT}"
fi

if [[ -z "${OUTPUT_DIR}" ]]; then
  OUTPUT_DIR="artifacts/omega_cloud_run_${VARIANT}"
fi

if [[ "${EVAL_SEED}" == "1969" ]]; then
  echo "[Armstrong][ERROR] --seed 1969 is the CHAP calibration seed and is strictly forbidden for evaluation." >&2
  exit 2
fi

# Resolve Python virtualenv cleanly (prefer explicit PYTHON_BIN, local .venv, or shared armstrong .venv)
if [[ -n "${PYTHON_BIN:-}" ]]; then
  RESOLVED_PYTHON="${PYTHON_BIN}"
elif [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
  RESOLVED_PYTHON="${REPO_ROOT}/.venv/bin/python"
elif [[ -x "/home/keanu/projects/armstrong/.venv/bin/python" ]]; then
  RESOLVED_PYTHON="/home/keanu/projects/armstrong/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  RESOLVED_PYTHON="$(command -v python3)"
elif command -v python >/dev/null 2>&1; then
  RESOLVED_PYTHON="$(command -v python)"
else
  echo "[Armstrong][ERROR] Could not locate a usable Python interpreter." >&2
  exit 1
fi

if [[ ! -x "${RESOLVED_PYTHON}" ]]; then
  echo "[Armstrong][ERROR] Python binary is not executable: ${RESOLVED_PYTHON}" >&2
  exit 1
fi

# Enforce CUDA allocator, worktree-local PYTHONPATH, & bounded CPU thread partitioning (<=32 threads)
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-16}"
export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

echo "[Armstrong Cloud Omega RL] Repo root          : ${REPO_ROOT}"
echo "[Armstrong Cloud Omega RL] Python venv        : ${RESOLVED_PYTHON}"
echo "[Armstrong Cloud Omega RL] Variant            : ${VARIANT}"
echo "[Armstrong Cloud Omega RL] Checkpoint dir     : ${CHECKPOINT_DIR}"
echo "[Armstrong Cloud Omega RL] Output dir         : ${OUTPUT_DIR}"
echo "[Armstrong Cloud Omega RL] Eval seed          : ${EVAL_SEED}"
echo "[Armstrong Cloud Omega RL] PYTORCH_CUDA_ALLOC : ${PYTORCH_CUDA_ALLOC_CONF}"
echo "[Armstrong Cloud Omega RL] CPU threads        : OMP=${OMP_NUM_THREADS} MKL=${MKL_NUM_THREADS}"

# Check GPU visibility safely (read-only; never installs packages)
if command -v nvidia-smi >/dev/null 2>&1; then
  if GPU_INFO="$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null)"; then
    echo "[Armstrong Cloud Omega RL] Detected GPU(s)    : ${GPU_INFO}"
  else
    echo "[Armstrong Cloud Omega RL] Detected GPU(s)    : nvidia-smi present but no active GPU reported (CPU fallback)"
  fi
else
  echo "[Armstrong Cloud Omega RL] Detected GPU(s)    : nvidia-smi not found (CPU mode)"
fi

PIPELINE_SCRIPT="${REPO_ROOT}/scripts/12_run_omega_train_and_cut.py"
if [[ ! -f "${PIPELINE_SCRIPT}" ]]; then
  echo "[Armstrong][ERROR] Missing pipeline script: ${PIPELINE_SCRIPT}" >&2
  exit 1
fi

CMD=(
  "${RESOLVED_PYTHON}"
  "${PIPELINE_SCRIPT}"
  --checkpoint-dir "${CHECKPOINT_DIR}"
  --output-dir "${OUTPUT_DIR}"
  --seed "${EVAL_SEED}"
)

if [[ "${RUN_GEN2_GEN3}" == "1" ]]; then
  CMD+=(--enable-gen2-gen3-cut)
fi
if [[ "${ENABLE_CONNECTOME}" == "1" ]]; then
  CMD+=(--enable-connectome)
fi
if [[ "${SYNTHETIC_SMOKE}" == "1" ]]; then
  CMD+=(--synthetic-smoke)
fi
if [[ -n "${SFT_STEPS}" ]]; then
  CMD+=(--sft-steps "${SFT_STEPS}")
fi
if [[ -n "${RLVR_STEPS}" ]]; then
  CMD+=(--rlvr-steps "${RLVR_STEPS}")
fi
if [[ -n "${EVAL_PER_TRACK}" ]]; then
  CMD+=(--eval-per-track "${EVAL_PER_TRACK}")
fi
if [[ -n "${REPORT_PATH}" ]]; then
  CMD+=(--report-path "${REPORT_PATH}")
fi

printf '[Armstrong Cloud Omega RL] Command            :'
for arg in "${CMD[@]}"; do
  printf ' %q' "${arg}"
done
printf '\n'

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[Armstrong Cloud Omega RL] --dry-run enabled; skipping execution."
  exit 0
fi

exec "${CMD[@]}"
