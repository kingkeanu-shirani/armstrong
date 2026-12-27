#!/usr/bin/env bash
set -euo pipefail

# Project Armstrong — FlashQLA / flash-linear-attention (sm_120 Blackwell / sm_90 H100)
# and causal-conv1d setup + runtime verification script.
#
# Usage:
#   scripts/setup_flashqla_kernels.sh [--check-only] [--python /path/to/python]

PYTHON_BIN="${ARMSTRONG_PYTHON:-/home/keanu/projects/armstrong/.venv/bin/python}"
CHECK_ONLY=0

while (($# > 0)); do
  case "$1" in
    --check-only)
      CHECK_ONLY=1
      shift
      ;;
    --python)
      if (($# < 2)); then
        echo "ERROR: --python requires a path" >&2
        exit 2
      fi
      PYTHON_BIN="$2"
      shift 2
      ;;
    -h|--help)
      sed -n '3,8p' "$0"
      exit 0
      ;;
    *)
      echo "ERROR: unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

probe_json() {
  PYTHONPATH="${PWD}/src:${PYTHONPATH:-}" "$PYTHON_BIN" -c '
import json
from armstrong.cortex.checkpoint_health_audit import probe_gdn_kernel_backend
print(json.dumps(probe_gdn_kernel_backend(), indent=2))
'
}

if [[ "$CHECK_ONLY" -eq 1 ]]; then
  probe_json
  exit 0
fi

CUDA_OK="$("$PYTHON_BIN" -c 'import torch; print(1 if torch.cuda.is_available() else 0)')"
if [[ "$CUDA_OK" != "1" ]]; then
  echo "INFO: CUDA GPU not visible in ${PYTHON_BIN}; skipping binary CUDA kernel build (no-op on CPU)."
  probe_json
  exit 0
fi

UV_BIN="$(command -v uv || true)"
if [[ -n "$UV_BIN" ]]; then
  echo "[Armstrong][FlashQLA] Installing flash-linear-attention, triton, and causal-conv1d via uv..."
  "$UV_BIN" pip install --python "$PYTHON_BIN" --no-build-isolation "triton>=3.2.0" "flash-linear-attention>=0.2.0"
  "$UV_BIN" pip install --python "$PYTHON_BIN" --no-build-isolation "causal-conv1d>=1.4.0" || \
    echo "WARNING: causal-conv1d wheel/build unavailable for this CUDA/Torch combo; flash-linear-attention Triton path remains active."
else
  echo "[Armstrong][FlashQLA] Installing flash-linear-attention, triton, and causal-conv1d via pip..."
  "$PYTHON_BIN" -m pip install --no-build-isolation "triton>=3.2.0" "flash-linear-attention>=0.2.0"
  "$PYTHON_BIN" -m pip install --no-build-isolation "causal-conv1d>=1.4.0" || \
    echo "WARNING: causal-conv1d wheel/build unavailable for this CUDA/Torch combo; flash-linear-attention Triton path remains active."
fi

echo "[Armstrong][FlashQLA] Runtime verification:"
probe_json
