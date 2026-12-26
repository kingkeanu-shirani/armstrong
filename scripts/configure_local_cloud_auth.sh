#!/usr/bin/env bash
set -euo pipefail

# One-time interactive local credential helper for Project Armstrong.
# Writes ~/.config/armstrong/cloud_secrets.env (chmod 0600, strictly outside git)
# using silent tty prompts and validates runpodctl + HfApi().whoami() without
# ever echoing secret values.

SECRETS_DIR="${HOME}/.config/armstrong"
SECRETS_FILE="${SECRETS_DIR}/cloud_secrets.env"
VENV_PY="/home/keanu/projects/armstrong/.venv/bin/python"

if [[ ! -t 0 ]]; then
  echo "ERROR: scripts/configure_local_cloud_auth.sh must be run in an interactive terminal (tty)." >&2
  exit 2
fi

mkdir -p "${SECRETS_DIR}"
chmod 700 "${SECRETS_DIR}"

read -r -s -p "Enter RUNPOD_API_KEY (leave blank to keep existing ~/.runpod/config.toml): " RP_KEY
echo ""
read -r -s -p "Enter HF_TOKEN (leave blank to keep existing ~/.cache/huggingface/token): " HF_TOK
echo ""

umask 077
TMP_FILE="$(mktemp "${SECRETS_DIR}/.cloud_secrets.env.XXXXXX")"
trap 'rm -f "${TMP_FILE}"' EXIT
{
  echo "# Project Armstrong local cloud credentials (chmod 0600, never commit)"
  if [[ -n "${RP_KEY}" ]]; then
    printf 'RUNPOD_API_KEY=%q\n' "${RP_KEY}"
  fi
  if [[ -n "${HF_TOK}" ]]; then
    printf 'HF_TOKEN=%q\n' "${HF_TOK}"
  fi
} > "${TMP_FILE}"
chmod 600 "${TMP_FILE}"
mv "${TMP_FILE}" "${SECRETS_FILE}"
trap - EXIT
echo "Wrote ${SECRETS_FILE} (mode 0600)."

# Source safely and validate without printing secrets
set -a
# shellcheck disable=SC1090
source "${SECRETS_FILE}"
set +a

echo "--- Validation (zero secrets printed) ---"
if command -v runpodctl >/dev/null 2>&1; then
  if runpodctl pod list --all -o json >/dev/null 2>&1; then
    echo "runpodctl auth: OK"
  else
    echo "runpodctl auth: FAILED (check API key)" >&2
  fi
else
  echo "runpodctl binary: NOT FOUND" >&2
fi

if [[ -x "${VENV_PY}" ]]; then
  "${VENV_PY}" -c '
import os
from pathlib import Path
from huggingface_hub import HfApi
tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
if not tok and (Path.home() / ".cache/huggingface/token").is_file():
    tok = (Path.home() / ".cache/huggingface/token").read_text().strip()
try:
    info = HfApi(token=tok).whoami()
    print(f"huggingface auth: OK (user={info.get(\"name\", \"unknown\")})")
except Exception as exc:
    print(f"huggingface auth: FAILED ({type(exc).__name__})")
'
else
  echo "venv python not found: ${VENV_PY}" >&2
fi
