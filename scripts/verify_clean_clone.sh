#!/usr/bin/env bash
# Project Armstrong v1.1.0-audit — Clean-Clone CI & Reproducibility Gate
# Clones committed HEAD into a fresh temporary directory with ZERO untracked files
# and verifies shell syntax, Ring-0 SHA-256 integrity, Ring-1 AST firewall, secret scan,
# required tracked provenance files, and full unsharded pytest.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-${REPO_ROOT}/.venv/bin/python}"
if [[ ! -x "${PYTHON_BIN}" ]]; then
  PYTHON_BIN="$(command -v python3)"
fi

CLONE_DIR="${ARMSTRONG_CLEAN_CLONE_DIR:-/tmp/armstrong_clean_clone_test}"
cleanup() {
  rm -rf "${CLONE_DIR}"
}
trap cleanup EXIT

rm -rf "${CLONE_DIR}"
git clone --no-hardlinks --quiet "${REPO_ROOT}" "${CLONE_DIR}"

cd "${CLONE_DIR}"
echo "[clean-clone] Cloned committed HEAD ($(git rev-parse --short HEAD)) into ${CLONE_DIR}"

echo "[clean-clone] 1/5: Shell syntax check (bash -n scripts/*.sh)..."
for shf in scripts/*.sh; do
  bash -n "${shf}"
done

echo "[clean-clone] 2/5: Tracked files, Ring-0 SHA-256 & Secret Hygiene..."
PYTHONPATH="${CLONE_DIR}/src" "${PYTHON_BIN}" - <<'PY'
from pathlib import Path
from armstrong.integrity import (
    scan_anti_fabrication_ast,
    verify_required_tracked_files,
    verify_secret_hygiene,
)
from armstrong.rsi.ring0_evaluator import verify_integrity

root = Path(".")
missing = verify_required_tracked_files(root)
if missing:
    raise SystemExit(f"Missing required tracked files in clean clone: {missing}")

verify_integrity(root / "artifacts/ring0_sha256_manifest.json", repo_root=root)
print("[clean-clone] Ring-0 SHA-256 integrity: OK")

secrets = verify_secret_hygiene([root / "src", root / "scripts", root / "docs", root / "artifacts/provenance"])
if secrets:
    raise SystemExit(f"SECRET_SCAN_FAILED: {secrets[:5]}")
print("[clean-clone] SECRET_SCAN_CLEAN")

findings = scan_anti_fabrication_ast([root / "src/armstrong", root / "scripts"])
if findings:
    msg = "\n".join(f"  {f.rule_id} {f.file}:{f.line}: {f.message}" for f in findings)
    raise SystemExit(f"Ring-1 AST firewall violations ({len(findings)}):\n{msg}")
print("[clean-clone] Ring-1 AST firewall: 0 violations")
PY

echo "[clean-clone] 3/5: Default package import isolation (Feature Freeze 7.8)..."
PYTHONPATH="${CLONE_DIR}/src" "${PYTHON_BIN}" -c "
import sys
import armstrong, armstrong.cortex, armstrong.runtime, armstrong.subcortical, armstrong.rsi, armstrong.memory, armstrong.training, armstrong.cerebellum
leaked = [m for m in sys.modules if '.experimental' in m]
assert not leaked, f'Default import leaked experimental modules: {leaked}'
print('[clean-clone] Default package import isolation: OK')
"

echo "[clean-clone] 4/5: Running scripts/20 --dry-run preflight..."
PYTHONPATH="${CLONE_DIR}/src" "${PYTHON_BIN}" scripts/20_runpod_v080_edge_cloud_driver.py --dry-run >/dev/null

if [[ "${SKIP_PYTEST:-0}" != "1" ]]; then
  echo "[clean-clone] 5/5: Running full unsharded pytest -v..."
  PYTHONPATH="${CLONE_DIR}/src" "${PYTHON_BIN}" -m pytest -v
fi

echo "[clean-clone] ALL GATES PASSED"
