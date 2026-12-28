#!/usr/bin/env bash
# Project Armstrong v1.1.1 — Clean-Clone CI & Reproducibility Gate
# Clones committed HEAD into a unique temporary directory with ZERO untracked files
# and verifies shell syntax, Ring-0 SHA-256 integrity, Ring-1 AST firewall, secret scan,
# real runtime entry-point import isolation, and full unsharded pytest.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-${REPO_ROOT}/.venv/bin/python}"
if [[ ! -x "${PYTHON_BIN}" ]]; then
  PYTHON_BIN="$(command -v python3)"
fi

CLONE_DIR="${ARMSTRONG_CLEAN_CLONE_DIR:-$(mktemp -d /tmp/armstrong_clean_clone_XXXXXX)}"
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
    run_behavioral_anti_regression_checks,
    verify_required_tracked_files,
    verify_secret_hygiene,
)
from armstrong.rsi.ring0_evaluator import grade_vault_item, verify_integrity

root = Path(".")
missing = verify_required_tracked_files(root)
if missing:
    raise SystemExit(f"Missing required tracked files in clean clone: {missing}")

verify_integrity(root / "artifacts/ring0_sha256_manifest.json", repo_root=root)
assert grade_vault_item({"domain": "math", "target": "42"}, "<obs>42</obs><think>42</think>")["correct"] is False
assert grade_vault_item({"domain": "fact", "target": "Paris"}, "<obs>Paris</obs>")["correct"] is False
print("[clean-clone] Ring-0 SHA-256 integrity & behavioral <obs>-exclusion: OK")

secrets = verify_secret_hygiene([root / "src", root / "scripts", root / "docs", root / "artifacts/provenance"])
if secrets:
    raise SystemExit(f"SECRET_SCAN_FAILED: {secrets[:5]}")
print("[clean-clone] SECRET_SCAN_CLEAN")

findings = run_behavioral_anti_regression_checks([root / "src/armstrong", root / "scripts"])
if findings:
    msg = "\n".join(f"  {f.rule_id} {f.file}:{f.line}: {f.message}" for f in findings)
    raise SystemExit(f"Behavioral anti-regression check violations ({len(findings)}):\n{msg}")
print("[clean-clone] Behavioral anti-regression checks: 0 violations")
PY

echo "[clean-clone] 3/5: Real entry-point import isolation (Feature Freeze 7.8)..."
PYTHONPATH="${CLONE_DIR}/src" "${PYTHON_BIN}" -c "
import pathlib, sys
import armstrong.runtime.live_decoder as live_decoder
import armstrong.runtime.orchestrator as orchestrator
import armstrong.cli as cli
from armstrong.config import ArmstrongConfig

cfg = ArmstrongConfig()
assert cfg.subcortical.acc_ghost_enabled is False
assert cfg.subcortical.enable_late_layer_prefill_skip is False
assert cfg.brain4.enable_brain_layout_4 is False
assert cfg.chap.use_contrastive_chap is False

leaked = [m for m in sys.modules if m.startswith('armstrong.') and ('.experimental' in m or m.endswith('.experimental'))]
assert not leaked, f'Real entry-point import leaked experimental modules: {leaked}'
assert not pathlib.Path('src/armstrong/experimental').exists(), 'src/armstrong/experimental must not exist'
assert not pathlib.Path('src/armstrong/rsi/experimental').exists(), 'src/armstrong/rsi/experimental must not exist'
print('[clean-clone] Real entry-point import isolation: OK')
"

echo "[clean-clone] 4/5: Running scripts/20 --dry-run preflight..."
PYTHONPATH="${CLONE_DIR}/src" "${PYTHON_BIN}" scripts/20_runpod_v080_edge_cloud_driver.py --dry-run >/dev/null

if [[ "${SKIP_PYTEST:-0}" != "1" ]]; then
  echo "[clean-clone] 5/5: Running full unsharded pytest -v..."
  PYTHONPATH="${CLONE_DIR}/src" "${PYTHON_BIN}" -m pytest -v
fi

echo "[clean-clone] ALL GATES PASSED"
