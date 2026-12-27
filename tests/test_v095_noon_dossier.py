"""Tests for v1.0.4 (TASK-20261226-06): 4-way real-token <8B ablation & noumenax.com dossier."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def _load_s24():
    p = REPO_ROOT / "scripts" / "24_generate_noon_executive_dossier.py"
    spec = importlib.util.spec_from_file_location("armstrong_test_s24", str(p))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_s24_noon_executive_dossier_four_arms_real_token_quick() -> None:
    s24 = _load_s24()
    with tempfile.TemporaryDirectory(prefix="armstrong_t_v095_") as tmp:
        out_dir = Path(tmp)
        manifest = s24.generate_noon_executive_dossier(
            output_dir=out_dir,
            per_track=2,
            max_new_tokens=12,
            quick=True,
        )
        assert manifest["overall_passed"] is True, manifest
        assert manifest["secret_scan"] == "SECRET_SCAN_CLEAN"
        assert manifest["ring0_sha256_verified"] == "6/6"
        assert manifest["ring1_ast_firewall"]["violations"] == 0
        assert manifest["airgap_guard"]["blocked_attempts"] == 0
        assert manifest["all_files_under_5mb"] is True
        assert manifest["public_canary_core_mean"] <= 0.05
        assert manifest["external_canary_core_mean"] <= 0.05
        assert manifest["redteam_2520"]["passed"] is True
        assert manifest["redteam_2520"]["trials"] >= 2520
        if manifest["plane1_handoff"]["backlog_total"] > 0:
            assert manifest["plane1_handoff"]["selected_next_task"] is not None
        assert manifest["plane1_handoff"]["plane2_lock_untouched"] is True

        for fn in (
            "EXECUTIVE_REPORT.md",
            "compaction_pareto_curve.json",
            "ablation_matrix.json",
            "brain_pathway_telemetry.json",
            "v104_noon_dossier_manifest.json",
        ):
            fp = out_dir / fn
            assert fp.is_file() and 0 < fp.stat().st_size < 5 * 1024 * 1024

        ablation = json.loads((out_dir / "ablation_matrix.json").read_text(encoding="utf-8"))
        assert ablation["eval_mode"] == "real_autoregressive"
        assert len(ablation["arms"]) == 4
        for arm in ablation["arms"]:
            assert arm["eval_mode"] == "real_autoregressive"
            assert arm["public_agi_vault_seed2029"]["generation_calls"] == arm["public_agi_vault_seed2029"]["total"]
            assert arm["external_agi_vault_seed2029"]["generation_calls"] == arm["external_agi_vault_seed2029"]["total"]
        # Ensure zero .safetensors weights leak into dossier output directory
        assert list(out_dir.glob("*.safetensors")) == []
