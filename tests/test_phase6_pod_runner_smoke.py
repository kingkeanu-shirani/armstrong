"""Local CPU random_mini smoke tests for scripts/34_run_phase6_audit_pod.py."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_34 = REPO_ROOT / "scripts/34_run_phase6_audit_pod.py"


def test_phase6_pod_runner_mini_smoke(tmp_path: Path) -> None:
    """Verify preflight, 6a_htest_ppl, and 6a_evaluate_s1_s2 execute cleanly on random_mini."""
    out_pre = tmp_path / "preflight"
    p1 = subprocess.run(
        [sys.executable, str(SCRIPT_34), "--substage", "preflight", "--output-dir", str(out_pre), "--mini-smoke"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p1.returncode == 0, p1.stderr
    rec = json.loads((out_pre / "preflight_receipt.json").read_text(encoding="utf-8"))
    assert rec["ring0_sha256_ok"] is True
    assert rec["evidence_class"] == "random_mini"

    out_h = tmp_path / "htest"
    p2 = subprocess.run(
        [sys.executable, str(SCRIPT_34), "--substage", "6a_htest_ppl", "--output-dir", str(out_h), "--mini-smoke"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p2.returncode == 0, p2.stderr
    h_sum = json.loads((out_h / "h_test_summary.json").read_text(encoding="utf-8"))
    assert "parent_35p95b" in h_sum["arms"]
    assert "clean_laminar_85_38_75_6092" in h_sum["arms"]
    # Crucial pre-topk router-masking verification: masked arms MUST produce different NLL and >0 KL vs parent
    p_nll = float(h_sum["arms"]["parent_35p95b"]["mean_nll"])
    w_nll = float(h_sum["arms"]["clean_laminar_85_38_75_6092"]["mean_nll"])
    r_nll = float(h_sum["arms"]["random_6092_s4101"]["mean_nll"])
    assert abs(w_nll - p_nll) > 1e-5, f"Winner mask had zero effect on Qwen3_5Moe NLL: {w_nll} vs {p_nll}"
    assert abs(r_nll - p_nll) > 1e-5, f"Random mask had zero effect on Qwen3_5Moe NLL: {r_nll} vs {p_nll}"
    assert abs(w_nll - r_nll) > 1e-5, f"Disjoint masks produced identical NLL: {w_nll} vs {r_nll}"
    assert float(h_sum["arms"]["clean_laminar_85_38_75_6092"]["mean_kl_vs_parent"]) > 0.0
    assert (out_h / "h_test_per_sequence_nll.jsonl").is_file()
    assert (out_h / "phase6a_cost_projection.json").is_file()

    # Also verify live_decoder_20 mini-smoke
    out_ld = tmp_path / "live_dec"
    p_ld = subprocess.run(
        [sys.executable, str(SCRIPT_34), "--substage", "6a_live_decoder_20", "--output-dir", str(out_ld), "--mini-smoke"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_ld.returncode == 0, p_ld.stderr
    ld_sum = json.loads((out_ld / "live_decoder_20_summary.json").read_text(encoding="utf-8"))
    assert ld_sum["status"] == "UNDERPOWERED"
    assert "prefill_skip_off" in ld_sum["arms"] and "prefill_skip_on" in ld_sum["arms"]

    out_det = tmp_path / "detector"
    p_det = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_34),
            "--substage",
            "6a_detector_shootout",
            "--output-dir",
            str(out_det),
            "--mini-smoke",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_det.returncode == 0, p_det.stderr
    assert (out_det / "detector_shootout_iii_winner_summary.json").is_file()

    out_sr = tmp_path / "stopping_rules"
    p3 = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_34),
            "--substage",
            "6a_evaluate_s1_s2",
            "--output-dir",
            str(out_sr),
            "--htest-jsonl",
            str(out_h / "h_test_per_sequence_nll.jsonl"),
            "--detector-summary-json",
            str(out_det / "detector_shootout_iii_winner_summary.json"),
            "--mini-smoke",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p3.returncode == 0, p3.stderr
    sr = json.loads((out_sr / "phase6a_stopping_rules.json").read_text(encoding="utf-8"))
    assert sr["S1"]["evaluated"] is True
    assert sr["S2"]["nll_random_minus_winner_ci95"]["num_bootstrap"] == 10_000
    assert sr["S2"]["vault_v2a_evaluated"] is False
    assert sr["proceed_to_phase6b"] is False
