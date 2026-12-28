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
    assert ld_sum["arms"]["prefill_skip_on"]["patched_layers_count"] >= 1
    assert ld_sum["arms"]["prefill_skip_off"]["patched_layers_count"] == 0
    assert float(ld_sum["arms"]["prefill_skip_on"]["max_prefill_logit_abs_diff"]) > 0.0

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


def test_phase6_runner_text_device_and_vault_kwarg_contract(tmp_path: Path) -> None:
    """Regression test for reviewer findings: _get_text_device ignores model.visual on CPU, and VAULT_V2 uses kwargs."""
    import importlib.util
    import torch
    from armstrong.rsi.ring0_evaluator import Ring0Evaluator

    spec = importlib.util.spec_from_file_location("s34_contract", str(SCRIPT_34))
    assert spec and spec.loader
    s34 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s34)

    class _FakeCondGen(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = torch.nn.Module()
            self.model.visual = torch.nn.Linear(4, 4)  # stays on CPU (first param!)
            self.model.language_model = torch.nn.Module()
            self.model.language_model.embed = torch.nn.Linear(4, 4, device="meta")
            self.model.language_model.layers = torch.nn.ModuleList([torch.nn.Linear(4, 4, device="meta")])

    fake = _FakeCondGen()
    assert next(fake.parameters()).device.type == "cpu"
    assert s34._get_text_device(fake).type == "meta"

    # Verify Ring0Evaluator.evaluate_sealed_vault_v2_once keyword-only signature matches scripts/34
    r0 = Ring0Evaluator(repo_root=REPO_ROOT)
    dry = r0.evaluate_sealed_vault_v2_once(
        solver=lambda item: {"decoded_text": "", "generated_ids": [], "truncated": False},
        partition="A",
        checkpoint_dir=tmp_path,
        vault_dir=tmp_path / "absent_vault",
        key_file=tmp_path / "absent_key",
        allow_offline_fallback=False,
        dry_run_if_vault_absent=True,
    )
    assert dry["status"] == "DRY_RUN_VAULT_ABSENT"
    src_34 = SCRIPT_34.read_text(encoding="utf-8")
    assert "next(model.parameters()).device" not in src_34
    assert "evaluate_sealed_vault_v2_once(\n            _solver," not in src_34
    assert "evaluate_sealed_vault_v2_once(\n        _solver," not in src_34
    assert "_get_lm_head_weight(model).float()" not in src_34

    # Verify load_kept_map_from_mask_json parses ALL 6 real provenance mask JSON files cleanly
    expected_masks = {
        "artifacts/provenance/clean_laminar_85_38_75_6092_mask.json": 6092,
        "artifacts/provenance/random_6092_seed4101_mask.json": 6092,
        "artifacts/provenance/random_6092_seed4102_mask.json": 6092,
        "artifacts/provenance/random_6092_seed4103_mask.json": 6092,
        "artifacts/provenance/legacy_brodmann_mask.json": 6092,
        "artifacts/provenance/legacy_uniform128_mask.json": 5120,
    }
    for rel_path, expected_total in expected_masks.items():
        km = s34.load_kept_map_from_mask_json(REPO_ROOT / rel_path)
        assert len(km) == 40, f"{rel_path}: expected 40 layers, got {len(km)}"
        got_total = sum(len(v) for v in km.values())
        assert got_total == expected_total, f"{rel_path}: expected {expected_total} kept experts, got {got_total}"
        assert all(len(v) > 0 for v in km.values())


def test_ring0_vault_v2_solve_batch_parity_and_sanitization(tmp_path: Path) -> None:
    """Verify Ring0Evaluator.evaluate_sealed_vault_v2_once solve_batch matches BS=1 bit-for-bit with zero leakage."""
    import os
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from armstrong.rsi.ring0_evaluator import Ring0Evaluator

    key = os.urandom(32)
    key_file = tmp_path / ".key"
    key_file.write_text(key.hex(), encoding="utf-8")
    items = [
        {"item_id": "m1", "domain": "math", "prompt": "Short?", "target": "7"},
        {"item_id": "m2", "domain": "math", "prompt": "A much longer math question here?", "target": "12"},
        {"item_id": "f1", "domain": "fact", "prompt": "Capital of France?", "target": "Paris", "aliases": ["Paris"]},
        {"item_id": "m3", "domain": "math", "prompt": "Medium prompt?", "target": "99"},
    ]
    pt = ("\n".join(json.dumps(x) for x in items) + "\n").encode("utf-8")
    nonce = os.urandom(12)
    ct = AESGCM(key).encrypt(nonce, pt, b"VAULT_V2-A")

    answers = {"m1": "FINAL_ANSWER: 7", "m2": "FINAL_ANSWER: 13", "f1": "FINAL_ANSWER: Paris", "m3": "FINAL_ANSWER: 99"}
    seen_batch_keys = []

    class _BatchSolver:
        batch_size = 2

        def solve_batch(self, batch):
            for it in batch:
                seen_batch_keys.append(set(it.keys()))
                assert "target" not in it and "aliases" not in it and "test_code" not in it
            return [{"decoded_text": answers[it["item_id"]], "generated_ids": [1, 2], "truncated": False} for it in batch]

    v1 = tmp_path / "v1"
    v2 = tmp_path / "v2"
    v1.mkdir()
    v2.mkdir()
    (v1 / "vault_v2_a.enc").write_bytes(nonce + ct)
    (v2 / "vault_v2_a.enc").write_bytes(nonce + ct)

    r0 = Ring0Evaluator(repo_root=REPO_ROOT)
    ckpt_s = tmp_path / "ckpt_single"
    ckpt_b = tmp_path / "ckpt_batch"
    ckpt_s.mkdir()
    ckpt_b.mkdir()
    (ckpt_s / "model.safetensors").write_bytes(b"single")
    (ckpt_b / "model.safetensors").write_bytes(b"batch")
    r_single = r0.evaluate_sealed_vault_v2_once(
        solver=lambda it: {"decoded_text": answers[it["item_id"]], "generated_ids": [1, 2], "truncated": False},
        partition="A",
        checkpoint_dir=ckpt_s,
        vault_dir=v1,
        key_file=key_file,
        allow_offline_fallback=False,
    )
    r_batch = r0.evaluate_sealed_vault_v2_once(
        solver=_BatchSolver(),
        partition="A",
        checkpoint_dir=ckpt_b,
        vault_dir=v2,
        key_file=key_file,
        allow_offline_fallback=False,
    )
    assert len(seen_batch_keys) == 4
    assert r_batch["evaluated_count"] == r_single["evaluated_count"] == 4
    assert r_batch["accuracy"] == r_single["accuracy"] == 0.75
    assert r_batch["abstention_rate"] == r_single["abstention_rate"] == 0.0
    assert r_batch["truncation_rate"] == r_single["truncation_rate"] == 0.0
