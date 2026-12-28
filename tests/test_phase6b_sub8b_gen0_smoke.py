"""Smoke and invariant tests for scripts/35_phase6b_sub8b_gen0.py (Phase 6B Gen-0 Sub-8B export & cold-reload)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_s35():
    spec = importlib.util.spec_from_file_location("s35_test", str(_REPO_ROOT / "scripts/35_phase6b_sub8b_gen0.py"))
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_int4_and_int8_g128_roundtrip_accuracy():
    s35 = _load_s35()
    gen = torch.Generator().manual_seed(1969)
    w = torch.randn((37, 193), generator=gen, dtype=torch.float32) * 0.5

    pk4, sc4, m4 = s35.pack_int4_g128(w, group_size=128)
    rec4 = s35.unpack_int4_g128(pk4, sc4, m4["orig_shape"], group_size=128, dtype=torch.float32)
    assert tuple(rec4.shape) == tuple(w.shape)
    assert float((w - rec4).abs().max().item()) < 0.25

    pk8, sc8, m8 = s35.pack_int8_g128(w, group_size=128)
    rec8 = s35.unpack_int8_g128(pk8, sc8, m8["orig_shape"], group_size=128, dtype=torch.float32)
    assert tuple(rec8.shape) == tuple(w.shape)
    assert float((w - rec8).abs().max().item()) < 0.02


def test_build_export_and_cold_reload_gen0_mini_smoke(tmp_path: Path):
    s35 = _load_s35()
    out_dir = tmp_path / "out"
    gen0_dir = tmp_path / "gen0"
    rc = s35.main(
        [
            "--substage",
            "build_and_verify_gen0",
            "--output-dir",
            str(out_dir),
            "--gen0-dir",
            str(gen0_dir),
            "--max-seq-len",
            "32",
            "--batch-size",
            "2",
            "--mini-smoke",
        ]
    )
    assert rc == 0
    summary = json.loads((out_dir / "gen0_build_and_verify_summary.json").read_text(encoding="utf-8"))
    assert summary["evidence_class"] == "random_mini"
    audit = summary["physical_header_audit"]
    assert audit["passed"] is True
    assert audit["deltas_separate_from_base"] is True
    assert audit["deltas_under_budget"] is True
    assert audit["non_bf16_delta_violations"] == []
    assert audit["deltas_in_base_violations"] == []
    assert (gen0_dir / "model-deltas-00001-of-00001.safetensors").is_file()
    assert (gen0_dir / "model-base-00001-of-00001.safetensors").is_file()
    assert (gen0_dir / "ghost_receptors.safetensors").is_file()
    assert set(summary["h_select_progression"].keys()) == {
        "step1_parent_35p95b",
        "step2_pruned_winner_6092",
        "step3_merged_bf16",
        "step4_packed_no_deltas",
        "step5_packed_with_bf16_deltas",
    }
    assert summary["cold_reloaded_h_test"]["perplexity"] > 0.0
    assert summary["closed_book_math_eval"]["sample_size_n"] >= 50
