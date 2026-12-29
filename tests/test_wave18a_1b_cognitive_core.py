"""Wave 18A tests: <=1.0B Cognitive Core blueprints, KV scaling, mute canary, and RHAE probe."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "36_verify_1b_cognitive_core.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("wave18a_verify", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["wave18a_verify"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_all_three_pathways_strictly_under_1b_and_no_vit():
    mod = _load_module()
    bp = mod.build_1b_pathway_blueprints()
    for key in (
        "pathway_a_upcycled_looped_gdn",
        "pathway_b_native_sub1b_distill_micro_moe",
        "pathway_c_fixed_1b_neurosymbolic_library",
    ):
        assert bp[key]["under_1b"] is True
        assert 0 < bp[key]["total_params"] <= 1_000_000_000
        assert bp[key]["headroom_to_1b"] >= 0
    assert bp["pathway_a_upcycled_looped_gdn"]["in_core_vit_params"] == 0
    assert bp["pathway_a_upcycled_looped_gdn"]["effective_layers_by_R"]["R=4"] == 28
    assert bp["pathway_a_upcycled_looped_gdn"]["effective_layers_by_R"]["R=16"] == 100
    assert bp["pathway_c_fixed_1b_neurosymbolic_library"]["neural_growth_per_new_skill_params"] == 0


def test_mini_benchmark_disjoint_melt_kv_constant_and_mute_canary_zero(tmp_path: Path):
    mod = _load_module()
    matrix = mod.run_wave18a(
        out_dir=tmp_path,
        parent_dir=tmp_path / "no_parent",
        train_steps=8,
        batch_size=8,
        n_train=32,
        n_eval=32,
    )
    assert matrix["disjointness_audit"]["zero_overlap"] is True
    assert matrix["disjointness_audit"]["overlap_count"] == 0
    mini = matrix["mini_empirical_falsification"]
    assert mini["param_diff_pct"] <= 2.0
    assert mini["tool_offload_mute_canary"]["passed"] is True
    assert mini["tool_offload_mute_canary"]["empty_score"] == 0.0
    assert mini["tool_offload_mute_canary"]["obs_spoof_score"] == 0.0
    assert mini["transcripts_audit"]["passed"] is True
    assert mini["transcripts_audit"]["count"] >= 20
    assert mini["record_validation"]["evidence_class"] == "random_mini"
    assert mini["record_validation"]["actual_param_count"] > 0

    # MELT shared KV must remain constant across R=1..8 while standard KV scales linearly with R.
    std_kv = [mini["looped_gdn_core"]["standard_kv_by_R"][f"R={r}"]["kv_cache_bytes_batch"] for r in (1, 2, 4, 8)]
    melt_kv = [mini["looped_gdn_core"]["melt_shared_kv_by_R"][f"R={r}"]["kv_cache_bytes_batch"] for r in (1, 2, 4, 8)]
    assert std_kv[0] < std_kv[1] < std_kv[2] < std_kv[3]
    assert melt_kv[0] == melt_kv[1] == melt_kv[2] == melt_kv[3]

    # RHAE probe: mute canary is 0.0 and external transition world model beats stateless random.
    rhae = matrix["instructionless_rhae_probe"]
    assert rhae["mute_model_canary"]["passed"] is True
    assert rhae["external_world_model_solve_rate"] >= rhae["stateless_random_solve_rate"]
