"""Unit tests for Wave 17D (v1.3.0) live multi-turn Open-Book FastMCP loop & shootout runner."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_s37():
    spec = importlib.util.spec_from_file_location(
        "s37_wave17d_test",
        str(_REPO_ROOT / "scripts/37_run_wave17d_v130_cloud.py"),
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["s37_wave17d_test"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_wave17d_live_open_book_tool_loop_and_mute_canary() -> None:
    s37 = _load_s37()
    reg, contracts = s37.build_open_book_registry_for_eval()

    # Multi-turn: turn 0 emits <tool_call>, loop executes calc and injects <obs>796</obs>, turn 1 emits FINAL_ANSWER: 796
    calls = {"n": 0}

    def gen_fn(ctx: str, _max_tok: int, _temp: float):
        calls["n"] += 1
        if "<obs>796</obs>" in ctx:
            return "FINAL_ANSWER: 796\nFINAL_ANSWER: 796\n", [10, 11], None
        return '<tool_call>{"name": "calc", "expr": "gcd(18822, 20238) + 790"}</tool_call>\nextra noise', [1, 2], None

    out = s37.run_live_open_book_loop(
        gen_fn,
        prompt="Compute gcd(18822, 20238) + 790.",
        registry=reg,
        contracts=contracts,
        max_turns=3,
    )
    assert calls["n"] == 2
    assert out["tool_verified_ok"] is True
    assert out["observations"] == ["<obs>796</obs>"]
    assert s37.grade_frontier_item_strict({"domain": "math", "target": "796"}, out["decoded_text"]) is True

    # Mute-model canary MUST fail even when <obs> contains the exact answer
    assert s37.grade_frontier_item_strict({"domain": "math", "target": "796"}, "<obs>796</obs><think>796</think>") is False

    # Batched multi-turn Open-Book loop executes tools in batch and resolves exact answers
    def batch_gen_fn(ctxs, _max_tok, _temp):
        out_b = []
        for c in ctxs:
            if "<obs>796</obs>" in c:
                out_b.append(("FINAL_ANSWER: 796", [10, 11]))
            else:
                out_b.append(('<tool_call>{"name": "calc", "expr": "gcd(18822, 20238) + 790"}</tool_call>', [1, 2]))
        return out_b

    b_out = s37._run_batched_open_book_loops(
        batch_gen_fn,
        prompts=["p1", "p2"],
        registry=reg,
        contracts=contracts,
        max_turns=3,
        gen_batch_size=2,
    )
    assert len(b_out) == 2
    assert all(r["tool_verified_ok"] and s37.grade_frontier_item_strict({"domain": "math", "target": "796"}, r["decoded_text"]) for r in b_out)


def test_wave17d_refine_and_shootout_mini_smoke(tmp_path: Path) -> None:
    s37 = _load_s37()
    out_r = tmp_path / "refine"
    rc_r = s37.main(["--substage", "refine_v130_deltas", "--output-dir", str(out_r), "--mini-smoke"])
    assert rc_r == 0
    r_sum = json.loads((out_r / "v130_refine_summary.json").read_text(encoding="utf-8"))
    assert r_sum["obs_max_abs_grad"] == 0.0
    assert r_sum["base_shards_zero_bytes_changed"] is True
    assert r_sum["qs_rows"] == 6 and r_sum["qe_rows"] == 14

    out_s = tmp_path / "shootout"
    rc_s = s37.main([
        "--substage", "eval_frontier_shootout",
        "--output-dir", str(out_s),
        "--arms", "armstrong_v130_k1,armstrong_v130_preact_k4",
        "--mini-smoke",
    ])
    assert rc_s == 0
    s_rep = json.loads((out_s / "v130_frontier_shootout_report.json").read_text(encoding="utf-8"))
    assert s_rep["mute_model_canary_accuracy"] == 0.0
    assert s_rep["decontamination_13gram_audit"]["zero_overlap"] is True
    assert s_rep["transcripts_audit"]["count"] >= 20
    assert "armstrong_v130_k1" in s_rep["arms"] and "armstrong_v130_preact_k4" in s_rep["arms"]
