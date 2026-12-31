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


def _load_s20():
    spec = importlib.util.spec_from_file_location(
        "s20_wave17dr_test",
        str(_REPO_ROOT / "scripts/20_runpod_v080_edge_cloud_driver.py"),
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["s20_wave17dr_test"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_wave17dr_stage01_mask_fit_strict_promotion_and_no_htest() -> None:
    import inspect
    import pytest

    s37 = _load_s37()

    # 1. Strict h_select_ppl_after <= h_select_ppl_before gate
    ok_bad, reason_bad = s37.decide_stage01_promotion(
        obs_max_abs_grad=0.0,
        approx_kl=0.022686,
        h_select_ppl_before=26.08662,
        h_select_ppl_after=26.200535,
    )
    assert ok_bad is False and reason_bad is not None and "h_select_ppl_degraded" in reason_bad

    ok_eq, reason_eq = s37.decide_stage01_promotion(
        obs_max_abs_grad=0.0,
        approx_kl=0.01,
        h_select_ppl_before=26.08662,
        h_select_ppl_after=26.08662,
    )
    assert ok_eq is True and reason_eq is None

    # 2. fit_qs_qe_text_to_max_seq_len preserves </obs> and FINAL_ANSWER inside tight max_seq_len
    class _WhitespaceTok:
        def encode(self, text: str, add_special_tokens: bool = False):
            return text.split()

    long_qe = "<obs>" + ("distractor word " * 300) + "RECORD[K-1969-001] = 42424. " + ("more noise " * 300) + "</obs>\nQuestion: Retrieve K-1969-001.\nFINAL_ANSWER: 42424"
    fitted = s37.fit_qs_qe_text_to_max_seq_len(long_qe, _WhitespaceTok(), max_seq_len=128)
    assert "</obs>" in fitted
    assert "RECORD[K-1969-001] = 42424." in fitted
    assert "FINAL_ANSWER: 42424" in fitted
    assert len(_WhitespaceTok().encode(fitted)) <= 128

    # 3. Stage 01 source must NEVER read h_test.jsonl and MUST use verify_exported_checkpoint_physical_budget
    src = inspect.getsource(s37.run_refine_v130_deltas)
    assert "h_test.jsonl" not in src
    assert "verify_exported_checkpoint_physical_budget" in src


def test_wave17dr_tensor_batched_preact_k4() -> None:
    s37 = _load_s37()
    reg, contracts = s37.build_open_book_registry_for_eval()
    eval_items = [
        {"item_id": f"m_{i}", "suite": "aime_math", "domain": "math", "prompt": f"Compute 11*7 ({i})", "target": "77"}
        for i in range(4)
    ]
    batch_sizes_seen: list[int] = []

    def batch_gen(ctxs: list[str], _max_tok: int, _temp: float):
        batch_sizes_seen.append(len(ctxs))
        out = []
        for c in ctxs:
            if "<obs>" in c:
                out.append(("FINAL_ANSWER: 77", [1, 2]))
            else:
                out.append(('<tool_call>{"name": "calc", "expr": "11*7"}</tool_call>', [3, 4]))
        return out

    res = s37.evaluate_arm_on_frontier_suites(
        "armstrong_v130_preact_k4",
        lambda c, m, t: ("", [], None),
        flat_eval=eval_items,
        registry=reg,
        contracts=contracts,
        best_of_k=4,
        max_turns=2,
        batch_generate_fn=batch_gen,
        gen_batch_size=4,
    )
    assert res["correct"] == 4
    # k=1..3 (3 candidates x 4 items = 12) must be tensor-batched in one batch of 12!
    assert 12 in batch_sizes_seen, f"Expected expanded tensor batch size 12, saw {batch_sizes_seen}"


def test_wave17dr_scripts20_gpu_filter_stage00_and_cap(tmp_path: Path) -> None:
    from types import SimpleNamespace
    import pytest

    s20 = _load_s20()

    # 1. Stage 00 command installs flash-linear-attention + causal-conv1d WITHOUT `|| true` and runs verify_fla_kernels
    cmd00 = s20.build_wave17dr_stage00_cmd()
    assert "flash-linear-attention>=0.5.2" in cmd00
    assert "causal-conv1d" in cmd00
    assert "|| true" not in cmd00
    assert "--remote-helper verify_fla_kernels" in cmd00
    assert cmd00.index("verify_fla_kernels") < cmd00.index("hf download")

    # 2. GPU SKU selector restricts to US/CA High/Medium <= $2.95/hr sorted lowest $/hr first
    fake_catalog = [
        {"gpuId": "NVIDIA H200", "available": True, "secureCloud": True, "stockStatus": "High", "securePricePerHr": 5.29, "dataCenterAvailability": [{"dataCenterId": "US-GA-2", "stockStatus": "High"}]},
        {"gpuId": "NVIDIA H100 80GB HBM3", "available": True, "secureCloud": True, "stockStatus": "High", "securePricePerHr": 4.39, "dataCenterAvailability": [{"dataCenterId": "US-MD-1", "stockStatus": "High"}]},
        {"gpuId": "NVIDIA H100 PCIe", "available": True, "secureCloud": True, "stockStatus": "High", "securePricePerHr": 2.89, "dataCenterAvailability": [{"dataCenterId": "CA-MTL-1", "stockStatus": "High"}]},
        {"gpuId": "NVIDIA A100-SXM4-80GB", "available": True, "secureCloud": True, "stockStatus": "Medium", "securePricePerHr": 2.19, "dataCenterAvailability": [{"dataCenterId": "US-MD-1", "stockStatus": "Medium"}]},
        {"gpuId": "NVIDIA A100 80GB PCIe", "available": True, "secureCloud": True, "stockStatus": "High", "securePricePerHr": 2.09, "dataCenterAvailability": [{"dataCenterId": "EU-RO-1", "stockStatus": "High"}, {"dataCenterId": "US-KS-2", "stockStatus": "Low"}]},
    ]
    cands = s20.select_gpu_cascade_candidates(
        lambda argv, env=None: SimpleNamespace(returncode=0, stdout=json.dumps(fake_catalog), stderr=""),
        {},
        gpu_cascade=(
            ("NVIDIA H200", 5.29),
            ("NVIDIA H100 80GB HBM3", 4.39),
            ("NVIDIA H100 PCIe", 2.89),
            ("NVIDIA A100-SXM4-80GB", 2.19),
            ("NVIDIA A100 80GB PCIe", 2.09),
        ),
        cost_cap_usd=12.0,
        remaining_cost_cap_usd=11.0,
        max_secure_usd_hr=2.95,
        allowed_dc_prefixes=("US-", "CA-"),
        min_stock_rank=2,
        sort_by_lowest_price=True,
    )
    # H200 ($5.29) and H100 HBM3 ($4.39) blocked by <=2.95; A100 PCIe blocked (EU-RO-1 not US/CA, US-KS-2 Low);
    # remaining sorted lowest $/hr first: A100-SXM4 ($2.19 US-MD-1) before H100 PCIe ($2.89 CA-MTL-1)
    assert [c["gpu_id"] for c in cands] == ["NVIDIA A100-SXM4-80GB", "NVIDIA H100 PCIe"]
    assert [c["preferred_dc"] for c in cands] == ["US-MD-1", "CA-MTL-1"]

    # 3. Hard <= $12.00 cap enforced and 4 incremental Stage 02 substages configured in dry-run
    with pytest.raises(ValueError, match="exceeds hard cap"):
        s20.run_wave17dr_cloud_orchestrator(cost_cap_usd=16.0, output_dir=tmp_path, dry_run=True)

    plan = s20.run_wave17dr_cloud_orchestrator(output_dir=tmp_path, dry_run=True)
    assert plan["hard_cap_usd"] == 12.0
    assert plan["max_secure_usd_hr"] == 2.95
    assert [s["substage"] for s in plan["stage02_substages"]] == [
        "02a_v130_k1_k4",
        "02b_v120b",
        "02c_qwen35_4b_9b",
        "02d_qwen36_35b",
    ]
    assert plan["secret_scan_clean"] is True

