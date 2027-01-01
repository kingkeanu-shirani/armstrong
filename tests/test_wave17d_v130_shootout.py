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
    # All B*K = 4*4 = 16 candidates must be tensor-batched in ONE model.generate batch call!
    assert 16 in batch_sizes_seen, f"Expected single B*K tensor batch size 16, saw {batch_sizes_seen}"


def test_wave17dr_scripts20_gpu_filter_stage00_and_cap(tmp_path: Path) -> None:
    from types import SimpleNamespace
    import pytest

    s20 = _load_s20()

    # 1. Stage 00 command pins flash-linear-attention==0.6.2 + causal-conv1d WITHOUT `|| true` and runs timeout 60 verify_fla_kernels
    cmd00 = s20.build_wave17dr_stage00_cmd()
    assert "fla-core==0.6.2" in cmd00
    assert "flash-linear-attention==0.6.2" in cmd00
    assert "causal-conv1d" in cmd00
    assert "|| true" not in cmd00
    assert "timeout 60 python3 scripts/20_runpod_v080_edge_cloud_driver.py --remote-helper verify_fla_kernels" in cmd00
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
    assert [c["gpu_id"] for c in cands] == ["NVIDIA A100-SXM4-80GB", "NVIDIA H100 PCIe"]
    assert [c["preferred_dc"] for c in cands] == ["US-MD-1", "CA-MTL-1"]

    # 3. Hard <= $12.00 cap and <= $2.95/hr cap enforced by default, 4 incremental Stage 02 substages
    with pytest.raises(ValueError, match="exceeds hard cap"):
        s20.run_wave17dr_cloud_orchestrator(cost_cap_usd=16.0, output_dir=tmp_path, dry_run=True)
    with pytest.raises(ValueError, match="exceeds"):
        s20.run_wave17dr_cloud_orchestrator(max_secure_usd_hr=4.50, output_dir=tmp_path, dry_run=True)

    plan = s20.run_wave17dr_cloud_orchestrator(output_dir=tmp_path, dry_run=True)
    assert plan["hard_cap_usd"] == 12.0
    assert plan["max_secure_usd_hr"] == 2.95
    assert [s["substage"] for s in plan["stage02_substages"]] == [
        "02a_armstrong_v120b",
        "02b_armstrong_v130_k1",
        "02c_armstrong_v130_k4",
        "02d_qwen_baselines_4b_9b_35b",
    ]
    assert plan["secret_scan_clean"] is True


def test_v131_9schema_fsm_cgap_opid_st_tail_and_echo_guards() -> None:
    import torch
    from armstrong.cerebellum.mcp_hot_registry import (
        JsonSchemaPrefixAutomaton,
        PostToolCallJsonSchemaLogitsProcessor,
        build_canonical_open_book_tool_prompt,
        compile_fastmcp_contracts,
        is_tool_output_error,
        validate_and_repair_cgap_tool_call,
        verify_qwen_tokenizer_schema_subword_safety,
    )
    from armstrong.integrity.anti_regression_gates import verify_non_empty_all_split_disjointness
    from armstrong.training.tree_grpo_loss import (
        build_open_book_9schema_tool_sft_batch,
        compute_opid_hindsight_critical_state_weights,
        compute_sampled_token_topk_tail_kl_loss,
    )

    s37 = _load_s37()
    contracts = compile_fastmcp_contracts(include_open_book=True)
    assert len(contracts) == 9

    # 1. Canonical prompt aligns all 9 tools (no python_exec typo)
    prompt = build_canonical_open_book_tool_prompt(contracts)
    for tname in contracts:
        assert tname in prompt
    assert "python_exec" not in prompt

    # 2. CGAP <= 1 literal repair & error detection (fixes ENTITY_ERROR ok=True & unclosed </tool_call>)
    assert is_tool_output_error("ENTITY_ERROR: entity_not_found:alpha_0") is True
    assert is_tool_output_error("DOC_ERROR: doc_not_found:x") is True
    assert is_tool_output_error("77") is False
    rep_unclosed = validate_and_repair_cgap_tool_call(
        '<tool_call>{"name": "sympy_calc", "expression": "11*7"}',
        contracts,
    )
    assert rep_unclosed["ok"] is True and rep_unclosed["repaired"] is True and rep_unclosed["repair_count"] == 1
    rep_alias = validate_and_repair_cgap_tool_call(
        '<tool_call>{"name": "calc", "expr": "12*7"}</tool_call>',
        contracts,
    )
    assert rep_alias["ok"] is True and rep_alias["tool_name"] == "sympy_calc"
    rep_bad = validate_and_repair_cgap_tool_call(
        '<tool_call>{"name": "calc", "type": "fetch"}</tool_call>',
        contracts,
    )
    assert rep_bad["ok"] is False and rep_bad["unservable_abstain"] is True

    # 3. Post-<tool_call>-only FSM/CFG: strictly NO-OP before <tool_call>, constrains after <tool_call>
    fsm = JsonSchemaPrefixAutomaton(contracts)
    assert fsm.accepts_prefix('{"name": "sympy_') is True
    assert fsm.accepts_prefix('{"name": "bogus_tool"') is False
    assert fsm.is_complete('{"name": "browse_doc", "doc_id": "alpha_0"}</tool_call>') is True
    assert fsm.accepts_prefix('{"name": "browse_doc"}') is False  # missing required doc_id

    vocab = ["<tool_call>", "</tool_call>", '{"name": "', 'sympy_calc', '", "', 'expression', '": "', '11*7', '"}', 'FINAL_ANSWER: []', 'bogus']
    vid = {tok: i for i, tok in enumerate(vocab)}

    class _MockTok:
        def encode(self, txt: str, add_special_tokens: bool = False):
            out = []
            i = 0
            while i < len(txt):
                matched = False
                for piece in sorted(vocab, key=len, reverse=True):
                    if txt.startswith(piece, i):
                        out.append(vid[piece])
                        i += len(piece)
                        matched = True
                        break
                if not matched:
                    i += 1
            return out

        def decode(self, ids, skip_special_tokens: bool = True):
            return "".join(vocab[i] for i in ids if 0 <= i < len(vocab))

    mtok = _MockTok()
    proc = PostToolCallJsonSchemaLogitsProcessor(mtok, contracts, prompt_len=0, top_n=16)
    pre_ids = torch.tensor([[vid["FINAL_ANSWER: []"]]])
    pre_scores = torch.randn((1, len(vocab)))
    pre_out = proc(pre_ids, pre_scores)
    assert torch.equal(pre_out, pre_scores), "Must NEVER constrain tokens before <tool_call>!"
    assert proc.unconstrained_steps == 1 and proc.constrained_steps == 0

    in_ids = torch.tensor([[vid["<tool_call>"], vid['{"name": "']]])
    in_scores = torch.zeros((1, len(vocab)))
    in_out = proc(in_ids, in_scores)
    assert proc.constrained_steps == 1
    assert torch.isfinite(in_out[0, vid["sympy_calc"]])
    assert torch.isneginf(in_out[0, vid["bogus"]])

    # Real char-level tokenizer subword safety check across all 9 schemas
    class _CharTok:
        def encode(self, txt: str, add_special_tokens: bool = False):
            return [ord(c) for c in txt]

        def decode(self, ids, skip_special_tokens: bool = True):
            return "".join(chr(i) for i in ids)

    sw_chk = verify_qwen_tokenizer_schema_subword_safety(_CharTok(), contracts)
    assert sw_chk["passed"] is True and sw_chk["tools_checked"] == 9

    # 4. 9-schema calibration SFT batch + 15-20% [] abstention + 0 13-gram overlap vs eval suite
    batch = build_open_book_9schema_tool_sft_batch(num_samples=36, abstention_ratio=0.18, seed=1969)
    tools_seen = {r["tool"] for r in batch}
    assert set(contracts.keys()).issubset(tools_seen)
    abs_frac = sum(1 for r in batch if r["tool"] == "[]") / len(batch)
    assert 0.15 <= abs_frac <= 0.20
    eval_items = [{"suite": sn, **it} for sn, rows in s37.build_wave17d_suites(seed=2027).items() for it in rows]
    ov = verify_non_empty_all_split_disjointness({"cal_9schema": batch, "v130_eval": eval_items}, n_gram=13)
    assert ov["zero_overlap"] is True

    # 5. OPID weights + ST top-M+tail KL preserve exact 0.0 <obs> gradient even with NaN/inf masked logits
    s_log = torch.randn((2, 8, 32), requires_grad=True)
    with torch.no_grad():
        s_log_in = s_log.clone()
        s_log_in[0, 2, :] = float("nan")
        s_log_in[1, 3, :] = float("inf")
    s_log2 = s_log_in.clone().detach().requires_grad_(True)
    t_log = torch.randn((2, 8, 32))
    om = torch.tensor([[1, 1, 0, 1, 1, 1, 1, 1], [1, 1, 1, 0, 1, 1, 1, 1]])
    tw = compute_opid_hindsight_critical_state_weights(["a", "b"], torch.zeros((2, 8), dtype=torch.long), om, _CharTok())
    assert float(tw[om == 0].abs().max().item()) == 0.0
    loss, info = compute_sampled_token_topk_tail_kl_loss(s_log2, t_log, om, token_weights=tw, top_m=8, coef=0.25)
    assert torch.isfinite(loss) and float(loss.item()) > 0.0
    loss.backward()
    assert float(s_log2.grad[om == 0].abs().max().item()) == 0.0
    assert 0.0 < info["tail_mass_mean"] <= 1.0

    # 6. Anti-echo trimming + clean post-</obs> answer acceptance + 0.0 mute canary
    echo_out = "77\n\nRespond with your final answer after FINAL_ANSWER:\n\nRespond with your final answer after FINAL_ANSWER:"
    assert s37._trim_prompt_echo_tail(echo_out) == "77"
    assert s37.grade_frontier_item_strict({"domain": "math", "target": "77"}, "<obs>computed</obs>\n77") is True
    assert s37.grade_frontier_item_strict({"domain": "math", "target": "77"}, "<obs>77</obs><think>77</think>") is False
    assert s37.parse_args(["--substage", "eval_frontier_shootout", "--output-dir", "/tmp/x"]).max_new_tokens_per_turn == 512

    # 7. Reviewer regression proofs (BUG-1, BUG-2, BUG-4, BUG-6, BUG-8, CGAP repair cap, all 5 error prefixes)
    for err_p in (
        "ENTITY_ERROR: entity_not_found:alpha_0",
        "DOC_ERROR: doc_not_found:x",
        "GRAPH_ERROR: entity_not_found:g",
        "Z3_ERROR: empty",
        "SANDBOX_ERROR: fail",
    ):
        assert is_tool_output_error(err_p) is True

    # Strict <=1 repair cap: unclosed tag + alias name MUST fail at max_repairs=1!
    over_rep = validate_and_repair_cgap_tool_call('<tool_call>{"name": "calc", "expr": "11*7"}', contracts, max_repairs=1)
    assert over_rep["ok"] is False and over_rep["reason"] == "repair_budget_exceeded"
    # Missing/unclosed tag at max_repairs=0 sets unservable_abstain=True
    unclosed_0 = validate_and_repair_cgap_tool_call('<tool_call>{"name": "sympy_calc", "expression": "1+1"}', contracts, max_repairs=0)
    assert unclosed_0["ok"] is False and unclosed_0["unservable_abstain"] is True

    # decide_stage01_promotion MUST fail closed on NaN/inf
    for kw in (
        {"obs_max_abs_grad": float("nan"), "approx_kl": 0.01, "h_select_ppl_before": 26.0, "h_select_ppl_after": 25.0},
        {"obs_max_abs_grad": 0.0, "approx_kl": float("nan"), "h_select_ppl_before": 26.0, "h_select_ppl_after": 25.0},
        {"obs_max_abs_grad": 0.0, "approx_kl": 0.01, "h_select_ppl_before": 26.0, "h_select_ppl_after": float("nan")},
    ):
        ok_nan, r_nan = s37.decide_stage01_promotion(**kw)
        assert ok_nan is False and r_nan is not None and "non_finite_metric" in r_nan

    # BUG-2: OPSDM separate encoding guarantees exact suffix match even with huge prefix
    s_ids, t_ids, p_len = s37.build_opsdm_teacher_student_ids("short FINAL_ANSWER: 42", "prefix " * 500, _CharTok(), max_student_tokens=64, max_prefix_tokens=32)
    assert p_len == 32 and torch.equal(t_ids[:, -s_ids.shape[1] :], s_ids)

    # BUG-4: greedy_row_mask tracks slot 0 safely after compaction
    proc_g = PostToolCallJsonSchemaLogitsProcessor(mtok, contracts, prompt_len=0, top_n=16, greedy_row_mask=[False, True])
    g_ids = torch.tensor([[vid["FINAL_ANSWER: []"]], [vid["FINAL_ANSWER: []"]]])
    g_scores = torch.tensor([[0.1] * len(vocab), [float(i) for i in range(len(vocab))]])
    g_out = proc_g(g_ids, g_scores)
    assert torch.isfinite(g_out[0]).all()  # row 0 NOT greedy!
    assert torch.isfinite(g_out[1, -1]) and torch.isneginf(g_out[1, 0])  # row 1 IS greedy!

    # BUG-1: run_refine_v130_deltas MUST use extract_shlora_delta_state_dict + configure_qwen35_moe_checkpointing + use_cache=False
    import inspect
    r_src = inspect.getsource(s37.run_refine_v130_deltas)
    assert "extract_shlora_delta_state_dict" in r_src
    assert "configure_qwen35_moe_checkpointing" in r_src
    assert "use_cache=False" in r_src
    assert "build_opsdm_teacher_student_ids" in r_src

