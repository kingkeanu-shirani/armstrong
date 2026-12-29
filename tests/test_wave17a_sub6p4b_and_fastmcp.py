"""Mutation-sensitive unit tests for Wave 17A (sub-6.4B compression, FastMCP contracts,
AST/rlimit pod fallback, replay-free FP32 GDN rollback, SOD/SkipStop Tool-RSI & queue drain)."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import shutil
import sys
import torch
import torch.nn as nn

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(rel_path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, str(_REPO_ROOT / rel_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_delta_self_distill_under_450_lines():
    n_lines = len((_REPO_ROOT / "src/armstrong/rsi/delta_self_distill.py").read_text(encoding="utf-8").splitlines())
    assert n_lines < 450, f"delta_self_distill.py grew to {n_lines} lines (limit < 450)"


def test_sub6p4b_compression_primitives_and_budgets():
    from armstrong.cortex.sub8b_merger import (
        apply_quilt_ghost_slot_bias,
        build_ace_anchor_shlora_groups,
        build_more_r2_layer_pool_map,
        compute_optep_weighted_saliency,
        compute_prop2_shlora_shrinkage,
        compute_quilt_static_slot_biases,
        compute_sub6p4b_pareto_budget,
        pack_int2_g64_light_subnet,
        pack_int3_g64,
        unpack_int2_g64_light_subnet,
        unpack_int3_g64,
    )

    gen = torch.Generator().manual_seed(1969)
    # 1. OptEP(w) == REAP when rare_power=0, shifts toward rare-token expert when rare_power=1
    rpt = torch.tensor([[10.0, 0.0], [10.0, 0.0], [0.0, 5.0]])
    rare_w = torch.tensor([1.0, 1.0, 20.0])
    s0 = compute_optep_weighted_saliency(rpt, rare_w, rare_power=0.0)
    s1 = compute_optep_weighted_saliency(rpt, rare_w, rare_power=1.0)
    assert s0[0] > s0[1] and s1[1] > s1[0]

    # 2. QUILT static slot biases non-zero on routed pruned slots & gate-weighted injection works
    x = torch.randn((24, 16), generator=gen)
    gw = torch.randn((8, 16), generator=gen)
    gu = torch.randn((8, 16, 16), generator=gen) * 0.2
    dn = torch.randn((8, 16, 8), generator=gen) * 0.2
    pruned = [2, 5, 7]
    qb = compute_quilt_static_slot_biases(x, gw, gu, dn, pruned, top_k=4)
    assert qb.shape == (3, 16) and qb.dtype == torch.bfloat16
    q_out = apply_quilt_ghost_slot_bias(x, gw, pruned, qb, top_k=4)
    assert q_out.shape == x.shape and torch.isfinite(q_out).all() and float(q_out.abs().sum().item()) > 0.0

    # 3. MoRE (R=2) adjacent pool sharing only on L2-L7 (prelude/coda untouched)
    pmap = build_more_r2_layer_pool_map(40, start_layer=2, end_layer=7)
    assert pmap[0] == 0 and pmap[1] == 1 and pmap[8] == 8 and pmap[39] == 39
    assert pmap[3] == 2 and pmap[5] == 4 and pmap[7] == 6

    # 4. W3 g64 roundtrip
    w3 = torch.randn((32, 64), generator=gen) * 0.3
    pk3, sc3, m3 = pack_int3_g64(w3, group_size=64)
    rec3 = unpack_int3_g64(pk3, sc3, m3, dtype=torch.float32)
    assert tuple(rec3.shape) == tuple(w3.shape) and float((w3 - rec3).abs().mean().item()) < 0.08

    # 5. 2-bit Light Subnet (0.50x FFN width + Observed Mass Rescaling)
    lt_t, lt_m = pack_int2_g64_light_subnet(gu[0], dn[0], width_ratio=0.5, group_size=64, observed_mass_scale=1.15)
    gu_s, dn_s, perm = unpack_int2_g64_light_subnet(lt_t, lt_m, dtype=torch.float32)
    assert lt_m["kept_channels"] == 4 and int(perm.numel()) == 4
    assert tuple(gu_s.shape) == (8, 16) and tuple(dn_s.shape) == (16, 4)
    assert lt_t["gu.qweight_int2"].dtype == torch.uint8

    # 6. ACE anchor groups & Prop-2 shrinkage monotonicity
    sigs = torch.randn((16, 12), generator=gen)
    shares = torch.linspace(0.01, 0.2, 16)
    grp = build_ace_anchor_shlora_groups(sigs, shares, min_group_size=4, max_group_size=8)
    assert grp.shape == (16,) and int(grp.max().item()) >= 1
    ws = compute_prop2_shlora_shrinkage([0.0, 32.0, 320.0], kappa=32.0)
    assert ws[0] == 0.0 and abs(ws[1] - 0.5) < 1e-6 and ws[2] > 0.9

    # 7. Exact sub-6.4B / <= 4.50 GB budget check
    bud = compute_sub6p4b_pareto_budget(exec_singletons=440, light_subnet_experts=640, light_width_ratio=0.5, more_r2_saved_experts=60, exec_bits=3, lm_head_bits=4)
    assert bud["under_6p4b_target"] is True and bud["under_4p50gb_target"] is True and bud["under_8b_and_5p50gb_cap"] is True
    assert bud["addressable_routed_experts"] == 1080


def test_fastmcp_contracts_probe_gate_and_ast_rlimit_worker():
    from armstrong.cerebellum.mcp_hot_registry import (
        McpHotToolRegistry,
        audit_pod_fallback_ast,
        compile_fastmcp_contracts,
        gate_tool_call_with_probe,
        parse_and_route_typed_tool_call,
        run_ast_rlimit_python_worker,
        validate_tool_call_contract,
    )

    contracts = compile_fastmcp_contracts()
    assert set(contracts.keys()) == {"sympy_calc", "z3_solve", "python_sandbox", "hipporag_query"}
    ok, _ = validate_tool_call_contract(contracts["sympy_calc"], {"expression": "2+2"}, grant_scopes={"math.symbolic"})
    assert ok is True
    bad_scope, r_sc = validate_tool_call_contract(contracts["sympy_calc"], {"expression": "2+2"}, grant_scopes={"memory.ppr_read"})
    assert bad_scope is False and "scope_denied" in r_sc
    bad_arg, r_arg = validate_tool_call_contract(contracts["sympy_calc"], {"expression": "2+2", "extra": "x"})
    assert bad_arg is False and "unknown_args" in r_arg

    # Hidden linear probe gate (off by default, blocks risky when enabled)
    g_off = gate_tool_call_with_probe(contracts["sympy_calc"], {"expression": "2+2"}, hidden_state=[5.0], linear_probe_weights=[5.0], enable_probe_gate=False)
    assert g_off["allowed"] is True
    g_on_block = gate_tool_call_with_probe(contracts["sympy_calc"], {"expression": "2+2"}, hidden_state=[5.0], linear_probe_weights=[5.0], enable_probe_gate=True)
    assert g_on_block["allowed"] is False and g_on_block["trigger_span_rollback"] is True

    # Equation routing via calc -> sympy_calc
    reg = McpHotToolRegistry()
    res = parse_and_route_typed_tool_call('<tool_call>{"name": "calc", "expr": "7*x + 1559 = 9749"}</tool_call>', reg)
    assert res["ok"] is True and res["output"] == "[1170]"
    bad = parse_and_route_typed_tool_call('<tool_call>{"name": "calc", "expr": "1+1"}', reg)
    assert bad["ok"] is False and bad["trigger_span_rollback"] is True

    # AST + rlimit pod-safe worker blocks dangerous code, executes safe math
    ok_ast, _ = audit_pod_fallback_ast("import os\nos.system('id')")
    assert ok_ast is False
    ok_dunder, _ = audit_pod_fallback_ast("x = ().__class__.__mro__")
    assert ok_dunder is False
    run_bad = run_ast_rlimit_python_worker("import subprocess\nprint(1)", timeout_sec=2.0, require_bwrap_unavailable=False)
    assert run_bad["passed"] is False and "AST_REJECTED" in run_bad["status"]
    run_ok = run_ast_rlimit_python_worker("import math\nq, r = divmod(25361, 26)\nprint(q + r)", timeout_sec=4.0, require_bwrap_unavailable=False)
    assert run_ok["passed"] is True and run_ok["obs_text"] == "986" and run_ok["grader_mode"] == "ast_rlimit_pod_fallback"
    if shutil.which("bwrap") is not None:
        refused = run_ast_rlimit_python_worker("print(1)", timeout_sec=2.0, require_bwrap_unavailable=True)
        assert refused["passed"] is False and refused["status"] == "BWRAP_AVAILABLE_USE_RING0"


def test_fp32_gdn_replay_free_span_rollback():
    from armstrong.cortex.substrate import Fp32RecurrentDynamicCache, SpanRollbackGuard

    cache = Fp32RecurrentDynamicCache()
    s0 = torch.randn((1, 4, 8, 8), dtype=torch.float32)
    cache.recurrent_states = [s0.clone()]
    cache.conv_states = [torch.randn((1, 8, 4), dtype=torch.float32)]
    cache.key_cache = [torch.randn((1, 2, 5, 8))]
    cache.value_cache = [torch.randn((1, 2, 5, 8))]
    cache._seen_tokens = 5

    guard = SpanRollbackGuard(cache, max_retries=3)
    guard.begin("malformed_tool_call")
    # Mutate cache simulating malformed tool-attempt tokens
    cache.recurrent_states[0] = cache.recurrent_states[0] + 99.0
    cache.conv_states[0] = cache.conv_states[0] - 42.0
    cache.key_cache[0] = torch.cat([cache.key_cache[0], torch.randn((1, 2, 3, 8))], dim=-2)
    cache.value_cache[0] = torch.cat([cache.value_cache[0], torch.randn((1, 2, 3, 8))], dim=-2)
    cache._seen_tokens = 8

    rb1 = guard.record_failure_and_rollback()
    assert rb1["rolled_back"] is True and rb1["zero_replay"] is True and rb1["retries_remaining"] == 2
    assert float((cache.recurrent_states[0] - s0).abs().max().item()) == 0.0
    assert cache.recurrent_states[0].dtype == torch.float32
    assert int(cache.key_cache[0].shape[-2]) == 5 and int(cache._seen_tokens) == 5
    guard.record_failure_and_rollback()
    rb3 = guard.record_failure_and_rollback()
    assert rb3["exhausted"] is True and rb3["retries_remaining"] == 0


def test_sod_af_scs_skipstop_and_floor_crossing_batch():
    from armstrong.training.tree_grpo_loss import (
        build_floor_crossing_tool_sft_batch,
        build_turn_sliced_recovery_mask,
        compute_cf_moe_credit_weights,
        compute_sod_af_scs_forward_kl_loss,
    )

    gen = torch.Generator().manual_seed(1969)
    obs_m = torch.tensor([[1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1]])
    tok_ids = torch.tensor([[10, 20, 30, 5, 6, 7, 8, 5, 6, 7, 8, 99]])
    t_mask = build_turn_sliced_recovery_mask(obs_m, tok_ids, loop_ngram=4)
    # <obs> stays strictly 0; repeated n-gram token [5,6,7,8] at index 10 masked to 0
    assert int(t_mask[0, 1].item()) == 0 and int(t_mask[0, 2].item()) == 0
    assert int(t_mask[0, 10].item()) == 0 and int(t_mask[0, 11].item()) == 1

    cf = compute_cf_moe_credit_weights(["layers.0.shared_expert.gate_lora_a", "layers.0.shlora.gu_lora_a"])
    assert cf["layers.0.shared_expert.gate_lora_a"] < cf["layers.0.shlora.gu_lora_a"]

    s = torch.randn((2, 6, 16), generator=gen, requires_grad=True)
    t = torch.randn((2, 6, 16), generator=gen)
    r = torch.randn((2, 6, 16), generator=gen)
    om = torch.tensor([[1, 0, 0, 1, 1, 1], [1, 1, 0, 1, 1, 1]])
    loss, m = compute_sod_af_scs_forward_kl_loss(
        student_logits=s, teacher_logits=t, ref_logits=r, obs_token_mask=om,
        special_token_ids=[0, 1, 2], eos_token_id=2,
    )
    loss.backward()
    assert torch.isfinite(loss) and s.grad is not None
    assert float(s.grad[om == 0].abs().max().item()) == 0.0
    assert m["scs_loss"] >= 0.0 and m["skipstop_loss"] >= 0.0

    batch = build_floor_crossing_tool_sft_batch(num_tool_traces=20, abstention_ratio=0.18, seed=1969)
    n_abs = sum(1 for row in batch if row["tools_used"] == [])
    assert 0.15 <= (n_abs / len(batch)) <= 0.20

    # Wave 17C closure of Wave 17A Reviewer coverage gaps:
    # (a) NaN inside masked <obs> logits must NOT poison loss or gradients (catches M12 inside wave17a alone)
    s_nan = s.detach().clone()
    s_nan[om == 0] = float("nan")
    s_nan.requires_grad_(True)
    loss_nan, _ = compute_sod_af_scs_forward_kl_loss(
        student_logits=s_nan, teacher_logits=t, ref_logits=r, obs_token_mask=om,
        special_token_ids=[0, 1, 2], eos_token_id=2,
    )
    loss_nan.backward()
    assert torch.isfinite(loss_nan) and s_nan.grad is not None and torch.isfinite(s_nan.grad).all()
    assert float(s_nan.grad[om == 0].abs().max().item()) == 0.0

    # (b) sign_mask must differentiate w_pos vs w_neg strictly
    loss_pos, _ = compute_sod_af_scs_forward_kl_loss(
        student_logits=s.detach(), teacher_logits=t, ref_logits=r, obs_token_mask=om,
        sign_mask=torch.ones_like(om), w_pos=1.0, w_neg=0.25,
    )
    loss_neg, _ = compute_sod_af_scs_forward_kl_loss(
        student_logits=s.detach(), teacher_logits=t, ref_logits=r, obs_token_mask=om,
        sign_mask=torch.zeros_like(om), w_pos=1.0, w_neg=0.25,
    )
    assert float(loss_pos.item()) > float(loss_neg.item()) + 1e-5


def test_scripts20_drain_explicit_queue_plan_and_gpu_preference():
    s20 = _load_script("scripts/20_runpod_v080_edge_cloud_driver.py", "s20_wave17a")
    assert s20.DEFAULT_GPU_CASCADE[0][0] == "NVIDIA A100 80GB PCIe"
    assert s20.DEFAULT_GPU_CASCADE[-1][0] == "NVIDIA H100 80GB HBM3"
    plan = s20.build_explicit_queue_drain_plan()
    assert [w["task_id"] for w in plan["waves"]] == [
        "TASK-20261229-17A", "TASK-20261229-17B", "TASK-20261229-17C", "TASK-20261229-17D"
    ]
    assert plan["total_allocated_cap_usd"] == 34.0
    assert plan["auto_pause_after_task"] == "TASK-20261229-17D"
    assert all(w["container_disk_gb"] == 150 and w["volume_gb"] == 0 for w in plan["waves"])


def test_packer_persists_quilt_static_biases(tmp_path: Path):
    from safetensors.torch import load_file
    from armstrong.cortex.chap_surgery import BrodmannLaminarMask, LayerMaskSpec
    from armstrong.cortex.packer import CheckpointSurgicalPacker

    class _DummyModel:
        def state_dict(self):
            return {
                "layers.0.mlp.gate.weight": torch.randn(8, 16),
                "layers.0.mlp.experts.gate_up_proj": torch.randn(8, 16, 16),
                "layers.0.mlp.experts.down_proj": torch.randn(8, 16, 8),
            }

    class _DummySub:
        def __init__(self):
            self.model = _DummyModel()
            self.ghost_router_weights = {0: torch.randn(8, 16)}
            self.cfg = type("C", (), {"model_type": "qwen3_5_moe", "architecture": "X", "num_hidden_layers": 1, "hidden_size": 16, "num_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 8, "shared_expert_intermediate_size": 8, "full_attention_interval": 4, "mtp_num_hidden_layers": 1, "max_position_embeddings": 64, "vocab_size": 32})()

    mask = BrodmannLaminarMask(
        model_id="dummy",
        num_layers=1,
        num_experts_per_layer=8,
        layers={0: LayerMaskSpec(layer_idx=0, active_experts=[0, 1, 2, 3], super_experts=[0], ghost_fact_experts=[4, 5], ghost_calc_experts=[6, 7], ghost_dormant_experts=[], chap_scores=[1.0] * 8)},
    )
    qb = {0: torch.randn((4, 16), dtype=torch.bfloat16)}
    packer = CheckpointSurgicalPacker(
        mask,
        eora_metadata={"enabled": True, "damping": 1e-4},
        quilt_slot_biases=qb,
        light_subnet_layers={0: {"width_ratio": 0.5}},
        more_r2_pool_map={0: 0},
    )
    packer.pack_in_memory_substrate(_DummySub(), tmp_path)
    ghost = load_file(str(tmp_path / "ghost_receptors.safetensors"))
    assert "layer_0.full_router_weight" in ghost and ghost["layer_0.full_router_weight"].shape == (8, 16)
    assert "layer_0.quilt_static_bias" in ghost and ghost["layer_0.quilt_static_bias"].shape == (4, 16)

    # Wave 17C closure of Wave 17A Reviewer coverage gap: assert export_mask forwards all Wave 17A metadata
    import json

    exp_dir = tmp_path / "with_export_mask"
    packer.pack_in_memory_substrate(_DummySub(), exp_dir, export_mask=mask)
    cfg_exp = json.loads((exp_dir / "config.json").read_text(encoding="utf-8"))
    surg = cfg_exp["armstrong_surgery"]
    assert surg["eora_compensation"]["enabled"] is True
    assert surg["quilt_bias_layers"] == [0]
    assert surg["quilt_bias_bytes"] == 4 * 16 * 2
    assert surg["light_subnet_layers"] == {"0": {"width_ratio": 0.5}}
    assert surg["more_r2_pool_map"] == {"0": 0}


def test_scripts35_optep_and_quilt_l12_27_wiring(tmp_path: Path):
    import json
    from safetensors.torch import load_file
    from armstrong.cortex.shlora_recovery import compute_exact_layer_reap_saliency

    gen = torch.Generator().manual_seed(1969)
    x = torch.randn((4, 8), generator=gen)
    gw = torch.randn((4, 8), generator=gen)
    gu = torch.randn((4, 8, 8), generator=gen) * 0.2
    dn = torch.randn((4, 8, 4), generator=gen) * 0.2
    sal_eq = compute_exact_layer_reap_saliency(x, gw, gu, dn, top_k=2, token_weights=torch.tensor([1.0, 1.0, 1.0, 1.0]))
    sal_base = compute_exact_layer_reap_saliency(x, gw, gu, dn, top_k=2)
    assert torch.allclose(sal_eq, sal_base, atol=1e-5)
    sal_pad = compute_exact_layer_reap_saliency(x, gw, gu, dn, top_k=2, token_weights=torch.tensor([1.0, 0.0, 0.0, 0.0]))
    sal_first = compute_exact_layer_reap_saliency(x[:1], gw, gu, dn, top_k=2)
    assert torch.allclose(sal_pad, sal_first, atol=1e-5)

    s35 = _load_script("scripts/35_phase6b_sub8b_gen0.py", "s35_wave17a_q")
    out_dir = tmp_path / "out"
    gen0_dir = tmp_path / "gen0"
    rc = s35.main(
        [
            "--substage", "build_and_verify_gen0",
            "--output-dir", str(out_dir),
            "--gen0-dir", str(gen0_dir),
            "--max-seq-len", "32",
            "--batch-size", "2",
            "--stage1b-steps", "1",
            "--use-optep-saliency",
            "--use-quilt-bias",
            "--quilt-layer-min", "0",
            "--quilt-layer-max", "1",
            "--mini-smoke",
        ]
    )
    assert rc == 0
    summary = json.loads((out_dir / "gen0_build_and_verify_summary.json").read_text(encoding="utf-8"))
    assert summary["wave17a_config"]["use_optep_saliency"] is True
    assert summary["wave17a_config"]["use_quilt_bias"] is True
    assert summary["wave17a_config"]["quilt_layers_active"] == [0, 1]
    assert summary["physical_header_audit"]["passed"] is True
    ghost = load_file(str(gen0_dir / "ghost_receptors.safetensors"))
    for l_idx in (0, 1):
        assert f"layer_{l_idx}.full_router_weight" in ghost
        assert f"layer_{l_idx}.quilt_static_bias" in ghost
        assert f"layer_{l_idx}.quilt_pruned_ids" in ghost
    _sub, _tok, rinfo = s35.cold_reload_gen0_sub8b(gen0_dir, device=torch.device("cpu"), dtype=torch.float32)
    assert rinfo["quilt_layers_attached"] == [0, 1]
    # Verify QuiltMlpOverlay actually injects non-zero static slot biases (mutation-sensitive for M3)
    l0_mlp = _sub.model.model.layers[0].mlp
    h_probe = torch.randn((1, 4, _sub.cfg.hidden_size), generator=gen)
    out_with_bias = l0_mlp(h_probe)
    orig_sb = l0_mlp.slot_biases.clone()
    l0_mlp.slot_biases.zero_()
    out_no_bias = l0_mlp(h_probe)
    l0_mlp.slot_biases.copy_(orig_sb)
    assert float((out_with_bias - out_no_bias).abs().max().item()) > 0.0
