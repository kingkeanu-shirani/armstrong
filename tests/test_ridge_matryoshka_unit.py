from __future__ import annotations

import ast
import copy
import json
from pathlib import Path
import time
import unittest
from typing import Dict, List, Tuple

import torch
from transformers.models.qwen3_5_moe import Qwen3_5MoeForCausalLM, Qwen3_5MoeTextConfig

from armstrong.config import SubstrateConfig
from armstrong.cortex.chap_surgery import BrodmannLaminarMask, LayerMaskSpec
from armstrong.cortex.matryoshka_slicing import (
    MatryoshkaSliceRuntime,
    MatryoshkaSliceTier,
    build_nested_order,
)
from armstrong.cortex.ridge_compensation import (
    ClosedFormRidgeCompensator,
    RidgeCompensationConfig,
    _resolve_3d_down_proj_tensor,
    solve_ridge_delta_down_proj,
    validate_calibration_seed,
)
from armstrong.cortex.substrate import CorticalSubstrate, SyntheticQwen36MoE
from armstrong.rsi.ring0_evaluator import audit_ring1_tree
from armstrong.subcortical.acc_ghost_monitor import AccGhostMonitor, AlarmKind

torch.set_num_threads(10)

WORKTREE_ROOT = Path(__file__).resolve().parents[1]


def _make_synthetic_substrate(
    num_layers: int = 4,
    num_experts: int = 16,
    hidden_size: int = 32,
    moe_inter: int = 16,
    shared_inter: int = 32,
    top_k: int = 4,
    seed: int = 1969,
) -> CorticalSubstrate:
    cfg = SubstrateConfig(
        hf_repo_id="synthetic/qwen36-ridge-test",
        architecture="SyntheticQwen36MoE",
        model_type="synthetic_qwen36_moe",
        num_hidden_layers=num_layers,
        hidden_size=hidden_size,
        num_experts=num_experts,
        num_experts_per_tok=top_k,
        moe_intermediate_size=moe_inter,
        shared_expert_intermediate_size=shared_inter,
        full_attention_interval=4,
        mtp_num_hidden_layers=1,
        vocab_size=64,
    )
    model = SyntheticQwen36MoE(cfg)
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            if p.is_floating_point():
                p.copy_(torch.randn(p.shape, generator=gen, dtype=p.dtype) * 0.08)
    model.eval()
    return CorticalSubstrate(model=model, cfg=cfg)


def _make_hf_qwen35_substrate(
    num_layers: int = 2,
    num_experts: int = 16,
    hidden_size: int = 48,
    moe_inter: int = 24,
    shared_inter: int = 48,
    top_k: int = 4,
    seed: int = 1969,
) -> CorticalSubstrate:
    hf_cfg = Qwen3_5MoeTextConfig(
        vocab_size=64,
        hidden_size=hidden_size,
        moe_intermediate_size=moe_inter,
        shared_expert_intermediate_size=shared_inter,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=num_experts,
        num_experts_per_tok=top_k,
        full_attention_interval=2,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=12,
        linear_value_head_dim=12,
        linear_conv_kernel_dim=4,
        tie_word_embeddings=False,
    )
    model = Qwen3_5MoeForCausalLM(hf_cfg)
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            if p.is_floating_point():
                p.copy_(torch.randn(p.shape, generator=gen, dtype=p.dtype) * 0.06)
    model.eval()
    sub_cfg = SubstrateConfig(
        hf_repo_id="hf/mini-qwen3_5-moe-ridge",
        architecture="Qwen3_5MoeForCausalLM",
        model_type="qwen3_5_moe_text",
        num_hidden_layers=num_layers,
        hidden_size=hidden_size,
        num_experts=num_experts,
        num_experts_per_tok=top_k,
        moe_intermediate_size=moe_inter,
        shared_expert_intermediate_size=shared_inter,
        full_attention_interval=2,
        mtp_num_hidden_layers=1,
        vocab_size=64,
    )
    return CorticalSubstrate(model=model, cfg=sub_cfg)


def _make_laminar_mask(
    num_layers: int = 4,
    num_experts: int = 16,
    active_count: int = 12,
) -> Tuple[BrodmannLaminarMask, Dict[int, Dict[str, List[int]]]]:
    layers: Dict[int, LayerMaskSpec] = {}
    lobe_map: Dict[int, Dict[str, List[int]]] = {}
    for l_idx in range(num_layers):
        active = list(range(active_count))
        super_ids = [0]
        outlier_ids = [1]
        ghost_fact = [active_count, active_count + 1] if active_count + 1 < num_experts else []
        ghost_calc = [active_count + 2] if active_count + 2 < num_experts else []
        used = set(active) | set(ghost_fact) | set(ghost_calc)
        ghost_idle = [e for e in range(num_experts) if e not in used]
        chap_scores = [float(num_experts - e) + 0.01 * l_idx for e in range(num_experts)]
        layers[l_idx] = LayerMaskSpec(
            layer_idx=l_idx,
            active_experts=active,
            super_experts=super_ids,
            outlier_experts=outlier_ids,
            ghost_fact_experts=ghost_fact,
            ghost_calc_experts=ghost_calc,
            ghost_dormant_experts=ghost_idle,
            chap_scores=chap_scores,
        )
        rem = [e for e in active if e not in (0, 1)]
        lobe_map[l_idx] = {
            "logic": rem[0::3],
            "code": rem[1::3],
            "math": rem[2::3],
        }
    mask = BrodmannLaminarMask(
        model_id="test/qwen36",
        num_layers=num_layers,
        num_experts_per_layer=num_experts,
        layers=layers,
    )
    return mask, lobe_map


def _make_batches(vocab_size: int = 64, num_batches: int = 4, seq_len: int = 16, seed: int = 1969) -> List[torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    return [torch.randint(0, vocab_size, (1, seq_len), generator=gen) for _ in range(num_batches)]


class TestRidgeCompensation(unittest.TestCase):
    def test_seed_hygiene_rejects_eval_seeds(self) -> None:
        self.assertEqual(validate_calibration_seed(1969), 1969)
        self.assertEqual(validate_calibration_seed(0), 0)
        for bad_seed in (2027, 2028, 2030, 2031, -1):
            with self.assertRaises(ValueError):
                validate_calibration_seed(bad_seed)
            with self.assertRaises(ValueError):
                RidgeCompensationConfig(calibration_seed=bad_seed)
        with self.assertRaises(ValueError):
            validate_calibration_seed(True)  # type: ignore[arg-type]

    def test_fp64_solver_exact_and_degenerate_inputs(self) -> None:
        gen = torch.Generator().manual_seed(1969)
        Z = torch.randn((128, 16), generator=gen, dtype=torch.float32)
        W_true = torch.randn((24, 16), generator=gen, dtype=torch.float32) * 0.2
        dY = Z @ W_true.T

        dw, stats = solve_ridge_delta_down_proj(
            Z,
            dY,
            ridge_lambda=1e-6,
            trust_region_ratio=5.0,
            base_weight_norm=float(W_true.norm().item()),
            return_stats=True,
        )
        self.assertEqual(tuple(dw.shape), (24, 16))
        self.assertTrue(torch.isfinite(dw).all())
        self.assertEqual(stats["solver_used"], "cholesky_fp64")
        rel_err = float((dw - W_true).norm().item() / W_true.norm().item())
        self.assertLess(rel_err, 1e-3)

        # DualGPM anchor basis projection
        U_raw = torch.randn((16, 4), generator=gen, dtype=torch.float32)
        U_orth, _ = torch.linalg.qr(U_raw, mode="reduced")
        dw_proj, stats_p = solve_ridge_delta_down_proj(
            Z, dY, ridge_lambda=1e-4, trust_region_ratio=5.0, base_weight_norm=10.0, U_anchor=U_orth, return_stats=True
        )
        self.assertTrue(stats_p["nullspace_projected"])
        ortho_res = float((dw_proj.double() @ U_orth.double()).norm().item())
        self.assertLess(ortho_res, 1e-6)

        # Trust-region Frobenius clamp
        dw_clamped, stats_c = solve_ridge_delta_down_proj(
            Z, dY, ridge_lambda=1e-4, trust_region_ratio=0.1, base_weight_norm=1.0, return_stats=True
        )
        self.assertTrue(stats_c["trust_region_clamped"])
        self.assertLessEqual(float(dw_clamped.norm().item()), 0.1 + 1e-5)

        # Zero / rank-0 matrix -> zero NaN/Inf and exact zero output
        z_zero = torch.zeros((32, 12), dtype=torch.float32)
        dy_rand = torch.randn((32, 16), generator=gen, dtype=torch.float32)
        dw_zero, stats_z = solve_ridge_delta_down_proj(z_zero, dy_rand, ridge_lambda=1e-2, return_stats=True)
        self.assertTrue(torch.isfinite(dw_zero).all())
        self.assertEqual(stats_z["dead_channels_clamped"], 12)
        self.assertEqual(float(dw_zero.abs().max().item()), 0.0)

        # Collinear rank-1 matrix with ridge_lambda=0.0 -> graceful fallback, zero NaN/Inf
        v = torch.randn((64, 1), generator=gen, dtype=torch.float32)
        z_col = v.repeat(1, 10)
        z_col[:, -2:] = 0.0  # mix dead channels + collinear channels
        dy_col = torch.randn((64, 12), generator=gen, dtype=torch.float32)
        dw_col = solve_ridge_delta_down_proj(z_col, dy_col, ridge_lambda=0.0, trust_region_ratio=0.5, base_weight_norm=2.0)
        self.assertTrue(torch.isfinite(dw_col).all())
        self.assertEqual(float(dw_col[:, -2:].abs().max().item()), 0.0)

    def test_synthetic_shared_expert_and_mtp_alignment(self) -> None:
        sub = _make_synthetic_substrate(num_layers=4, num_experts=16, hidden_size=32, moe_inter=16, shared_inter=32, top_k=4)
        mask, _ = _make_laminar_mask(num_layers=4, num_experts=16, active_count=8)
        batches = _make_batches(vocab_size=64, num_batches=6, seq_len=16, seed=1969)

        # Snapshot routed experts & MTP head to confirm untouched in shared_expert mode
        routed_before = {
            (l_idx, e_idx): mlp.experts[e_idx].down_proj.weight.detach().clone()
            for l_idx, mlp, _ in sub.discover_moe_blocks()
            for e_idx in range(len(mlp.experts))
        }
        mtp_before = sub.model.mtp_head.weight.detach().clone()

        comp = ClosedFormRidgeCompensator(
            RidgeCompensationConfig(
                target_mode="shared_expert",
                ridge_lambda=1e-2,
                trust_region_ratio=1.0,
                calibration_seed=1969,
                sequential_layerwise=True,
            )
        )
        report = comp.heal_model(sub, reference_mask_or_fn=None, target_mask_or_fn=mask, calibration_input_ids=batches)

        self.assertGreater(report.chosen_step_size, 0.0)
        self.assertLess(report.mean_residual_mse_after, report.mean_residual_mse_before)
        self.assertGreater(report.residual_mse_reduction_pct, 25.0)
        self.assertLess(report.logit_kl_after, report.logit_kl_before)
        self.assertGreater(report.logit_kl_reduction_pct, 10.0)
        self.assertIsNotNone(report.mtp_kl_before)
        self.assertIsNotNone(report.mtp_kl_after)
        self.assertTrue(report.mtp_kl_preserved)
        self.assertLessEqual(report.mtp_kl_after, report.mtp_kl_before + 1e-3)

        # Routed experts and MTP head must be bit-identical
        for l_idx, mlp, _ in sub.discover_moe_blocks():
            for e_idx in range(len(mlp.experts)):
                self.assertTrue(torch.equal(mlp.experts[e_idx].down_proj.weight, routed_before[(l_idx, e_idx)]))
        self.assertTrue(torch.equal(sub.model.mtp_head.weight, mtp_before))

    def test_nextn_mtp_alignment_improvement_and_line_check_stepdown(self) -> None:
        sub = _make_synthetic_substrate(num_layers=3, num_experts=16, hidden_size=32, moe_inter=16, shared_inter=32, top_k=4)
        with torch.no_grad():
            sub.model.mtp_proj.weight.mul_(20.0)
            sub.model.mtp_head.weight.mul_(20.0)
        mask, _ = _make_laminar_mask(num_layers=3, num_experts=16, active_count=8)
        batches = _make_batches(vocab_size=64, num_batches=5, seq_len=16, seed=1969)

        comp = ClosedFormRidgeCompensator(
            RidgeCompensationConfig(
                target_mode="shared_expert",
                ridge_lambda=1e-2,
                trust_region_ratio=1.0,
                calibration_seed=1969,
            )
        )
        rep = comp.heal_model(sub, None, mask, batches)
        self.assertIsNotNone(rep.mtp_kl_before)
        self.assertIsNotNone(rep.mtp_kl_after)
        self.assertGreater(rep.mtp_kl_before, 1e-5)
        self.assertLess(rep.mtp_kl_after, rep.mtp_kl_before)
        self.assertTrue(rep.mtp_kl_preserved)

        # Force strict negative tolerance so line-check steps down to eta=0.0 (exact no-regression safeguard)
        sub_strict = _make_synthetic_substrate(num_layers=2, num_experts=16, hidden_size=32, moe_inter=16, shared_inter=32, top_k=4)
        before_s = {l: m.shared_expert.down_proj.weight.detach().clone() for l, m, _ in sub_strict.discover_moe_blocks()}
        comp_strict = ClosedFormRidgeCompensator(
            RidgeCompensationConfig(
                target_mode="shared_expert",
                ridge_lambda=1e-2,
                logit_kl_tolerance=-1e9,
                mtp_kl_tolerance=-1e9,
                step_sizes=(1.0, 0.5, 0.25, 0.0),
            )
        )
        rep_strict = comp_strict.heal_model(sub_strict, None, _make_laminar_mask(2, 16, 8)[0], batches)
        self.assertEqual(rep_strict.chosen_step_size, 0.0)
        for l, m, _ in sub_strict.discover_moe_blocks():
            self.assertTrue(torch.equal(m.shared_expert.down_proj.weight, before_s[l]))

    def test_synthetic_same_lobe_experts_zero_off_lobe_mutation(self) -> None:
        sub = _make_synthetic_substrate(num_layers=3, num_experts=16, hidden_size=32, moe_inter=16, shared_inter=24, top_k=4)
        mask, lobe_map = _make_laminar_mask(num_layers=3, num_experts=16, active_count=10)
        batches = _make_batches(vocab_size=64, num_batches=6, seq_len=16, seed=1969)

        target_lobe = "logic"
        heal_ids_map = {l_idx: list(lobe_map[l_idx][target_lobe]) for l_idx in range(3)}
        before_all = {
            (l_idx, e_idx): mlp.experts[e_idx].down_proj.weight.detach().clone()
            for l_idx, mlp, _ in sub.discover_moe_blocks()
            for e_idx in range(len(mlp.experts))
        }
        shared_before = {
            l_idx: mlp.shared_expert.down_proj.weight.detach().clone()
            for l_idx, mlp, _ in sub.discover_moe_blocks()
        }

        comp = ClosedFormRidgeCompensator(
            RidgeCompensationConfig(
                target_mode="same_lobe_experts",
                ridge_lambda=1e-2,
                trust_region_ratio=1.0,
                calibration_seed=1969,
            )
        )
        report = comp.heal_model(
            sub,
            reference_mask_or_fn=None,
            target_mask_or_fn=mask,
            calibration_input_ids=batches,
            lobe_map=lobe_map,
            target_lobe=target_lobe,
        )
        self.assertGreater(report.chosen_step_size, 0.0)
        self.assertLess(report.mean_residual_mse_after, report.mean_residual_mse_before)
        self.assertLess(report.logit_kl_after, report.logit_kl_before)

        for l_idx, mlp, _ in sub.discover_moe_blocks():
            allowed = set(heal_ids_map[l_idx])
            self.assertTrue(torch.equal(mlp.shared_expert.down_proj.weight, shared_before[l_idx]))
            mutated_on_lobe = 0
            for e_idx in range(len(mlp.experts)):
                cur = mlp.experts[e_idx].down_proj.weight
                if e_idx not in allowed:
                    self.assertTrue(torch.equal(cur, before_all[(l_idx, e_idx)]), f"Off-lobe expert {e_idx} mutated!")
                elif not torch.equal(cur, before_all[(l_idx, e_idx)]):
                    mutated_on_lobe += 1
            self.assertGreater(mutated_on_lobe, 0)

    def test_hf_qwen35_3d_fused_shared_and_same_lobe_healing(self) -> None:
        base_sub = _make_hf_qwen35_substrate(num_layers=2, num_experts=16, hidden_size=48, moe_inter=24, shared_inter=48, top_k=4)
        mask, lobe_map = _make_laminar_mask(num_layers=2, num_experts=16, active_count=8)
        batches = _make_batches(vocab_size=64, num_batches=6, seq_len=16, seed=1969)

        # 1. Shared-expert healing on HF 3D fused model
        sub_shared = copy.deepcopy(base_sub)
        comp_s = ClosedFormRidgeCompensator(
            RidgeCompensationConfig(target_mode="shared_expert", ridge_lambda=1e-2, trust_region_ratio=1.0)
        )
        rep_s = comp_s.heal_model(sub_shared, None, mask, batches)
        self.assertGreater(rep_s.chosen_step_size, 0.0)
        self.assertLess(rep_s.mean_residual_mse_after, rep_s.mean_residual_mse_before)
        self.assertLess(rep_s.logit_kl_after, rep_s.logit_kl_before)

        # 2. Same-lobe routed expert healing on HF 3D fused `experts.down_proj` [E, H, I]
        sub_lobe = copy.deepcopy(base_sub)
        heal_ids = {0: [2, 5], 1: [3, 6]}
        before_3d = {
            l_idx: mlp.experts.down_proj.detach().clone() for l_idx, mlp, _ in sub_lobe.discover_moe_blocks()
        }
        comp_l = ClosedFormRidgeCompensator(
            RidgeCompensationConfig(target_mode="same_lobe_experts", ridge_lambda=1e-2, trust_region_ratio=1.0)
        )
        rep_l = comp_l.heal_model(sub_lobe, None, mask, batches, heal_expert_ids=heal_ids)
        self.assertGreater(rep_l.chosen_step_size, 0.0)
        self.assertLess(rep_l.mean_residual_mse_after, rep_l.mean_residual_mse_before)
        self.assertLess(rep_l.logit_kl_after, rep_l.logit_kl_before)

        for l_idx, mlp, _ in sub_lobe.discover_moe_blocks():
            allowed = set(heal_ids[l_idx])
            cur_3d = mlp.experts.down_proj
            for e_idx in range(cur_3d.shape[0]):
                if e_idx not in allowed:
                    self.assertTrue(torch.equal(cur_3d[e_idx], before_3d[l_idx][e_idx]))

        # 3. Verify transposed 3D layout [E, I, H] detection
        class _TransposedExperts(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.hidden_dim = 48
                self.intermediate_dim = 24
                self.down_proj = torch.nn.Parameter(torch.zeros(8, 24, 48))

        t_tensor, is_t = _resolve_3d_down_proj_tensor(_TransposedExperts())
        self.assertTrue(is_t)
        self.assertEqual(tuple(t_tensor.shape), (8, 24, 48))


class TestMatryoshkaSlicing(unittest.TestCase):
    def test_nested_containment_locked_experts_and_lobe_balance(self) -> None:
        mask, lobe_map = _make_laminar_mask(num_layers=4, num_experts=32, active_count=26)
        rt = MatryoshkaSliceRuntime(
            mask,
            lobe_map=lobe_map,
            top_k=4,
            min_experts_per_layer=4,
        )

        spec_fast = rt.get_slice_spec(MatryoshkaSliceTier.SLICE_FAST_9P5B)
        spec_mid = rt.get_slice_spec(MatryoshkaSliceTier.SLICE_MID_12B)
        spec_full = rt.get_slice_spec(MatryoshkaSliceTier.SLICE_FULL_22P9B)

        for l_idx in range(4):
            s_fast = set(spec_fast.layer_active_experts[l_idx])
            s_mid = set(spec_mid.layer_active_experts[l_idx])
            s_full = set(spec_full.layer_active_experts[l_idx])

            # Strict nested containment: S_9.5B ⊂ S_12B ⊂ S_22.89B
            self.assertTrue(s_fast < s_mid < s_full)

            # SUPER (0) and outlier (1) NEVER sliced out even on custom tiny fraction
            self.assertIn(0, s_fast)
            self.assertIn(1, s_fast)

            # Balanced lobe coverage across logic/code/math in S_9.5B
            counts = [len(s_fast.intersection(lobe_map[l_idx][b])) for b in ("logic", "code", "math")]
            self.assertLessEqual(max(counts) - min(counts), 1)

        # Tiny custom fraction still respects top_k / min_experts_per_layer floor & locked experts
        spec_tiny = rt.set_slice(0.10)
        for l_idx in range(4):
            s_tiny = set(spec_tiny.layer_active_experts[l_idx])
            self.assertGreaterEqual(len(s_tiny), 4)
            self.assertIn(0, s_tiny)
            self.assertIn(1, s_tiny)

    def test_sub_millisecond_tier_switching_latency(self) -> None:
        mask, lobe_map = _make_laminar_mask(num_layers=40, num_experts=256, active_count=160)
        rt = MatryoshkaSliceRuntime(mask, lobe_map=lobe_map, top_k=8, min_experts_per_layer=8)

        tiers = [
            MatryoshkaSliceTier.SLICE_FAST_9P5B,
            MatryoshkaSliceTier.SLICE_MID_12B,
            MatryoshkaSliceTier.SLICE_FULL_22P9B,
        ]
        # Warm-up
        for t in tiers:
            rt.set_slice(t)

        t0 = time.perf_counter()
        n_switches = 300
        for i in range(n_switches):
            rt.set_slice(tiers[i % 3])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        avg_ms = elapsed_ms / n_switches
        self.assertLess(avg_ms, 1.0, f"Average tier switch {avg_ms:.4f} ms exceeded 1.0 ms")

    def test_zero_gemm_sentinel_and_acc_pre_mask_synthetic_and_hf(self) -> None:
        # 1. SyntheticQwen36MoE: verify zero deactivated expert calls + sentinel dispatch + ACC pre-mask invariant
        syn_sub = _make_synthetic_substrate(num_layers=3, num_experts=16, hidden_size=32, moe_inter=16, top_k=4)
        mask, lobe_map = _make_laminar_mask(num_layers=3, num_experts=16, active_count=12)

        x = _make_batches(vocab_size=64, num_batches=1, seq_len=16, seed=1969)[0]

        # Capture layer 0 input direction for last token and align ghost_fact router vectors (12, 13)
        # so raw pre-mask logits strongly activate GHOST_FACT even when masked out by SLICE_FAST_9P5B!
        captured_h0: List[torch.Tensor] = []
        mlp0 = syn_sub.discover_moe_blocks()[0][1]
        h0_handle = mlp0.register_forward_pre_hook(lambda _m, inp: captured_h0.append(inp[0].detach()))
        with torch.no_grad():
            syn_sub.model(x)
        h0_handle.remove()
        last_dir = captured_h0[0].reshape(-1, 32)[-1]
        last_dir = last_dir / last_dir.norm().clamp_min(1e-6)
        with torch.no_grad():
            gate0 = syn_sub.discover_moe_blocks()[0][2]
            gate0.weight.zero_()
            gate0.weight[12].copy_(last_dir * 4.0)
            gate0.weight[13].copy_(last_dir * 4.0)

        acc = AccGhostMonitor(mask, tau_fact=0.20, tau_calc=0.18)
        rt_syn = MatryoshkaSliceRuntime(mask, lobe_map=lobe_map, top_k=4, min_experts_per_layer=4)
        rt_syn.set_slice(MatryoshkaSliceTier.SLICE_FAST_9P5B)
        rt_syn.attach(syn_sub, acc_monitor=acc)

        # Instrument deactivated experts on layer 1 to prove ZERO GEMM evaluations
        deact_l1 = set(rt_syn.active_spec.layer_deactivated_experts[1])
        mlp1 = syn_sub.discover_moe_blocks()[1][1]
        called_experts: List[int] = []
        spy_handles = []
        for e_id in range(len(mlp1.experts)):
            def _make_spy(eid: int):
                def _spy(_m, _in, _out):
                    called_experts.append(eid)
                return _spy
            spy_handles.append(mlp1.experts[e_id].register_forward_hook(_make_spy(e_id)))

        acc.reset_step()
        with torch.no_grad():
            out = syn_sub.model(x)
        for h in spy_handles:
            h.remove()

        self.assertTrue(torch.isfinite(out["logits"]).all())
        self.assertEqual(len(deact_l1.intersection(called_experts)), 0)
        self.assertGreater(rt_syn.telemetry.skipped_expert_evals, 0)
        self.assertGreater(rt_syn.telemetry.compute_savings_ratio, 0.0)

        # Pre-mask invariant: ACC observed raw unmasked logits and fired RETRIEVE_FACT!
        alarm = acc.evaluate_alarm()
        self.assertIn(alarm.kind, (AlarmKind.RETRIEVE_FACT, AlarmKind.DUAL_GROUNDING))
        self.assertIn(0, alarm.trigger_layers)
        self.assertGreater(alarm.peak_fact_mass, 0.20)
        rt_syn.detach()

        # 2. Miniature HF Qwen3_5MoeForCausalLM: Zero-GEMM sentinel + _is_expert_parallel clean restore
        hf_sub = _make_hf_qwen35_substrate(num_layers=2, num_experts=16, hidden_size=48, moe_inter=24, top_k=4)
        hf_mask, hf_lobes = _make_laminar_mask(num_layers=2, num_experts=16, active_count=12)
        acc_hf = AccGhostMonitor(hf_mask, tau_fact=0.20, tau_calc=0.18)
        rt_hf = MatryoshkaSliceRuntime(hf_mask, lobe_map=hf_lobes, top_k=4, min_experts_per_layer=4)
        rt_hf.set_slice(MatryoshkaSliceTier.SLICE_FAST_9P5B)
        rt_hf.attach(hf_sub, acc_monitor=acc_hf)

        for _l, mlp, _ in hf_sub.discover_moe_blocks():
            if hasattr(mlp.experts, "_is_expert_parallel"):
                self.assertTrue(bool(getattr(mlp.experts, "_is_expert_parallel")))

        with torch.no_grad():
            hf_out = hf_sub.model(x, use_cache=False)
            hf_out_t1 = hf_sub.model(x[:, :1], use_cache=False)
        self.assertTrue(torch.isfinite(hf_out.logits).all())
        self.assertTrue(torch.isfinite(hf_out_t1.logits).all())
        any_sentinel = any(
            bool((sel == 16).any().item()) for sel, _w in rt_hf.latest_sentinel_decisions.values()
        )
        self.assertTrue(any_sentinel)
        self.assertGreater(rt_hf.telemetry.skipped_expert_evals, 0)
        self.assertGreater(rt_hf.telemetry.compute_savings_ratio, 0.0)

        rt_hf.detach()
        for _l, mlp, _ in hf_sub.discover_moe_blocks():
            if hasattr(mlp.experts, "_is_expert_parallel"):
                self.assertFalse(bool(getattr(mlp.experts, "_is_expert_parallel")))

    def test_slice_ridge_compensation_apply_and_exact_restore_and_serialization(self) -> None:
        sub = _make_synthetic_substrate(num_layers=3, num_experts=16, hidden_size=32, moe_inter=16, shared_inter=32, top_k=4)
        mask, lobe_map = _make_laminar_mask(num_layers=3, num_experts=16, active_count=12)
        batches = _make_batches(vocab_size=64, num_batches=5, seq_len=16, seed=1969)

        base_shared = {
            l_idx: mlp.shared_expert.down_proj.weight.detach().clone()
            for l_idx, mlp, _ in sub.discover_moe_blocks()
        }
        rt = MatryoshkaSliceRuntime(mask, lobe_map=lobe_map, top_k=4, min_experts_per_layer=4)
        cal_reports = rt.calibrate_slice_ridge(
            sub,
            batches,
            tiers=(MatryoshkaSliceTier.SLICE_FAST_9P5B,),
            ridge_cfg=RidgeCompensationConfig(target_mode="shared_expert", ridge_lambda=1e-2, trust_region_ratio=1.0),
        )
        self.assertIn(MatryoshkaSliceTier.SLICE_FAST_9P5B.value, cal_reports)
        self.assertLess(
            cal_reports[MatryoshkaSliceTier.SLICE_FAST_9P5B.value].logit_kl_after,
            cal_reports[MatryoshkaSliceTier.SLICE_FAST_9P5B.value].logit_kl_before,
        )
        # Non-destructive calibration leaves base weights intact
        for l_idx, mlp, _ in sub.discover_moe_blocks():
            self.assertTrue(torch.equal(mlp.shared_expert.down_proj.weight, base_shared[l_idx]))

        # Attaching and switching to SLICE_FAST applies compensation; returning to FULL restores bit-identically
        rt.attach(sub)
        rt.set_slice(MatryoshkaSliceTier.SLICE_FAST_9P5B)
        changed = any(
            not torch.equal(mlp.shared_expert.down_proj.weight, base_shared[l_idx])
            for l_idx, mlp, _ in sub.discover_moe_blocks()
        )
        self.assertTrue(changed)

        rt.set_slice(MatryoshkaSliceTier.SLICE_FULL_22P9B)
        for l_idx, mlp, _ in sub.discover_moe_blocks():
            self.assertTrue(torch.equal(mlp.shared_expert.down_proj.weight, base_shared[l_idx]))
        rt.detach()

        # Serialization round-trip
        meta = rt.export_metadata()
        raw_json = json.dumps(meta)
        rt2 = MatryoshkaSliceRuntime.from_metadata(json.loads(raw_json))
        self.assertEqual(rt2.nested_order, rt.nested_order)
        self.assertEqual(rt2.locked_experts, rt.locked_experts)
        for tier in MatryoshkaSliceTier:
            self.assertEqual(
                rt2.get_slice_spec(tier).layer_active_experts,
                rt.get_slice_spec(tier).layer_active_experts,
            )


class TestRing0AstFirewallCompliance(unittest.TestCase):
    def test_ring1_ast_firewall_and_node_budget(self) -> None:
        report = audit_ring1_tree(WORKTREE_ROOT / "src" / "armstrong")
        self.assertTrue(report.passed, report.summary())
        self.assertEqual(len(report.violations), 0)

        for rel in (
            "src/armstrong/cortex/ridge_compensation.py",
            "src/armstrong/cortex/matryoshka_slicing.py",
        ):
            src = (WORKTREE_ROOT / rel).read_text(encoding="utf-8")
            nodes = sum(1 for _ in ast.walk(ast.parse(src)))
            self.assertLess(nodes, 10_000, f"{rel} has {nodes} AST nodes >= 10,000")


if __name__ == "__main__":
    unittest.main()
