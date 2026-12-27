from __future__ import annotations

# ============================================================================
# Part 1: Brain Layout 2.0 — 3D Connectome, TRN Inhibition & Core/Matrix Gain
# ============================================================================

import ast
from pathlib import Path
import tempfile
from typing import Dict, List, Tuple
import unittest

import torch
import torch.nn.functional as F
from transformers.models.qwen3_5_moe import Qwen3_5MoeForCausalLM, Qwen3_5MoeTextConfig

from armstrong.config import SubstrateConfig
from armstrong.cortex.cale_mask_runtime import CaleMoEMaskRuntime
from armstrong.cortex.chap_surgery import BrodmannLaminarMask, LayerMaskSpec
from armstrong.experimental.connectome_3d import (
    PLASTIC_LOBES,
    Connectome3DTopology,
    ExpertCoord3D,
    FunctionalLobe,
    ThalamicGainConfig,
    ThalamicGainMode,
    ThalamicReticularController,
    measure_cross_lobe_drift,
)
from armstrong.cortex.substrate import CorticalSubstrate, SyntheticQwen36MoE
from armstrong.rsi.ring0_evaluator import audit_ring1_tree
from armstrong.subcortical.acc_ghost_monitor import AccGhostMonitor

torch.set_num_threads(10)


def c3d__make_synthetic_substrate(
    num_layers: int = 4,
    num_experts: int = 16,
    hidden_size: int = 64,
    moe_inter: int = 32,
    top_k: int = 4,
    seed: int = 1969,
) -> CorticalSubstrate:
    cfg = SubstrateConfig(
        hf_repo_id="synthetic/qwen36-connectome-v070",
        architecture="SyntheticQwen36MoE",
        model_type="synthetic_qwen36_moe",
        num_hidden_layers=num_layers,
        hidden_size=hidden_size,
        num_experts=num_experts,
        num_experts_per_tok=top_k,
        moe_intermediate_size=moe_inter,
        shared_expert_intermediate_size=moe_inter,
        full_attention_interval=4,
        mtp_num_hidden_layers=1,
        vocab_size=128,
    )
    gen = torch.Generator().manual_seed(seed)
    model = SyntheticQwen36MoE(cfg)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name and p.ndim == 1:
                p.fill_(1.0)
            else:
                p.copy_(torch.randn(p.shape, generator=gen, dtype=p.dtype) * 0.12)
    model.eval()
    return CorticalSubstrate(model=model, cfg=cfg)


def c3d__make_hf_qwen35_substrate(
    num_layers: int = 4,
    num_experts: int = 16,
    hidden_size: int = 64,
    moe_inter: int = 32,
    top_k: int = 4,
    seed: int = 1969,
) -> CorticalSubstrate:
    hf_cfg = Qwen3_5MoeTextConfig(
        vocab_size=128,
        hidden_size=hidden_size,
        moe_intermediate_size=moe_inter,
        shared_expert_intermediate_size=moe_inter,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=num_experts,
        num_experts_per_tok=top_k,
        full_attention_interval=4,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        tie_word_embeddings=False,
    )
    model = Qwen3_5MoeForCausalLM(hf_cfg)
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if not p.is_floating_point():
                continue
            if "norm" in name and p.ndim == 1:
                p.fill_(1.0)
            else:
                p.copy_(torch.randn(p.shape, generator=gen, dtype=p.dtype) * 0.10)
    model.eval()
    sub_cfg = SubstrateConfig(
        hf_repo_id="hf/tiny-qwen3_5-moe-connectome",
        architecture="Qwen3_5MoeForCausalLM",
        model_type="qwen3_5_moe_text",
        num_hidden_layers=num_layers,
        hidden_size=hidden_size,
        num_experts=num_experts,
        num_experts_per_tok=top_k,
        moe_intermediate_size=moe_inter,
        shared_expert_intermediate_size=moe_inter,
        full_attention_interval=4,
        mtp_num_hidden_layers=1,
        vocab_size=128,
    )
    return CorticalSubstrate(model=model, cfg=sub_cfg)


def c3d__make_laminar_mask(num_layers: int = 4, num_experts: int = 16) -> BrodmannLaminarMask:
    """Builds a 4L/16E Brodmann mask with 1 super, 1 outlier, 2 ghost (fact+calc), 12 plastic active."""
    layers: Dict[int, LayerMaskSpec] = {}
    for l_idx in range(num_layers):
        super_e = [0]
        outlier_e = [1]
        ghost_fact = [14]
        ghost_calc = [15]
        ghost_dormant: List[int] = []
        active = list(range(0, 14))
        chap_scores = [round(1.0 + 0.1 * ((e * 7 + l_idx * 3) % 16), 4) for e in range(num_experts)]
        layers[l_idx] = LayerMaskSpec(
            layer_idx=l_idx,
            active_experts=active,
            super_experts=super_e,
            outlier_experts=outlier_e,
            ghost_fact_experts=ghost_fact,
            ghost_calc_experts=ghost_calc,
            ghost_dormant_experts=ghost_dormant,
            chap_scores=chap_scores,
        )
    return BrodmannLaminarMask(
        model_id="test/qwen36-connectome",
        num_layers=num_layers,
        num_experts_per_layer=num_experts,
        layers=layers,
    )


def _extract_router_weights(substrate: CorticalSubstrate) -> Dict[int, torch.Tensor]:
    weights: Dict[int, torch.Tensor] = {}
    for l_idx, _mlp, gate in substrate.discover_moe_blocks():
        weights[l_idx] = gate.weight.detach().clone()
    return weights


def _make_probe_inputs(vocab_size: int = 128, seed: int = 2027) -> Dict[FunctionalLobe, List[torch.Tensor]]:
    gen = torch.Generator().manual_seed(seed)
    probes: Dict[FunctionalLobe, List[torch.Tensor]] = {}
    for lb in PLASTIC_LOBES:
        probes[lb] = [torch.randint(0, vocab_size, (2, 8), generator=gen) for _ in range(2)]
    return probes


class TestConnectome3DTopology(unittest.TestCase):
    def test_topology_invariants_locks_quorum_and_json_roundtrip(self) -> None:
        mask = c3d__make_laminar_mask(num_layers=4, num_experts=16)
        sub = c3d__make_synthetic_substrate(num_layers=4, num_experts=16, seed=1969)
        router_w = _extract_router_weights(sub)

        # Verify local RNG does not perturb global torch RNG state
        global_rng_before = torch.get_rng_state().clone()
        topo = Connectome3DTopology.from_laminar_mask(mask, router_weights=router_w, seed=1969)
        global_rng_after = torch.get_rng_state()
        self.assertTrue(torch.equal(global_rng_before, global_rng_after))

        # Deterministic reproducibility
        topo_repeat = Connectome3DTopology.from_laminar_mask(mask, router_weights=router_w, seed=1969)
        self.assertEqual(topo.to_dict(), topo_repeat.to_dict())

        for l_idx in range(4):
            # SHARED_BACKBONE locked (super + outlier)
            bb = topo.experts_in_lobe(l_idx, FunctionalLobe.SHARED_BACKBONE)
            self.assertEqual(set(bb), {0, 1})
            self.assertEqual(topo.unlocked_experts_in_lobe(l_idx, FunctionalLobe.SHARED_BACKBONE), [])
            for eid in bb:
                c = topo.coord_of(l_idx, eid)
                self.assertTrue(c.locked)
                self.assertEqual(topo.lobe_of_expert(l_idx, eid), FunctionalLobe.SHARED_BACKBONE)

            # GHOST_EXCISED locked
            ghosts = topo.experts_in_lobe(l_idx, FunctionalLobe.GHOST_EXCISED)
            self.assertEqual(set(ghosts), {14, 15})
            self.assertEqual(topo.unlocked_experts_in_lobe(l_idx, FunctionalLobe.GHOST_EXCISED), [])
            for eid in ghosts:
                self.assertTrue(topo.coord_of(l_idx, eid).locked)

            # Quorum >= min(2, 12 // 4) = 2 per plastic lobe, and descending saliency rank
            counts = topo.lobe_counts(l_idx)
            for lb in PLASTIC_LOBES:
                self.assertGreaterEqual(counts[lb], 2)
                eids = topo.experts_in_lobe(l_idx, lb)
                self.assertEqual(eids, topo.unlocked_experts_in_lobe(l_idx, lb))
                sals = [topo.coord_of(l_idx, eid).saliency for eid in eids]
                ranks = [topo.coord_of(l_idx, eid).intra_column_rank for eid in eids]
                self.assertEqual(ranks, list(range(len(eids))))
                self.assertEqual(sals, sorted(sals, reverse=True))

        # Reassignment rejects locked experts and non-plastic target lobes
        with self.assertRaises(ValueError):
            topo.reassign_expert_lobe(0, 0, FunctionalLobe.CODE_ALGORITHMIC)
        with self.assertRaises(ValueError):
            topo.reassign_expert_lobe(0, 14, FunctionalLobe.CODE_ALGORITHMIC)

        unlocked_spatial = topo.unlocked_experts_in_lobe(0, FunctionalLobe.SPATIAL_GRID)
        moved_eid = unlocked_spatial[0]
        with self.assertRaises(ValueError):
            topo.reassign_expert_lobe(0, moved_eid, FunctionalLobe.SHARED_BACKBONE)

        topo.reassign_expert_lobe(0, moved_eid, FunctionalLobe.CODE_ALGORITHMIC)
        self.assertEqual(topo.lobe_of_expert(0, moved_eid), FunctionalLobe.CODE_ALGORITHMIC)
        # Ranks remain contiguous 0..k-1 after reassignment
        for lb in (FunctionalLobe.SPATIAL_GRID, FunctionalLobe.CODE_ALGORITHMIC):
            eids = topo.experts_in_lobe(0, lb)
            self.assertEqual([topo.coord_of(0, e).intra_column_rank for e in eids], list(range(len(eids))))

        # JSON round-trip
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "connectome_3d.json"
            topo.save_json(p)
            loaded = Connectome3DTopology.load_json(p)
            self.assertEqual(loaded.to_dict(), topo.to_dict())

    def test_skewed_probe_affinities_still_enforce_quorum(self) -> None:
        mask = c3d__make_laminar_mask(num_layers=2, num_experts=16)
        # Heavily skew all experts toward lobe 0 (SPATIAL_GRID)
        aff = torch.zeros((2, 16, 4), dtype=torch.float32)
        aff[:, :, 0] = 5.0
        for e in range(16):
            aff[:, e, 1] = 0.1 * e
            aff[:, e, 2] = 0.05 * (15 - e)
            aff[:, e, 3] = 0.02 * ((e * 5) % 16)

        topo = Connectome3DTopology.from_laminar_mask(mask, probe_affinities=aff, seed=1969)
        for l_idx in range(2):
            counts = topo.lobe_counts(l_idx)
            for lb in PLASTIC_LOBES:
                self.assertGreaterEqual(counts[lb], 2)

    def test_small_unlocked_count_quorum_scaling(self) -> None:
        # 5 unlocked active experts -> quorum = min(2, 5 // 4) = 1
        spec5 = LayerMaskSpec(
            layer_idx=0,
            active_experts=[0, 1, 2, 3, 4, 5],
            super_experts=[0],
            outlier_experts=[],
            ghost_fact_experts=[6],
            ghost_calc_experts=[7],
            ghost_dormant_experts=[],
            chap_scores=[1.0] * 8,
        )
        mask5 = BrodmannLaminarMask("small", 1, 8, {0: spec5})
        topo5 = Connectome3DTopology.from_laminar_mask(mask5, seed=1969)
        for lb in PLASTIC_LOBES:
            self.assertGreaterEqual(topo5.lobe_counts(0)[lb], 1)

        # 2 unlocked active experts -> quorum = min(2, 2 // 4) = 0 (does not crash)
        spec2 = LayerMaskSpec(
            layer_idx=0,
            active_experts=[0, 1, 2],
            super_experts=[0],
            outlier_experts=[],
            ghost_fact_experts=[3],
            ghost_calc_experts=[],
            ghost_dormant_experts=[],
            chap_scores=[1.0] * 4,
        )
        mask2 = BrodmannLaminarMask("tiny", 1, 4, {0: spec2})
        topo2 = Connectome3DTopology.from_laminar_mask(mask2, seed=1969)
        self.assertEqual(sum(topo2.lobe_counts(0)[lb] for lb in PLASTIC_LOBES), 2)


class TestThalamicControllerAndGhostInvariant(unittest.TestCase):
    def test_balanced_mode_is_exact_identity_and_temporary_mode_restores_on_error(self) -> None:
        sub = c3d__make_synthetic_substrate(num_layers=4, num_experts=16, seed=1969)
        mask = c3d__make_laminar_mask(num_layers=4, num_experts=16)
        topo = Connectome3DTopology.from_laminar_mask(
            mask, router_weights=_extract_router_weights(sub), seed=1969
        )
        ctrl = ThalamicReticularController(topology=topo, mode=ThalamicGainMode.BALANCED)
        gen = torch.Generator().manual_seed(2027)
        x = torch.randint(0, 128, (1, 6), generator=gen)

        with torch.no_grad():
            sub.clear_hooks()
            out_plain = sub.model(x)["logits"].clone()
            sub.attach_router_hooks(ctrl.make_router_interceptor())
            out_bal = sub.model(x)["logits"].clone()
            sub.clear_hooks()
        self.assertTrue(torch.equal(out_plain, out_bal))

        with self.assertRaises(RuntimeError):
            with ctrl.temporary_mode(
                ThalamicGainMode.CORE_AUDITOR,
                active_lobe_override=FunctionalLobe.CODE_ALGORITHMIC,
                isolated_lobes={FunctionalLobe.SPATIAL_GRID},
            ):
                self.assertEqual(ctrl.mode, ThalamicGainMode.CORE_AUDITOR)
                raise RuntimeError("boom")
        self.assertEqual(ctrl.mode, ThalamicGainMode.BALANCED)
        self.assertIsNone(ctrl.active_lobe_override)
        self.assertEqual(ctrl.isolated_lobes, set())

    def test_dynamic_lobe_reassignment_syncs_controller_cache(self) -> None:
        mask = c3d__make_laminar_mask(num_layers=2, num_experts=16)
        topo = Connectome3DTopology.from_laminar_mask(mask, seed=1969)
        ctrl = ThalamicReticularController(topology=topo, mode=ThalamicGainMode.BALANCED)
        ctrl.set_isolated_lobes({FunctionalLobe.CODE_ALGORITHMIC})

        spatial_eid = topo.unlocked_experts_in_lobe(0, FunctionalLobe.SPATIAL_GRID)[0]
        raw = torch.zeros((2, 16), dtype=torch.float32)
        p_before = F.softmax(ctrl.modulate_layer_logits(0, raw), dim=-1)
        self.assertGreater(float(p_before[0, spatial_eid].item()), 0.0)

        topo.reassign_expert_lobe(0, spatial_eid, FunctionalLobe.CODE_ALGORITHMIC)
        p_after = F.softmax(ctrl.modulate_layer_logits(0, raw), dim=-1)
        self.assertAlmostEqual(float(p_after[0, spatial_eid].item()), 0.0, places=7)
    def test_matrix_entropy_strictly_exceeds_core_without_weight_reload(self) -> None:
        for builder_name, builder in (
            ("synthetic", c3d__make_synthetic_substrate),
            ("hf_qwen35", c3d__make_hf_qwen35_substrate),
        ):
            with self.subTest(substrate=builder_name):
                sub = builder(num_layers=4, num_experts=16, seed=1969)
                mask = c3d__make_laminar_mask(num_layers=4, num_experts=16)
                topo = Connectome3DTopology.from_laminar_mask(
                    mask, router_weights=_extract_router_weights(sub), seed=1969
                )
                ctrl = ThalamicReticularController(topology=topo)
                sub.attach_router_hooks(interceptor=ctrl.make_router_interceptor())

                gen = torch.Generator().manual_seed(2027)
                input_ids = torch.randint(0, 128, (2, 10), generator=gen)

                with torch.no_grad():
                    ctrl.set_mode(ThalamicGainMode.BALANCED)
                    ctrl.reset_telemetry()
                    sub.model(input_ids)
                    ent_balanced = ctrl.mean_routing_entropy()

                    ctrl.set_mode(ThalamicGainMode.MATRIX_PROPOSER)
                    ctrl.reset_telemetry()
                    sub.model(input_ids)
                    ent_matrix = ctrl.mean_routing_entropy()

                    ctrl.set_mode(ThalamicGainMode.CORE_AUDITOR)
                    ctrl.reset_telemetry()
                    sub.model(input_ids)
                    ent_core = ctrl.mean_routing_entropy()

                sub.clear_hooks()
                self.assertGreater(ent_matrix, ent_balanced)
                self.assertGreater(ent_matrix, ent_core)
                self.assertLess(ent_core, ent_balanced)

    def test_late_layer_taper_and_shared_backbone_immunity(self) -> None:
        mask = c3d__make_laminar_mask(num_layers=8, num_experts=16)
        topo = Connectome3DTopology.from_laminar_mask(mask, seed=1969)
        cfg = ThalamicGainConfig(late_layer_taper_start=0.70, late_layer_min_scale=0.45)
        ctrl = ThalamicReticularController(topology=topo, config=cfg, mode=ThalamicGainMode.CORE_AUDITOR)

        self.assertAlmostEqual(ctrl.layer_taper(0), 1.0, places=6)
        self.assertAlmostEqual(ctrl.layer_taper(4), 1.0, places=6)
        self.assertAlmostEqual(ctrl.layer_taper(7), 0.45, places=6)
        self.assertGreater(ctrl.layer_taper(5), ctrl.layer_taper(7))

        # SHARED_BACKBONE experts are never masked even when requested in isolated_lobes
        ctrl.set_isolated_lobes({FunctionalLobe.SHARED_BACKBONE, FunctionalLobe.CODE_ALGORITHMIC})
        self.assertNotIn(FunctionalLobe.SHARED_BACKBONE, ctrl.isolated_lobes)
        self.assertIn(FunctionalLobe.CODE_ALGORITHMIC, ctrl.isolated_lobes)

        gen = torch.Generator().manual_seed(2027)
        raw_logits = torch.randn((4, 16), generator=gen, dtype=torch.float32)
        mod_logits = ctrl.modulate_layer_logits(0, raw_logits)
        probs = F.softmax(mod_logits, dim=-1)

        code_eids = topo.experts_in_lobe(0, FunctionalLobe.CODE_ALGORITHMIC)
        bb_eids = topo.experts_in_lobe(0, FunctionalLobe.SHARED_BACKBONE)
        self.assertTrue(torch.allclose(probs[:, code_eids], torch.zeros_like(probs[:, code_eids]), atol=1e-6))
        self.assertGreater(float(probs[:, bb_eids].sum().item()), 0.0)
        # REAP renormalization sums to 1.0 over surviving experts
        self.assertTrue(torch.allclose(probs.sum(dim=-1), torch.ones(4), atol=1e-5))

    def test_acc_ghost_monitor_observes_exact_raw_premask_logits(self) -> None:
        sub = c3d__make_synthetic_substrate(num_layers=4, num_experts=16, seed=1969)
        mask = c3d__make_laminar_mask(num_layers=4, num_experts=16)
        topo = Connectome3DTopology.from_laminar_mask(
            mask, router_weights=_extract_router_weights(sub), seed=1969
        )

        # Boost ghost_fact router vector at layer 0 so ghost mass is clearly non-trivial
        with torch.no_grad():
            for _l, _mlp, gate in sub.discover_moe_blocks():
                gate.weight.data[14] *= 3.5
                gate.weight.data[15] *= 2.5

        acc_ref = AccGhostMonitor(mask, tau_fact=0.05, tau_calc=0.05)
        acc_ctrl = AccGhostMonitor(mask, tau_fact=0.05, tau_calc=0.05)
        cale_rt = CaleMoEMaskRuntime(mask, acc_monitor=None)
        ctrl = ThalamicReticularController(
            topology=topo,
            mode=ThalamicGainMode.CORE_AUDITOR,
            cale_mask_runtime=cale_rt,
            acc_monitor=acc_ctrl,
        )
        ctrl.set_isolated_lobes({FunctionalLobe.SPATIAL_GRID})

        gen = torch.Generator().manual_seed(2027)
        input_ids = torch.randint(0, 128, (1, 6), generator=gen)

        # Reference pass: collect exact raw logits directly from unmodulated hooks
        sub.attach_router_hooks(interceptor=None)
        with torch.no_grad():
            sub.model(input_ids)
        raw_layer0 = sub.latest_router_logits[0].clone()
        acc_ref.reset_step()
        acc_ref.observe_layer_logits(0, raw_layer0)

        # Controller pass: CORE_AUDITOR + TRN + Cale -inf mask + isolated_lobes
        acc_ctrl.reset_step()
        sub.attach_router_hooks(interceptor=ctrl.make_router_interceptor())
        with torch.no_grad():
            sub.model(input_ids)
        sub.clear_hooks()

        # Layer 0 receives identical input hidden states, so AccGhostMonitor MUST see exact raw logits
        self.assertAlmostEqual(
            acc_ctrl._step_fact_mass[0], acc_ref._step_fact_mass[0], places=7
        )
        self.assertAlmostEqual(
            acc_ctrl._step_calc_mass[0], acc_ref._step_calc_mass[0], places=7
        )
        # Meanwhile, post-modulation logits MUST have -inf on ghost experts 14 and 15
        mod_probs_l0 = F.softmax(ctrl.latest_modulated_logits[0].float(), dim=-1)
        self.assertAlmostEqual(float(mod_probs_l0[:, 14].sum().item()), 0.0, places=7)
        self.assertAlmostEqual(float(mod_probs_l0[:, 15].sum().item()), 0.0, places=7)


        # Also verify CaleMoEMaskRuntime-owned AccGhostMonitor gets identical raw logits
        acc_via_cale = AccGhostMonitor(mask, tau_fact=0.05, tau_calc=0.05)
        cale_owned = CaleMoEMaskRuntime(mask, acc_monitor=acc_via_cale)
        ctrl2 = ThalamicReticularController(
            topology=topo,
            mode=ThalamicGainMode.MATRIX_PROPOSER,
            cale_mask_runtime=cale_owned,
            acc_monitor=None,
        )
        acc_via_cale.reset_step()
        sub.attach_router_hooks(interceptor=ctrl2.make_router_interceptor())
        with torch.no_grad():
            sub.model(input_ids)
        sub.clear_hooks()
        self.assertAlmostEqual(acc_via_cale._step_fact_mass[0], acc_ref._step_fact_mass[0], places=7)
        self.assertAlmostEqual(acc_via_cale._step_calc_mass[0], acc_ref._step_calc_mass[0], places=7)


class TestCrossLobeDriftDualArchitecture(unittest.TestCase):
    def _assert_drift_invariants(self, sub: CorticalSubstrate, label: str) -> Dict[str, object]:
        mask = c3d__make_laminar_mask(num_layers=4, num_experts=16)
        topo = Connectome3DTopology.from_laminar_mask(
            mask, router_weights=_extract_router_weights(sub), seed=1969
        )
        cale_rt = CaleMoEMaskRuntime(mask)
        ctrl = ThalamicReticularController(topology=topo, cale_mask_runtime=cale_rt)
        probes = _make_probe_inputs(vocab_size=128, seed=2027)

        report = measure_cross_lobe_drift(
            substrate=sub,
            controller=ctrl,
            target_lobe=FunctionalLobe.SPATIAL_GRID,
            probe_inputs_by_lobe=probes,
            perturbation_scale=0.20,
            seed=1969,
        )

        self.assertGreater(report["max_target_lobe_weight_delta"], 0.0, msg=label)
        self.assertEqual(report["max_off_lobe_weight_delta"], 0.0, msg=label)
        self.assertEqual(report["max_shared_backbone_weight_delta"], 0.0, msg=label)
        self.assertTrue(report["weights_restored"], msg=label)
        self.assertTrue(report["trn_reduces_drift_vs_balanced"], msg=f"{label}: {report}")
        self.assertTrue(report["trn_beats_random_null"], msg=f"{label}: {report}")
        self.assertLess(report["kl_drift_core_auditor"], report["kl_drift_balanced"], msg=label)
        self.assertLess(report["kl_drift_core_auditor"], report["kl_drift_random_null"], msg=label)
        self.assertLess(
            report["off_lobe_target_mass_core_auditor"],
            report["off_lobe_target_mass_balanced"],
            msg=label,
        )
        self.assertLess(
            report["off_lobe_target_mass_core_auditor"],
            report["off_lobe_target_mass_random_null"],
            msg=label,
        )
        return report

    def test_cross_lobe_drift_synthetic_qwen36_moe(self) -> None:
        sub = c3d__make_synthetic_substrate(num_layers=4, num_experts=16, top_k=4, seed=1969)
        self._assert_drift_invariants(sub, "SyntheticQwen36MoE")

    def test_cross_lobe_drift_hf_qwen35_moe_3d_fused(self) -> None:
        for top_k in (4, 8):
            with self.subTest(top_k=top_k):
                sub = c3d__make_hf_qwen35_substrate(num_layers=4, num_experts=16, top_k=top_k, seed=1969)
                self._assert_drift_invariants(sub, f"HF_Qwen3_5MoeForCausalLM(top_k={top_k})")


class TestConnectomeRing0AstFirewallCompliance(unittest.TestCase):
    def test_connectome_3d_passes_ring0_ast_firewall_and_node_budget(self) -> None:
        src_root = Path(__file__).resolve().parents[1] / "src" / "armstrong"
        connectome_file = src_root / "experimental" / "connectome_3d.py"
        self.assertTrue(connectome_file.exists())

        tree = ast.parse(connectome_file.read_text(encoding="utf-8"), filename=str(connectome_file))
        ast_nodes = sum(1 for _ in ast.walk(tree))
        self.assertLess(ast_nodes, 10_000)

        report = audit_ring1_tree(src_root)
        self.assertTrue(
            report.passed,
            msg=f"Ring-0 AST firewall violations: {report.violations}",
        )


# ============================================================================
# Part 2: Closed-Form FP64 Ridge Compensation & Matryoshka Rank Slicing
# ============================================================================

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
from armstrong.experimental.matryoshka_slicing import (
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


def rm__make_synthetic_substrate(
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


def rm__make_hf_qwen35_substrate(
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


def rm__make_laminar_mask(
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
        sub = rm__make_synthetic_substrate(num_layers=4, num_experts=16, hidden_size=32, moe_inter=16, shared_inter=32, top_k=4)
        mask, _ = rm__make_laminar_mask(num_layers=4, num_experts=16, active_count=8)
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
        sub = rm__make_synthetic_substrate(num_layers=3, num_experts=16, hidden_size=32, moe_inter=16, shared_inter=32, top_k=4)
        with torch.no_grad():
            sub.model.mtp_proj.weight.mul_(20.0)
            sub.model.mtp_head.weight.mul_(20.0)
        mask, _ = rm__make_laminar_mask(num_layers=3, num_experts=16, active_count=8)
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
        sub_strict = rm__make_synthetic_substrate(num_layers=2, num_experts=16, hidden_size=32, moe_inter=16, shared_inter=32, top_k=4)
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
        rep_strict = comp_strict.heal_model(sub_strict, None, rm__make_laminar_mask(2, 16, 8)[0], batches)
        self.assertEqual(rep_strict.chosen_step_size, 0.0)
        for l, m, _ in sub_strict.discover_moe_blocks():
            self.assertTrue(torch.equal(m.shared_expert.down_proj.weight, before_s[l]))

    def test_synthetic_same_lobe_experts_zero_off_lobe_mutation(self) -> None:
        sub = rm__make_synthetic_substrate(num_layers=3, num_experts=16, hidden_size=32, moe_inter=16, shared_inter=24, top_k=4)
        mask, lobe_map = rm__make_laminar_mask(num_layers=3, num_experts=16, active_count=10)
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
        base_sub = rm__make_hf_qwen35_substrate(num_layers=2, num_experts=16, hidden_size=48, moe_inter=24, shared_inter=48, top_k=4)
        mask, lobe_map = rm__make_laminar_mask(num_layers=2, num_experts=16, active_count=8)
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
        mask, lobe_map = rm__make_laminar_mask(num_layers=4, num_experts=32, active_count=26)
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
        mask, lobe_map = rm__make_laminar_mask(num_layers=40, num_experts=256, active_count=160)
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
        syn_sub = rm__make_synthetic_substrate(num_layers=3, num_experts=16, hidden_size=32, moe_inter=16, top_k=4)
        mask, lobe_map = rm__make_laminar_mask(num_layers=3, num_experts=16, active_count=12)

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
        hf_sub = rm__make_hf_qwen35_substrate(num_layers=2, num_experts=16, hidden_size=48, moe_inter=24, top_k=4)
        hf_mask, hf_lobes = rm__make_laminar_mask(num_layers=2, num_experts=16, active_count=12)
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
        sub = rm__make_synthetic_substrate(num_layers=3, num_experts=16, hidden_size=32, moe_inter=16, shared_inter=32, top_k=4)
        mask, lobe_map = rm__make_laminar_mask(num_layers=3, num_experts=16, active_count=12)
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


class TestRidgeMatryoshkaRing0AstFirewallCompliance(unittest.TestCase):
    def test_ring1_ast_firewall_and_node_budget(self) -> None:
        report = audit_ring1_tree(WORKTREE_ROOT / "src" / "armstrong")
        self.assertTrue(report.passed, report.summary())
        self.assertEqual(len(report.violations), 0)

        for rel in (
            "src/armstrong/cortex/ridge_compensation.py",
            "src/armstrong/experimental/matryoshka_slicing.py",
        ):
            src = (WORKTREE_ROOT / rel).read_text(encoding="utf-8")
            nodes = sum(1 for _ in ast.walk(ast.parse(src)))
            self.assertLess(nodes, 10_000, f"{rel} has {nodes} AST nodes >= 10,000")


# ============================================================================
# Part 3: 4-Split Zero-Overlap McNemar mid-p Gate & Two-Ledger ErrorBook
# ============================================================================

from fractions import Fraction
import json
import math
from pathlib import Path
import tempfile
import unittest

try:
    import torch

    torch.set_num_threads(10)
except ImportError:
    pass

from armstrong.probes import read_jsonl
from armstrong.rsi.agi_gauntlet import (
    ALL_TRACKS,
    BANNED_CHAP_SEED,
    ArmstrongGauntletSolver,
    SolverResponse,
)
from armstrong.rsi.error_book import (
    MAX_BLIND_STRING_LEN,
    BlindAuditEntry,
    ErrorBook,
    OpenDiagnosticEntry,
    compute_failure_signature,
)
from armstrong.rsi.ring0_evaluator import (
    Ring0Evaluator,
    audit_ring1_tree,
    save_manifest,
    verify_integrity,
)
from armstrong.rsi.statistical_gate import (
    ACCEPT_SEED,
    FOUR_SPLIT_SEEDS,
    SCREEN_SEED,
    SELECT_SEED,
    VAULT_SEED,
    RsiEvalSplit,
    StatisticalPromotionGate,
    evaluate_accept_paired,
    generate_split_tasks,
    mcnemar_mid_p_from_counts,
    mcnemar_mid_p_one_sided,
    seed_to_split,
    split_to_seed,
    validate_rsi_split_seed,
    verify_four_split_zero_overlap,
)

WORKTREE_ROOT = Path(__file__).resolve().parents[1]


def _analytical_mcnemar_mid_p(b: int, c: int) -> float:
    """Exact rational-arithmetic one-sided McNemar mid-p for H1: candidate > incumbent."""
    n = b + c
    if n == 0:
        return 1.0
    denom = 2 ** n
    if b > c:
        num = Fraction(sum(math.comb(n, k) for k in range(c)), denom) + Fraction(
            math.comb(n, c), 2 * denom
        )
        return float(num)
    if b == c:
        return 0.5
    # b < c: sum_{k=b+1}^n P(X=k) + 0.5 * P(X=b) = 1 - mid_p(c, b)
    return 1.0 - _analytical_mcnemar_mid_p(c, b)


def _make_paired_vectors(
    n00: int, n01: int, n10: int, n11: int
) -> tuple[list[int], list[int]]:
    inc = [0] * n00 + [0] * n01 + [1] * n10 + [1] * n11
    cand = [0] * n00 + [1] * n01 + [0] * n10 + [1] * n11
    return inc, cand


class TestMcNemarMidPExactMath(unittest.TestCase):
    def test_closed_form_analytical_values(self) -> None:
        # (b=5, c=0) -> 0.5 * 2^-5 == 0.015625 exact
        inc, cand = _make_paired_vectors(n00=3, n01=5, n10=0, n11=10)
        res = mcnemar_mid_p_one_sided(inc, cand)
        self.assertEqual((res.n00, res.n01, res.n10, res.n11), (3, 5, 0, 10))
        self.assertEqual(res.n_discordant, 5)
        self.assertEqual(res.net_flips, 5)
        self.assertAlmostEqual(res.mid_p, 0.015625, places=15)
        self.assertAlmostEqual(res.exact_p, 0.03125, places=15)
        self.assertAlmostEqual(res.two_sided_mid_p, 0.03125, places=15)

        # (b=19, c=5) exact rational check: (sum_{k=0}^4 C(24,k) + 0.5*C(24,5)) / 2^24
        expected_19_5 = _analytical_mcnemar_mid_p(19, 5)
        inc_19, cand_19 = _make_paired_vectors(n00=2, n01=19, n10=5, n11=12)
        res_19 = mcnemar_mid_p_one_sided(inc_19, cand_19)
        self.assertAlmostEqual(res_19.mid_p, expected_19_5, places=14)
        self.assertLess(res_19.mid_p, res_19.exact_p)

        # Cross-check a broad table of small/medium (b, c) pairs against exact Fraction ground truth
        for b, c in [
            (0, 0),
            (1, 0),
            (0, 1),
            (7, 7),
            (12, 3),
            (3, 12),
            (25, 11),
            (40, 20),
            (80, 65),
        ]:
            mid_p, exact_p, log_mid_p = mcnemar_mid_p_from_counts(b, c)
            truth = _analytical_mcnemar_mid_p(b, c)
            self.assertAlmostEqual(mid_p, truth, places=12, msg=f"mismatch for ({b}, {c})")
            self.assertGreater(mid_p, 0.0)
            self.assertLessEqual(mid_p, 1.0)
            self.assertTrue(math.isfinite(log_mid_p))
            self.assertGreaterEqual(exact_p, mid_p - 1e-15 if b >= c else 0.0)

    def test_zero_discordant_and_tie_and_symmetry_invariants(self) -> None:
        # (b=0, c=0) -> mid_p == 1.0, exact_p == 1.0
        inc0, cand0 = _make_paired_vectors(n00=4, n01=0, n10=0, n11=6)
        res0 = mcnemar_mid_p_one_sided(inc0, cand0)
        self.assertEqual(res0.mid_p, 1.0)
        self.assertEqual(res0.exact_p, 1.0)
        self.assertEqual(res0.net_flips, 0)

        # (b=7, c=7) -> mid_p == 0.5 exact
        for b in (1, 7, 50, 500):
            mid_p, _, _ = mcnemar_mid_p_from_counts(b, b)
            self.assertEqual(mid_p, 0.5)

        # Exact symmetry: mid_p(b, c) + mid_p(c, b) == 1.0 within 1e-12
        for b, c in [(5, 0), (19, 5), (33, 17), (400, 350), (3000, 2800), (50000, 49500)]:
            p_bc, _, _ = mcnemar_mid_p_from_counts(b, c)
            p_cb, _, _ = mcnemar_mid_p_from_counts(c, b)
            self.assertAlmostEqual(p_bc + p_cb, 1.0, delta=1e-12)

    def test_large_sample_stability_no_underflow_or_nan(self) -> None:
        # b=3000, c=2800 -> n=5800, z = (3000 - 2900) / sqrt(5800 / 4) = 2.626128657...
        mid_p, exact_p, log_mid_p = mcnemar_mid_p_from_counts(3000, 2800)
        z = (3000 - 2800) / math.sqrt(5800.0)
        normal_approx = 0.5 * math.erfc(z / math.sqrt(2.0))
        self.assertTrue(math.isfinite(mid_p) and math.isfinite(exact_p) and math.isfinite(log_mid_p))
        self.assertGreater(mid_p, 0.0)
        self.assertLess(mid_p, 0.01)
        self.assertAlmostEqual(mid_p, normal_approx, delta=2e-4)

        # Extreme n = 100,000+ stability
        mid_big, exact_big, log_big = mcnemar_mid_p_from_counts(50500, 49500)
        self.assertTrue(math.isfinite(mid_big) and math.isfinite(exact_big) and math.isfinite(log_big))
        self.assertGreater(mid_big, 0.0)
        self.assertLess(mid_big, 0.002)

        # Extreme tail underflow clamping preserves 0.0 < mid_p <= 1.0 and exact log_mid_p
        mid_ext, exact_ext, log_ext = mcnemar_mid_p_from_counts(100_000, 0)
        self.assertGreater(mid_ext, 0.0)
        self.assertLessEqual(mid_ext, 1.0)
        self.assertGreater(exact_ext, 0.0)
        self.assertAlmostEqual(log_ext, -100_001 * math.log(2.0), places=6)

    def test_input_validation_and_partial_score_diagnostics(self) -> None:
        with self.assertRaises(ValueError):
            mcnemar_mid_p_one_sided([], [])
        with self.assertRaises(ValueError):
            mcnemar_mid_p_one_sided([1, 0], [1])
        with self.assertRaises(ValueError):
            mcnemar_mid_p_one_sided([0, 2], [0, 1])

        # Binary saturation (n01=0, n10=0) with monotonic partial-score improvement
        res = mcnemar_mid_p_one_sided(
            [True, True, True, True, True, True],
            [True, True, True, True, True, True],
            incumbent_partial_scores=[0.6, 0.7, 0.7, 0.8, 0.75, 0.8],
            candidate_partial_scores=[0.8, 0.9, 0.85, 0.95, 0.9, 0.95],
        )
        self.assertEqual(res.mid_p, 1.0)
        self.assertIsNotNone(res.mean_partial_delta)
        self.assertGreater(res.mean_partial_delta, 0.14)
        self.assertIsNotNone(res.paired_sign_mid_p)
        # 6 positive, 0 negative -> 0.5 * 2^-6 = 0.0078125
        self.assertAlmostEqual(res.paired_sign_mid_p, 0.0078125, places=12)


class TestFourSplitArchitectureAndPromotionGate(unittest.TestCase):
    def test_four_split_zero_overlap_and_chap_1969_rejection(self) -> None:
        self.assertEqual(FOUR_SPLIT_SEEDS, (2027, 2028, 2030, 2029))
        self.assertEqual(split_to_seed(RsiEvalSplit.SCREEN), SCREEN_SEED)
        self.assertEqual(split_to_seed("select"), SELECT_SEED)
        self.assertEqual(split_to_seed(RsiEvalSplit.ACCEPT), ACCEPT_SEED)
        self.assertEqual(split_to_seed(RsiEvalSplit.VAULT), VAULT_SEED)
        self.assertEqual(seed_to_split(2030), RsiEvalSplit.ACCEPT)

        with self.assertRaises(ValueError):
            seed_to_split(BANNED_CHAP_SEED)
        with self.assertRaises(ValueError):
            validate_rsi_split_seed(1969)

        # Unauthenticated ACCEPT (2030) and VAULT (2029) must raise PermissionError
        for bad_tok in (None, "", "2030", object()):
            with self.assertRaises(PermissionError):
                validate_rsi_split_seed(ACCEPT_SEED, _accept_gate_token=bad_tok)
            with self.assertRaises(PermissionError):
                generate_split_tasks(RsiEvalSplit.ACCEPT, per_track=1, _accept_gate_token=bad_tok)
            with self.assertRaises(PermissionError):
                validate_rsi_split_seed(VAULT_SEED, _ring0_auth_token=bad_tok)
            with self.assertRaises(PermissionError):
                generate_split_tasks(RsiEvalSplit.VAULT, per_track=1, _ring0_auth_token=bad_tok)

        # Full 4-split zero-overlap report
        ov = verify_four_split_zero_overlap(per_track=8, sub_seed=0, repo_root=WORKTREE_ROOT)
        self.assertTrue(ov.zero_overlap)
        self.assertTrue(ov.open_three_split_zero_overlap)
        self.assertTrue(ov.four_split_zero_overlap)
        self.assertTrue(ov.banned_chap_seed_rejected)
        self.assertTrue(ov.accept_gate_sealed)
        self.assertTrue(ov.vault_gate_sealed)
        self.assertTrue(ov.ring0_integrity_verified)
        self.assertEqual(ov.overlap_count, 0)
        self.assertEqual(ov.overlapping_pairs, [])
        for s in FOUR_SPLIT_SEEDS:
            self.assertEqual(ov.total_fingerprints_per_seed[s], 48)

    def test_statistical_promotion_gate_rules(self) -> None:
        gate = StatisticalPromotionGate(
            alpha_accept=0.05,
            max_lobe_regressions=0,
            max_nullspace_kl=1e-5,
            max_mtp_kl_spike=0.05,
        )

        # 6 gains, 0 regressions -> mid_p = 0.0078125 <= 0.05 -> PROMOTED
        inc, cand = _make_paired_vectors(n00=4, n01=6, n10=0, n11=10)
        labels = ["lobe_a"] * 10 + ["lobe_b"] * 10
        dec_ok = gate.evaluate(
            inc,
            cand,
            group_labels=labels,
            reason_nullspace_kl=1e-6,
            mtp_kl_spike=0.01,
            cost_ratio_delta=0.05,
        )
        self.assertTrue(dec_ok.promoted)
        self.assertEqual(dec_ok.rejection_reasons, ())
        self.assertEqual(dec_ok.regressed_groups, ())

        # Reject on lobe regression (lobe_b has 1 regression, 0 gains)
        inc_r = [0, 0, 0, 0, 0, 0, 0, 1]
        cand_r = [1, 1, 1, 1, 1, 1, 1, 0]
        labels_r = ["lobe_a"] * 7 + ["lobe_b"]
        dec_reg = gate.evaluate(inc_r, cand_r, group_labels=labels_r)
        self.assertFalse(dec_reg.promoted)
        self.assertEqual(dec_reg.regressed_groups, ("lobe_b",))
        self.assertTrue(any("lobe_regression_cap_exceeded" in r for r in dec_reg.rejection_reasons))

        # Same outcome allowed when max_lobe_regressions=1
        dec_reg_ok = gate.evaluate(
            inc_r, cand_r, group_labels=labels_r, max_lobe_regressions=1
        )
        self.assertTrue(dec_reg_ok.promoted)

        # Reject on nullspace KL violation
        dec_ns = gate.evaluate(inc, cand, reason_nullspace_kl=2e-5)
        self.assertFalse(dec_ns.promoted)
        self.assertTrue(any("reason_nullspace_kl_exceeded" in r for r in dec_ns.rejection_reasons))

        # Reject on MTP KL spike violation
        dec_mtp = gate.evaluate(inc, cand, mtp_kl_spike=0.08)
        self.assertFalse(dec_mtp.promoted)
        self.assertTrue(any("mtp_kl_spike_exceeded" in r for r in dec_mtp.rejection_reasons))

        # Reject on RRSI cost-aware admissibility violation
        dec_cost = gate.evaluate(inc, cand, cost_ratio_delta=5.0)
        self.assertFalse(dec_cost.promoted)
        self.assertFalse(dec_cost.cost_admissible)
        self.assertTrue(any("cost_inadmissible" in r for r in dec_cost.rejection_reasons))

        # Reject on insufficient significance (2 gains, 0 regressions -> mid_p = 0.125 > 0.05)
        inc_small, cand_small = _make_paired_vectors(n00=2, n01=2, n10=0, n11=10)
        dec_small = gate.evaluate(inc_small, cand_small)
        self.assertFalse(dec_small.promoted)
        self.assertTrue(any("mcnemar_not_significant" in r for r in dec_small.rejection_reasons))

    def test_evaluate_accept_paired_redacted_and_vault_via_ring0(self) -> None:
        incumbent = ArmstrongGauntletSolver(mode="v0.4.5_control")
        # Upgraded solver fixes ARC track without regressing any other track
        candidate = ArmstrongGauntletSolver(
            mode="v0.4.5_control",
            arc_solver=lambda t: SolverResponse(
                answer=t._ground_truth["test_outputs"],
                confidence=1.0,
                ghost_delegated=True,
            ),
        )

        report = evaluate_accept_paired(
            incumbent,
            candidate,
            per_track=4,
            sub_seeds=(0, 1),
            alpha_accept=0.05,
        )
        self.assertEqual(report.split, "ACCEPT")
        self.assertEqual(report.total_tasks, 4 * len(ALL_TRACKS) * 2)
        self.assertGreater(report.net_flips, 0)
        self.assertEqual(report.n10, 0)
        self.assertLessEqual(report.mid_p, 0.05)
        self.assertTrue(report.promoted)
        self.assertEqual(set(report.per_track_flips.keys()), set(ALL_TRACKS))

        # Verify strict redaction: zero prompts, zero task_ids, zero traces in serialized dict
        rep_dict = report.to_dict()
        serialized = json.dumps(rep_dict)
        for forbidden_tok in (
            "prompt",
            "task_id",
            "task_results",
            "diagnostics",
            "ground_truth",
            "s2030",
            "2030_",
            "_2030",
        ):
            self.assertNotIn(forbidden_tok, serialized)

        # Verify ErrorBook.record_accept_report persists redacted Accept report into Ledger B
        with tempfile.TemporaryDirectory() as tmpdir:
            eb = ErrorBook(tmpdir)
            entry = eb.record_accept_report(
                generation=1,
                rung=1,
                candidate_id="cand_arc_upgrade",
                report=report,
            )
            self.assertEqual(entry.split, "ACCEPT")
            self.assertEqual(entry.n01, report.n01)
            self.assertEqual(entry.n10, report.n10)
            self.assertTrue(entry.promoted)
            self.assertEqual(ErrorBook(tmpdir).blind_entries, (entry,))

        # Verify VAULT evaluation delegates exclusively to Ring0Evaluator
        r0 = Ring0Evaluator(repo_root=WORKTREE_ROOT, per_track=2)
        verdict = StatisticalPromotionGate.evaluate_vault_via_ring0(
            r0,
            candidate_solver=candidate,
            incumbent=incumbent,
            run_pytest=False,
        )
        self.assertTrue(verdict.firewall_passed)
        self.assertTrue(verdict.zero_track_regression)
        self.assertGreater(verdict.delta, 0.0)


class TestTwoLedgerErrorBook(unittest.TestCase):
    def test_ledger_a_tabu_expiry_and_lobe_prioritization(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            eb = ErrorBook(tmpdir)

            # Record unresolved failures and a resolved failure cluster
            sig_resolved = compute_failure_signature(
                track="arc_fluid_grid",
                lobe="lobe_spatial",
                rung=1,
                diagnostic_summary="grid rotation mismatch",
            )
            eb.record_diagnostic(
                generation=1,
                split=RsiEvalSplit.SCREEN,
                track="arc_fluid_grid",
                lobe="lobe_spatial",
                rung=1,
                failure_signature=sig_resolved,
                diagnostic_summary="grid rotation mismatch",
                mutation_hash="mut_resolved",
                outcome="REGRESSION",
                tabu_ttl=3,
            )
            # Subsequent GAIN resolves sig_resolved and clears tabu for mut_resolved
            eb.record_diagnostic(
                generation=2,
                split=RsiEvalSplit.SELECT,
                track="arc_fluid_grid",
                lobe="lobe_spatial",
                rung=1,
                failure_signature=sig_resolved,
                diagnostic_summary="grid rotation mismatch",
                mutation_hash="mut_resolved",
                outcome="GAIN",
                tabu_ttl=3,
            )
            self.assertFalse(eb.is_tabu("mut_resolved", current_generation=2))

            # Unresolved regressions on formal_proof_unsat (2 distinct failures)
            eb.record_diagnostic(
                generation=2,
                split="SCREEN",
                track="formal_proof_unsat",
                lobe="lobe_formal",
                rung=2,
                diagnostic_summary="bitvec overflow counterexample",
                mutation_hash="mut_bad_formal",
                outcome="REGRESSION",
                tabu_ttl=3,
            )
            eb.record_diagnostic(
                generation=3,
                split="SCREEN",
                track="formal_proof_unsat",
                lobe="lobe_formal",
                rung=2,
                diagnostic_summary="invariant induction failure",
                mutation_hash="mut_killed_formal",
                outcome="KILLED",
                tabu_ttl=2,
            )
            # Single neutral failure on repair
            eb.record_diagnostic(
                generation=3,
                split="SELECT",
                track="multi_func_code_repair",
                lobe="lobe_code",
                rung=3,
                diagnostic_summary="off-by-one boundary",
                mutation_hash="mut_neutral_code",
                outcome="NEUTRAL",
                tabu_ttl=2,
            )

            # Tabu TTL checks for mut_bad_formal (gen=2, ttl=3 -> active at 2, 3, 4; expires at 5)
            self.assertTrue(eb.is_tabu("mut_bad_formal", current_generation=2))
            self.assertTrue(eb.is_tabu("mut_bad_formal", current_generation=3))
            self.assertTrue(eb.is_tabu("mut_bad_formal", current_generation=4))
            self.assertFalse(eb.is_tabu("mut_bad_formal", current_generation=5))

            self.assertEqual(
                eb.active_tabu_hashes(current_generation=4),
                {"mut_bad_formal", "mut_killed_formal", "mut_neutral_code"},
            )
            self.assertEqual(eb.active_tabu_hashes(current_generation=5), set())

            # Prioritization puts lobe_formal/formal_proof_unsat first and omits resolved spatial cluster
            priorities = eb.prioritize_lobes_and_tracks(top_k=4)
            self.assertEqual(len(priorities), 2)
            self.assertEqual(priorities[0]["lobe"], "lobe_formal")
            self.assertEqual(priorities[0]["track"], "formal_proof_unsat")
            self.assertEqual(priorities[0]["regression_count"], 2)
            self.assertEqual(priorities[0]["distinct_signatures"], 2)
            self.assertEqual(priorities[1]["lobe"], "lobe_code")

    def test_ledger_a_forbids_accept_and_vault_with_permission_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            eb = ErrorBook(tmpdir)
            for forbidden_split in (RsiEvalSplit.ACCEPT, RsiEvalSplit.VAULT, "ACCEPT", "vault"):
                with self.assertRaises(PermissionError):
                    eb.record_diagnostic(
                        generation=1,
                        split=forbidden_split,
                        track="arc_fluid_grid",
                        lobe="lobe_spatial",
                        rung=1,
                        diagnostic_summary="attempting leak",
                        mutation_hash="mut_leak",
                        outcome="REGRESSION",
                    )
                with self.assertRaises(PermissionError):
                    OpenDiagnosticEntry(
                        timestamp_utc="2026-12-24T00:00:00Z",
                        generation=1,
                        split=str(forbidden_split.value if isinstance(forbidden_split, RsiEvalSplit) else forbidden_split),
                        track="arc_fluid_grid",
                        lobe="lobe_spatial",
                        rung=1,
                        failure_signature="deadbeef",
                        diagnostic_summary="direct leak",
                        mutation_hash="mut_leak",
                        outcome="REGRESSION",
                    )
            self.assertEqual(len(eb.open_entries), 0)

    def test_ledger_b_anti_leakage_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            eb = ErrorBook(tmpdir)
            base_kwargs = dict(
                generation=1,
                rung=2,
                split="ACCEPT",
                candidate_id="cand_gen1_r2",
                n00=4,
                n01=6,
                n10=0,
                n11=14,
                mid_p=0.0078125,
                delta_score=0.25,
                reason_nullspace_kl=1e-7,
                mtp_kl_spike=0.003,
                promoted=True,
            )

            # Every forbidden key must raise ValueError
            for bad_key in (
                "prompt",
                "prompts",
                "task_id",
                "task_ids",
                "trace",
                "stack_trace",
                "answer",
                "ground_truth",
                "diagnostics",
                "failure_summary",
            ):
                smuggled = dict(base_kwargs)
                smuggled[bad_key] = "leaked_data"
                with self.assertRaises(ValueError, msg=f"key {bad_key} should be rejected"):
                    eb.record_blind_audit(**smuggled)

            # Non-whitelisted extra key rejected
            with self.assertRaises(ValueError):
                eb.record_blind_audit(**{**base_kwargs, "unexpected_note": "hi"})

            # Oversized string > 128 chars rejected
            with self.assertRaises(ValueError):
                eb.record_blind_audit(**{**base_kwargs, "candidate_id": "x" * (MAX_BLIND_STRING_LEN + 1)})

            # Newlines / <obs> / Traceback rejected
            for bad_str in ("cand\nline2", "cand\rline2", "cand_<obs>_leak", "Traceback (most recent)"):
                with self.assertRaises(ValueError, msg=f"bad_str {bad_str!r} should be rejected"):
                    eb.record_blind_audit(**{**base_kwargs, "candidate_id": bad_str})

            # Open splits rejected in Ledger B
            for open_split in ("SCREEN", "SELECT"):
                with self.assertRaises(ValueError):
                    eb.record_blind_audit(**{**base_kwargs, "split": open_split})

            self.assertEqual(len(eb.blind_entries), 0)

    def test_jsonl_atomic_persistence_and_read_jsonl_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            eb = ErrorBook(tmpdir)
            e_open = eb.record_diagnostic(
                generation=4,
                split=RsiEvalSplit.SCREEN,
                track="abductive_program_inversion",
                lobe="lobe_logic",
                rung=2,
                diagnostic_summary="crt modulus miss",
                mutation_hash="mh_crt_01",
                outcome="REGRESSION",
                tabu_ttl=3,
            )
            e_blind = eb.record_blind_audit(
                generation=4,
                rung=2,
                split=RsiEvalSplit.VAULT,
                candidate_id="cand_g4_r2_01",
                n00=2,
                n01=8,
                n10=1,
                n11=37,
                mid_p=0.01953125,
                delta_score=0.145833,
                reason_nullspace_kl=2.5e-7,
                mtp_kl_spike=0.004,
                promoted=True,
            )

            # Verify raw JSONL readable via armstrong.probes.read_jsonl
            raw_open = read_jsonl(eb.open_ledger_path)
            raw_blind = read_jsonl(eb.blind_ledger_path)
            self.assertEqual(len(raw_open), 1)
            self.assertEqual(len(raw_blind), 1)
            self.assertEqual(raw_open[0]["failure_signature"], e_open.failure_signature)
            self.assertEqual(raw_blind[0]["candidate_id"], e_blind.candidate_id)

            # Reload fresh ErrorBook instance and assert exact round-trip equality
            eb_reloaded = ErrorBook(tmpdir)
            self.assertEqual(eb_reloaded.open_entries, (e_open,))
            self.assertEqual(eb_reloaded.blind_entries, (e_blind,))
            self.assertTrue(eb_reloaded.is_tabu("mh_crt_01", current_generation=6))
            self.assertFalse(eb_reloaded.is_tabu("mh_crt_01", current_generation=7))

            # Tampering Ledger B JSONL on disk with smuggled prompt key must fail reload
            tampered_row = dict(raw_blind[0], prompt="smuggled vault prompt")
            eb.blind_ledger_path.write_text(json.dumps(tampered_row) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                ErrorBook(tmpdir)


class TestRing0IntegrityAndFirewallCompatibility(unittest.TestCase):
    def test_ring0_manifest_and_ring1_ast_firewall_pass(self) -> None:
        # Verify Ring-1 AST firewall across the worktree src/armstrong
        fw = audit_ring1_tree(WORKTREE_ROOT / "src" / "armstrong")
        self.assertTrue(fw.passed, msg=fw.summary())
        self.assertGreater(fw.files_scanned, 0)

        from armstrong.rsi.ring0_evaluator import RING0_PROTECTED_FILES

        # Verify against real repo manifest if present, and also round-trip a temp manifest on worktree
        repo_manifest = WORKTREE_ROOT / "artifacts" / "ring0_sha256_manifest.json"
        if repo_manifest.is_file():
            verified = verify_integrity(repo_manifest, repo_root=WORKTREE_ROOT)
            self.assertEqual(len(verified), len(RING0_PROTECTED_FILES))
        else:
            with tempfile.TemporaryDirectory() as tmpdir:
                m_path = Path(tmpdir) / "ring0_sha256_manifest.json"
                save_manifest(m_path, repo_root=WORKTREE_ROOT)
                verified = verify_integrity(m_path, repo_root=WORKTREE_ROOT)
                self.assertEqual(len(verified), len(RING0_PROTECTED_FILES))


class TestBoundedBayesianFrontierGraphV070(unittest.TestCase):
    def test_bounded_bayesian_active_pool_invariants_and_evolve_block(self) -> None:
        from armstrong.rsi.agi_gauntlet import InteractiveFrontierEnv
        from armstrong.rsi.experimental.evolve_engine import EvolveBlockParser
        from armstrong.experimental.frontier_graph import (
            FrontierGraph,
            MAX_DP_STATES_VISITED,
            MAX_SHORT_HORIZON_REM,
            MAX_STEP_DECISION_SEC,
        )

        # 1. Verify hard anti-hang caps clamp any oversized parameters
        fg_clamped = FrontierGraph(
            num_actions=24,
            max_dp_horizon=99,
            max_dp_states=999_999,
            max_step_budget_sec=10.0,
        )
        self.assertLessEqual(fg_clamped.max_dp_horizon, MAX_SHORT_HORIZON_REM)
        self.assertEqual(fg_clamped.max_dp_horizon, 4)
        self.assertLessEqual(fg_clamped.max_dp_states, MAX_DP_STATES_VISITED)
        self.assertEqual(fg_clamped.max_dp_states, 256)
        self.assertLessEqual(fg_clamped.max_step_budget_sec, MAX_STEP_DECISION_SEC)

        # Verify large action space short-horizon DP respects <=256 states and <50ms/step
        k0_big = fg_clamped.reset_episode({"state_hash": "s0", "zone": "chamber_0", "inventory_size": 0})
        k1_big, _ = fg_clamped.record_transition(
            k0_big, 0, {"state_hash": "s1", "zone": "chamber_1", "inventory_size": 1}
        )
        fg_clamped._steps_remaining = 4
        t_dec = time.perf_counter()
        chosen_big = fg_clamped.select_local_frontier_action(k1_big)
        dec_elapsed = time.perf_counter() - t_dec
        self.assertIsNotNone(chosen_big)
        self.assertLessEqual(fg_clamped.last_dp_states_visited, 256)
        self.assertLess(dec_elapsed, 0.05)

        # 2. Verify 4-tier active-pool invariants:
        #    - _last_entry_action preserved across no-ops
        #    - segment_staleness resets to 0 on new max depth
        #    - proven-active backtracker ranks strictly above 1-hit & 2-hit noops
        env_bt = InteractiveFrontierEnv(
            num_actions=7,
            step_budget=16,
            progress_actions=[0, 2, 1],
            noop_actions=[3, 4],
            trap_actions=[5, 6],
            backtrack_actions=[1],
            state_salt="v070_bounded_bayes_invariants",
        )
        g = FrontierGraph(num_actions=env_bt.num_actions)
        k0 = g.reset_episode(env_bt.reset())
        k1, kind1 = g.record_transition(k0, 0, env_bt.step(0))
        self.assertEqual(kind1, "progress")
        self.assertEqual(g._last_entry_action, 0)
        self.assertEqual(g.segment_staleness(), 0)

        k1_same, kind_noop = g.record_transition(k1, 3, env_bt.step(3))
        self.assertEqual(kind_noop, "noop")
        self.assertEqual(k1_same, k1)
        self.assertEqual(g._last_entry_action, 0)

        k0_back, kind_reg = g.record_transition(k1, 1, env_bt.step(1))
        self.assertEqual(kind_reg, "regress")
        self.assertEqual(k0_back, k0)
        k1_re, _ = g.record_transition(k0_back, 0, env_bt.step(0))
        k2, kind2 = g.record_transition(k1_re, 2, env_bt.step(2))
        self.assertEqual(kind2, "progress")
        self.assertEqual(g.segment_staleness(), 0)

        g.action_noop_states[4].update({k0, k1})
        g.action_try_count[4] = 2
        key_bt_active = g._action_curiosity_key(1, node_key=k2)
        key_1hit_noop = g._action_curiosity_key(3, node_key=k2)
        key_2hit_noop = g._action_curiosity_key(4, node_key=k2)
        self.assertGreater(key_bt_active, key_1hit_noop)
        self.assertGreater(key_1hit_noop, key_2hit_noop)

        # 3. Verify EVOLVE-BLOCK-START: frontier_curiosity_key intact for EvolveBlockParser & AST < 10k
        fg_path = WORKTREE_ROOT / "src" / "armstrong" / "experimental" / "frontier_graph.py"
        fg_src = fg_path.read_text(encoding="utf-8")
        blocks = EvolveBlockParser.parse_source(fg_src)
        self.assertIn("frontier_curiosity_key", [b.block_id for b in blocks])
        ast_nodes = sum(1 for _ in ast.walk(ast.parse(fg_src, filename=str(fg_path))))
        self.assertLess(ast_nodes, 10_000)

    def test_bounded_bayesian_frontier_graph_speed_and_open_seed_accuracy(self) -> None:
        from armstrong.rsi.agi_gauntlet import (
            CALIBRATION_VAL_SEED,
            OPEN_DEV_SEED,
            InteractiveFrontierEnv,
            _generate_env_task,
        )
        from armstrong.experimental.frontier_graph import FrontierGraph

        t0 = time.perf_counter()
        max_dp_seen = 0
        max_step_sec = 0.0
        total_envs = 0

        def _eval_split(seed: int, sub_seed: int, count: int) -> float:
            nonlocal max_dp_seen, max_step_sec, total_envs
            passed = 0
            for idx in range(count):
                task = _generate_env_task(seed, sub_seed, idx)
                env = InteractiveFrontierEnv.from_spec(task._ground_truth["env_spec"])
                g = FrontierGraph(num_actions=env.num_actions)
                res = g.solve_interactive_env(env)
                total_envs += 1
                max_dp_seen = max(max_dp_seen, g.max_dp_states_visited)
                max_step_sec = max(max_step_sec, g.max_decision_elapsed_sec)
                if res.goal_reached:
                    passed += 1
            return passed / float(count)

        dev_2027_12 = _eval_split(OPEN_DEV_SEED, 0, 12)
        dev_2027_24 = _eval_split(OPEN_DEV_SEED, 0, 24)
        cal_2028_12 = _eval_split(CALIBRATION_VAL_SEED, 0, 12)
        cal_2028_24 = _eval_split(CALIBRATION_VAL_SEED, 0, 24)
        multi_2027 = [_eval_split(OPEN_DEV_SEED, ss, 12) for ss in (0, 1, 2)]
        elapsed = time.perf_counter() - t0

        # Strictly improves over 0.750 incumbent on seed=2027 (per_track=12) with 0 regressions on 2028
        self.assertGreater(dev_2027_12, 0.75)
        self.assertGreaterEqual(dev_2027_24, 0.833)
        self.assertGreaterEqual(sum(multi_2027) / len(multi_2027), 0.86)
        self.assertGreaterEqual(cal_2028_12, 1.0)
        self.assertGreaterEqual(cal_2028_24, 0.916)

        # Anti-hang guarantees: >= 50 envs solved in < 2.0s, <= 256 DP states, < 50 ms per step
        self.assertGreaterEqual(total_envs, 50)
        self.assertLess(elapsed, 2.0)
        self.assertLessEqual(max_dp_seen, 256)
        self.assertLess(max_step_sec, 0.05)


class TestInductiveVennAbersAndHolisticCalibrationV070(unittest.TestCase):
    def test_ivap_exact_gcm_against_bruteforce_pava_and_speed(self) -> None:
        import random
        from armstrong.experimental.venn_abers_calibration import (
            InductiveVennAbersCalibrator,
            VennAbersPrediction,
        )

        def _pava_exact(pairs: List[Tuple[float, int]]) -> Dict[float, float]:
            by_s: Dict[float, Tuple[float, float]] = {}
            for s, y in pairs:
                w, ys = by_s.get(s, (0.0, 0.0))
                by_s[s] = (w + 1.0, ys + float(y))
            blocks: List[List[object]] = []
            for s, (w, ys) in sorted(by_s.items()):
                blocks.append([ys, w, [s]])
                while len(blocks) >= 2 and (
                    float(blocks[-2][0]) / float(blocks[-2][1])
                ) > (float(blocks[-1][0]) / float(blocks[-1][1])):
                    b2 = blocks.pop()
                    blocks[-1][0] = float(blocks[-1][0]) + float(b2[0])
                    blocks[-1][1] = float(blocks[-1][1]) + float(b2[1])
                    blocks[-1][2].extend(b2[2])  # type: ignore[union-attr]
            out: Dict[float, float] = {}
            for ys, w, ss in blocks:
                val = float(ys) / float(w)
                for s in ss:  # type: ignore[union-attr]
                    out[float(s)] = val
            return out

        rng = random.Random(202702)
        for trial in range(60):
            n = rng.randint(1, 22)
            scores = [round(rng.uniform(-2.0, 2.0), 1) for _ in range(n)]
            if trial == 0:
                labels = [0] * n
            elif trial == 1:
                labels = [1] * n
            else:
                labels = [rng.randint(0, 1) for _ in range(n)]

            ivap = InductiveVennAbersCalibrator(merge_mode="log_minimax", eps=1e-6).fit(
                scores, labels
            )
            queries = sorted(set(scores) | {-4.0, -0.05, 0.05, 4.0})
            prev_p = -1.0
            for q in queries:
                pred = ivap.predict(q)
                self.assertIsInstance(pred, VennAbersPrediction)
                p_cal, p0, p1, width = pred
                ref0 = _pava_exact(list(zip(scores, labels)) + [(q, 0)])[q]
                ref1 = _pava_exact(list(zip(scores, labels)) + [(q, 1)])[q]
                self.assertAlmostEqual(p0, ref0, places=5)
                self.assertAlmostEqual(p1, ref1, places=5)
                expected_merge = max(1e-6, min(1.0 - 1e-6, p1 / (1.0 - p0 + p1)))
                self.assertAlmostEqual(p_cal, expected_merge, places=5)
                self.assertAlmostEqual(width, max(0.0, p1 - p0), places=5)
                self.assertGreaterEqual(p_cal + 1e-6, prev_p)
                prev_p = p_cal

                pred_b = ivap.predict(q, merge_mode="brier")
                self.assertGreaterEqual(pred_b.p_cal, 1e-6)
                self.assertLessEqual(pred_b.p_cal, 1.0 - 1e-6)

        # Verify fit_summary matches expanded binary fit identically
        summary = [(-2.0, 1.0, 9.0), (0.5, 6.0, 4.0), (3.0, 19.0, 1.0)]
        exp_scores: List[float] = []
        exp_labels: List[int] = []
        for s, pos, neg in summary:
            exp_scores.extend([s] * int(pos + neg))
            exp_labels.extend([1] * int(pos) + [0] * int(neg))
        ivap_sum = InductiveVennAbersCalibrator().fit_summary(summary)
        ivap_exp = InductiveVennAbersCalibrator().fit(exp_scores, exp_labels)
        for q in (-3.0, -2.0, -0.5, 0.5, 1.5, 3.0, 5.0):
            self.assertEqual(ivap_sum.predict(q), ivap_exp.predict(q))

        # O(k log k) speed check on k=5000 unique scores + O(log k) bisect queries
        big_scores = [rng.uniform(-5.0, 5.0) for _ in range(5000)]
        big_labels = [1 if (s + rng.gauss(0.0, 1.0)) > 0.0 else 0 for s in big_scores]
        t0 = time.perf_counter()
        big_ivap = InductiveVennAbersCalibrator().fit(big_scores, big_labels)
        fit_sec = time.perf_counter() - t0
        t1 = time.perf_counter()
        probs = big_ivap.predict_proba(sorted(big_scores[:1000]))
        pred_sec = time.perf_counter() - t1
        self.assertLess(fit_sec, 0.5)
        self.assertLess(pred_sec, 0.1)
        self.assertTrue(all(probs[i] <= probs[i + 1] + 1e-6 for i in range(len(probs) - 1)))

    def test_holistic_trajectory_calibrator_signals_fit_and_posthoc_invariance(self) -> None:
        from types import SimpleNamespace
        from armstrong.rsi.agi_gauntlet import SolverResponse
        from armstrong.experimental.venn_abers_calibration import (
            HolisticTrajectoryCalibrator,
            extract_trajectory_features,
        )

        cal = HolisticTrajectoryCalibrator()

        # 1. Verified deterministic response -> high calibrated confidence [0.985, 0.995]
        resp_verified = SolverResponse(
            answer={"status": "UNSAT"},
            confidence=0.96,
            abstained=False,
            used_tools=["z3_houdini"],
            ghost_delegated=True,
            action_history=[1, 2, 3],
            metadata={"verified": True},
        )
        cal_ver = cal.calibrate_response(resp_verified)
        self.assertEqual(cal_ver.answer, resp_verified.answer)
        self.assertEqual(cal_ver.abstained, resp_verified.abstained)
        self.assertEqual(cal_ver.action_history, resp_verified.action_history)
        self.assertGreaterEqual(cal_ver.confidence, 0.985)
        self.assertLessEqual(cal_ver.confidence, 0.995)
        self.assertTrue(cal_ver.metadata["venn_abers_calibrated"])
        self.assertIn("venn_abers_width", cal_ver.metadata)

        # 2. Partial-consensus fit -> strictly lower than verified & wider IVAP interval
        resp_partial = SolverResponse(
            answer=[[[1, 0], [0, 1]]],
            confidence=0.9591,
            abstained=False,
            used_tools=["grid_rule_symmetry_ttt"],
            ghost_delegated=True,
            metadata={"loo_exact_rate": 1.0, "agreement_ratio": 0.9091},
        )
        cal_part = cal.calibrate_response(resp_partial)
        self.assertEqual(cal_part.answer, resp_partial.answer)
        self.assertLess(cal_part.confidence, cal_ver.confidence)
        self.assertGreater(cal_part.metadata["venn_abers_width"], cal_ver.metadata["venn_abers_width"])

        # 3. Budget-exhausted / failed execution (duck-typed response) -> conservative < 0.05
        duck_fail = SimpleNamespace(
            answer=[0, 1, 2],
            confidence=0.34,
            abstained=False,
            used_tools=["frontier_graph_moore_bfs"],
            ghost_delegated=True,
            metadata={"states_discovered": 4, "goal_reached": False},
        )
        cal_fail = cal.calibrate_response(duck_fail)
        self.assertEqual(cal_fail.answer, [0, 1, 2])
        self.assertFalse(cal_fail.abstained)
        self.assertLess(cal_fail.confidence, 0.05)

        # 4. Non-response raw return types pass through wrap_solver_hook untouched
        wrapped_raw = cal.wrap_solver_hook(lambda x: {"raw": x})
        self.assertEqual(wrapped_raw(42), {"raw": 42})

        # 5. Supervised .fit() refits logistic weights + internal IVAP cleanly
        feats = [
            extract_trajectory_features(resp_verified),
            extract_trajectory_features(resp_verified),
            extract_trajectory_features(resp_verified),
            extract_trajectory_features(duck_fail),
            extract_trajectory_features(duck_fail),
            extract_trajectory_features(duck_fail),
        ]
        fitted = HolisticTrajectoryCalibrator().fit(feats, [1, 1, 1, 0, 0, 0])
        self.assertGreater(
            fitted.calibrate_features(feats[0]).p_cal,
            fitted.calibrate_features(feats[-1]).p_cal,
        )

    def test_orchestrator_venn_abers_calibration_improves_ece_and_brier_on_2027_and_2028(self) -> None:
        from armstrong.rsi.agi_gauntlet import (
            CALIBRATION_VAL_SEED,
            OPEN_DEV_SEED,
            ArmstrongGauntletSolver,
            SolverResponse,
            evaluate_gauntlet,
        )
        from armstrong.runtime.orchestrator import build_omega_solver_hooks

        solver_raw = ArmstrongGauntletSolver(
            **build_omega_solver_hooks(
                response_cls=SolverResponse,
                enable_venn_abers_calibration=False,
            )
        )
        solver_cal = ArmstrongGauntletSolver(
            **build_omega_solver_hooks(
                response_cls=SolverResponse,
                enable_venn_abers_calibration=True,
            )
        )

        for seed in (OPEN_DEV_SEED, CALIBRATION_VAL_SEED):
            rep_raw = evaluate_gauntlet(solver_raw, seed=seed, per_track=12)
            rep_cal = evaluate_gauntlet(solver_cal, seed=seed, per_track=12)

            # Zero accuracy or track regressions
            self.assertAlmostEqual(rep_cal.composite_score, rep_raw.composite_score, places=6)
            for track_name, raw_acc in rep_raw.track_scores.items():
                self.assertGreaterEqual(
                    rep_cal.track_scores[track_name],
                    raw_acc - 1e-9,
                    msg=f"Regression on seed={seed} track={track_name}",
                )

            # Sharp ECE reduction (< 0.012) and strict Brier improvement
            self.assertLess(rep_cal.ece, 0.012, msg=f"seed={seed} ece={rep_cal.ece}")
            self.assertLess(rep_cal.ece, rep_raw.ece, msg=f"seed={seed} did not improve ECE")
            self.assertLess(rep_cal.brier, rep_raw.brier, msg=f"seed={seed} did not improve Brier")

    def test_venn_abers_module_ast_budget_and_ring0_firewall(self) -> None:
        va_file = WORKTREE_ROOT / "src" / "armstrong" / "experimental" / "venn_abers_calibration.py"
        self.assertTrue(va_file.is_file())
        ast_nodes = sum(1 for _ in ast.walk(ast.parse(va_file.read_text(encoding="utf-8"), filename=str(va_file))))
        self.assertLess(ast_nodes, 6_000)

        fw = audit_ring1_tree(WORKTREE_ROOT / "src" / "armstrong")
        self.assertTrue(fw.passed, msg=fw.summary())


# ============================================================================
# Part 6: RAZOR Consensus-Residual Salience, Adaptive Ridge & Lobe-Rung Crossover
# ============================================================================


class TestRazorSalienceAdaptiveRidgeAndCrossover(unittest.TestCase):
    def test_razor_consensus_salience_seed_hygiene_and_dual_architecture(self) -> None:
        from armstrong.experimental.matryoshka_slicing import compute_razor_consensus_salience

        syn_sub = rm__make_synthetic_substrate(num_layers=2, num_experts=12, hidden_size=32, moe_inter=16, top_k=4)
        hf_sub = rm__make_hf_qwen35_substrate(num_layers=2, num_experts=12, hidden_size=48, moe_inter=24, top_k=4)
        mask, _ = rm__make_laminar_mask(num_layers=2, num_experts=12, active_count=8)
        batches = _make_batches(vocab_size=64, num_batches=3, seq_len=12, seed=1969)

        # Reject eval seeds >= 2027 and invalid seeds
        for bad_seed in (2027, 2028, 2030, -1):
            with self.assertRaises(ValueError):
                compute_razor_consensus_salience(syn_sub, batches, laminar_mask=mask, calibration_seed=bad_seed)

        for label, sub in (("synthetic_modulelist", syn_sub), ("hf_qwen35_3d_fused", hf_sub)):
            with self.subTest(arch=label):
                rng_before = torch.get_rng_state().clone()
                sal = compute_razor_consensus_salience(
                    sub, batches, laminar_mask=mask, calibration_seed=1969, max_calibration_tokens=64
                )
                self.assertTrue(torch.equal(rng_before, torch.get_rng_state()))
                self.assertEqual(set(sal.keys()), {0, 1})
                for l_idx in (0, 1):
                    scores = sal[l_idx]
                    self.assertEqual(len(scores), 12)
                    self.assertTrue(all(math.isfinite(v) and v >= 0.0 for v in scores))
                    # Inactive experts must have 0.0 salience
                    for inactive_e in range(8, 12):
                        self.assertEqual(scores[inactive_e], 0.0)
                    # Active experts have non-trivial salience signal
                    self.assertGreater(sum(scores[:8]), 0.0)

    def test_razor_penalizes_redundant_clones_and_improves_fast_slice_kl(self) -> None:
        from armstrong.experimental.matryoshka_slicing import compute_razor_consensus_salience
        from armstrong.cortex.ridge_compensation import _compute_kl_divergence, _run_model_forward

        sub = rm__make_hf_qwen35_substrate(num_layers=2, num_experts=12, hidden_size=48, moe_inter=24, top_k=4, seed=1969)
        mask, _ = rm__make_laminar_mask(num_layers=2, num_experts=12, active_count=10)
        cal_batches = _make_batches(vocab_size=64, num_batches=4, seq_len=16, seed=1969)
        eval_batches = _make_batches(vocab_size=64, num_batches=3, seq_len=16, seed=2027)

        # Construct realistic heterogeneous/redundant expert pool:
        # Experts 2,3,4,5 are near-redundant weak clones (high CHAP ID priority but low residual uniqueness),
        # while experts 6,7,8,9 are high-residual orthogonal specialists (low CHAP ID priority).
        with torch.no_grad():
            for _l, mlp, gate in sub.discover_moe_blocks():
                base_gu = mlp.experts.gate_up_proj[2].clone() * 0.25
                base_dn = mlp.experts.down_proj[2].clone() * 0.25
                base_gw = gate.weight[2].clone() * 0.4
                for clone_e in (2, 3, 4, 5):
                    mlp.experts.gate_up_proj[clone_e].copy_(base_gu)
                    mlp.experts.down_proj[clone_e].copy_(base_dn)
                    gate.weight[clone_e].copy_(base_gw)
                for spec_e in (6, 7, 8, 9):
                    mlp.experts.down_proj[spec_e].mul_(3.0)
                    gate.weight[spec_e].mul_(2.5)

        sal = compute_razor_consensus_salience(sub, cal_batches, laminar_mask=mask, calibration_seed=1969)
        for l_idx in (0, 1):
            mean_clone = sum(sal[l_idx][e] for e in (2, 3, 4, 5)) / 4.0
            mean_spec = sum(sal[l_idx][e] for e in (6, 7, 8, 9)) / 4.0
            self.assertGreater(mean_spec, mean_clone * 2.0)

        # Verify build_nested_order(salience_override=...) preserves Tier-0 locks and prioritizes RAZOR specialists
        nested_razor, locked_razor = build_nested_order(mask, salience_override=sal)
        for l_idx in (0, 1):
            self.assertEqual(set(locked_razor[l_idx]), {0, 1})
            self.assertEqual(nested_razor[l_idx][:2], locked_razor[l_idx])
            # Top non-locked prefix slots must select the high-residual specialists (6..9), not redundant clones (2..5)
            top_non_locked = set(nested_razor[l_idx][2:6])
            self.assertEqual(top_non_locked, {6, 7, 8, 9})

        # Verify MatryoshkaSliceRuntime.from_substrate_razor beats naive CHAP ordering on SLICE_FAST_9P5B KL
        rt_chap = MatryoshkaSliceRuntime(mask, top_k=4, min_experts_per_layer=4)
        rt_razor = MatryoshkaSliceRuntime.from_substrate_razor(
            sub, mask, cal_batches, top_k=4, min_experts_per_layer=4, calibration_seed=1969
        )
        with torch.no_grad():
            rt_chap.attach(sub)
            rt_chap.set_slice(MatryoshkaSliceTier.SLICE_FULL_22P9B)
            ref_logits = [_run_model_forward(sub.model, x)[0].detach() for x in eval_batches]
            rt_chap.set_slice(MatryoshkaSliceTier.SLICE_FAST_9P5B)
            chap_fast = [_run_model_forward(sub.model, x)[0].detach() for x in eval_batches]
            rt_chap.detach()

            rt_razor.attach(sub)
            rt_razor.set_slice(MatryoshkaSliceTier.SLICE_FAST_9P5B)
            razor_fast = [_run_model_forward(sub.model, x)[0].detach() for x in eval_batches]
            rt_razor.detach()

        kl_chap = sum(_compute_kl_divergence(r, c) for r, c in zip(ref_logits, chap_fast)) / len(eval_batches)
        kl_razor = sum(_compute_kl_divergence(r, c) for r, c in zip(ref_logits, razor_fast)) / len(eval_batches)
        self.assertLess(kl_razor, kl_chap)

    def test_adaptive_ridge_condition_aware_damping_anisotropic_and_singular(self) -> None:
        gen = torch.Generator().manual_seed(1969)
        # Poorly conditioned anisotropic Z (100x scale spread across channels) + noisy target
        scales = torch.logspace(-2.0, 2.0, steps=16, dtype=torch.float32)
        Z_train = torch.randn((96, 16), generator=gen, dtype=torch.float32) * scales
        Z_val = torch.randn((96, 16), generator=gen, dtype=torch.float32) * scales
        W_true = torch.randn((16, 16), generator=gen, dtype=torch.float32) * 0.15
        dY_train = Z_train @ W_true.T + torch.randn((96, 16), generator=gen, dtype=torch.float32) * 0.25
        dY_val = Z_val @ W_true.T

        dw_adapt, st_adapt = solve_ridge_delta_down_proj(
            Z_train,
            dY_train,
            ridge_lambda=1e-2,
            condition_aware_damping=True,
            return_stats=True,
        )
        dw_fixed, st_fixed = solve_ridge_delta_down_proj(
            Z_train,
            dY_train,
            ridge_lambda=1e-2,
            condition_aware_damping=False,
            return_stats=True,
        )
        self.assertTrue(torch.isfinite(dw_adapt).all())
        self.assertEqual(st_adapt["solver_used"], "cholesky_fp64")
        self.assertGreater(st_adapt["diag_anisotropy"], 2.0)
        self.assertGreater(st_adapt["condition_damping_scale"], 1.0)
        self.assertEqual(st_fixed["condition_damping_scale"], 1.0)
        self.assertGreater(st_adapt["lambda_eff"], st_fixed["lambda_eff"])

        # Singular rank-1 + dead channels remain finite with 0 NaN/Inf
        z_sing = torch.randn((32, 1), generator=gen, dtype=torch.float32).repeat(1, 8)
        z_sing[:, -2:] = 0.0
        dy_sing = torch.randn((32, 8), generator=gen, dtype=torch.float32)
        dw_sing = solve_ridge_delta_down_proj(z_sing, dy_sing, ridge_lambda=0.0, condition_aware_damping=True)
        self.assertTrue(torch.isfinite(dw_sing).all())

    def test_adaptive_lobe_rung_crossover_operator_and_engine_wiring(self) -> None:
        import random
        from armstrong.rsi.experimental.meta_ignition import (
            ALL_FOUR_RUNGS,
            META_IGNITION_OPERATORS,
            MetaGenomeAggregateEval,
            MetaRsiGenome,
            MetaRsiIgnitionEngine,
        )

        self.assertIn("adaptive_lobe_rung_crossover", META_IGNITION_OPERATORS)

        # Parent A: high Rung-1 & Rung-2 hit rate and wide tau_matrix / tau_core spread
        p_a = MetaRsiGenome(
            genome_id="elite_a",
            ridge_lambda=0.005,
            ridge_trust_region_ratio=0.55,
            trn_beta_core=1.15,
            tau_matrix=1.50,
            tau_core=0.65,
            rung_weights=(0.40, 0.30, 0.15, 0.15),
        )
        # Parent B: low Rung-1 & Rung-2 hit rate and narrow spread
        p_b = MetaRsiGenome(
            genome_id="elite_b",
            ridge_lambda=0.080,
            ridge_trust_region_ratio=0.20,
            trn_beta_core=0.60,
            tau_matrix=1.08,
            tau_core=0.92,
            rung_weights=(0.15, 0.15, 0.35, 0.35),
        )
        hr_a = {ALL_FOUR_RUNGS[0].value: 0.95, ALL_FOUR_RUNGS[1].value: 0.90, ALL_FOUR_RUNGS[2].value: 0.40, ALL_FOUR_RUNGS[3].value: 0.40}
        hr_b = {ALL_FOUR_RUNGS[0].value: 0.10, ALL_FOUR_RUNGS[1].value: 0.10, ALL_FOUR_RUNGS[2].value: 0.85, ALL_FOUR_RUNGS[3].value: 0.85}

        c1 = p_a.adaptive_lobe_rung_crossover(
            p_b, random.Random(123), generation=3,
            self_rung_hit_rates=hr_a, other_rung_hit_rates=hr_b, self_hit_rate=0.85, other_hit_rate=0.30,
        )
        c2 = p_a.adaptive_lobe_rung_crossover(
            p_b, random.Random(123), generation=3,
            self_rung_hit_rates=hr_a, other_rung_hit_rates=hr_b, self_hit_rate=0.85, other_hit_rate=0.30,
        )
        self.assertEqual(c1.to_dict(), c2.to_dict())
        self.assertEqual(c1.operator_origin, "adaptive_lobe_rung_crossover")
        self.assertAlmostEqual(sum(c1.rung_weights), 1.0, places=5)
        # TRN & Ridge params pulled strictly closer to higher-hit-rate / wider-spread Parent A
        self.assertGreater(c1.trn_beta_core, 0.5 * (p_a.trn_beta_core + p_b.trn_beta_core))
        self.assertGreater(c1.tau_matrix / c1.tau_core, 1.4)
        self.assertLess(c1.ridge_lambda, 0.025)

        # Verify MetaRsiIgnitionEngine uses adaptive_lobe_rung_crossover cleanly with >=2 elites
        eng = MetaRsiIgnitionEngine(workers=1, seeds_per_eval=1, num_layers=2, num_experts=16)
        eval_a = MetaGenomeAggregateEval(
            genome=p_a, seeds=[3001], n_seeds=1,
            slope_stats={"mean": 0.05}, gen0_score_stats={"mean": 0.45}, gen5_score_stats={"mean": 0.70},
            proposal_hit_rate_stats={"mean": 0.85}, screen_pass_rate_stats={"mean": 0.5},
            aggregated_n01=12, aggregated_n10=0, aggregated_net_flips=12, aggregated_accept_mid_p=0.001,
            max_reason_nullspace_kl=0.0, max_off_lobe_delta=0.0, max_mtp_kl_spike=0.0,
            all_airgap_verified=True, total_airgap_blocked_attempts=0,
            per_seed_summaries=[{"rungs_attempted": [r.value for r in ALL_FOUR_RUNGS], "rungs_promoted": [r.value for r in ALL_FOUR_RUNGS]}],
        )
        eval_b = MetaGenomeAggregateEval(
            genome=p_b, seeds=[3001], n_seeds=1,
            slope_stats={"mean": 0.02}, gen0_score_stats={"mean": 0.45}, gen5_score_stats={"mean": 0.55},
            proposal_hit_rate_stats={"mean": 0.40}, screen_pass_rate_stats={"mean": 0.5},
            aggregated_n01=5, aggregated_n10=0, aggregated_net_flips=5, aggregated_accept_mid_p=0.03,
            max_reason_nullspace_kl=0.0, max_off_lobe_delta=0.0, max_mtp_kl_spike=0.0,
            all_airgap_verified=True, total_airgap_blocked_attempts=0,
            per_seed_summaries=[{"rungs_attempted": [r.value for r in ALL_FOUR_RUNGS], "rungs_promoted": [ALL_FOUR_RUNGS[2].value]}],
        )
        eng.elite_archive = [eval_a, eval_b]
        eng.bandit.select_operator = lambda mode="hybrid": "adaptive_lobe_rung_crossover"  # type: ignore[method-assign]
        child, op_name = eng.propose_candidate()
        self.assertEqual(op_name, "adaptive_lobe_rung_crossover")
        self.assertEqual(child.operator_origin, "adaptive_lobe_rung_crossover")
        self.assertEqual(child.parent_id, "elite_a+elite_b")


class TestWave4RedTeamRegressionsV070(unittest.TestCase):
    def test_ridge_matryoshka_connectome_venn_abers_errorbook_gate_hardening(self) -> None:
        from types import SimpleNamespace
        from armstrong.experimental.venn_abers_calibration import (
            HolisticTrajectoryCalibrator,
            InductiveVennAbersCalibrator,
        )

        # 1. Ridge: reject NaN/Inf/negative hyperparams, prevent FP16 Inf cast, fix H==I 3D layout
        for bad in (float("nan"), float("inf"), -1e-4):
            with self.assertRaises(ValueError):
                RidgeCompensationConfig(ridge_lambda=bad)
            with self.assertRaises(ValueError):
                RidgeCompensationConfig(trust_region_ratio=bad)
            with self.assertRaises(ValueError):
                solve_ridge_delta_down_proj(torch.ones((4, 4)), torch.ones((4, 4)), ridge_lambda=bad)

        dw_fp16 = solve_ridge_delta_down_proj(
            torch.eye(4, dtype=torch.float16) * 1e-2,
            torch.ones((4, 4), dtype=torch.float16) * 1e3,
            ridge_lambda=0.0,
            trust_region_ratio=None,
            base_weight_norm=None,
        )
        self.assertTrue(torch.isfinite(dw_fp16).all())

        mod_std = torch.nn.Module()
        mod_std.down_proj = torch.nn.Parameter(torch.zeros((4, 24, 24)))
        mod_std.gate_up_proj = torch.nn.Parameter(torch.zeros((4, 48, 24)))
        self.assertFalse(_resolve_3d_down_proj_tensor(mod_std)[1])

        mod_tr = torch.nn.Module()
        mod_tr.down_proj = torch.nn.Parameter(torch.zeros((4, 24, 24)))
        mod_tr.gate_up_proj = torch.nn.Parameter(torch.zeros((4, 24, 48)))
        self.assertTrue(_resolve_3d_down_proj_tensor(mod_tr)[1])

        # 2. Matryoshka: distinct tiny custom fractions, empty active mask NaN-free, wider num_e pad
        mask, lobe_map = rm__make_laminar_mask(num_layers=1, num_experts=8, active_count=6)
        rt = MatryoshkaSliceRuntime(mask, lobe_map=lobe_map, top_k=2, min_experts_per_layer=2)
        s1 = rt.set_slice(1e-5)
        s2 = rt.set_slice(2e-5)
        self.assertAlmostEqual(s1.retention_fraction, 1e-5, places=9)
        self.assertAlmostEqual(s2.retention_fraction, 2e-5, places=9)

        empty_mask = BrodmannLaminarMask(
            "empty",
            1,
            8,
            {
                0: LayerMaskSpec(
                    layer_idx=0, active_experts=[], super_experts=[], outlier_experts=[],
                    ghost_fact_experts=[], ghost_calc_experts=[], ghost_dormant_experts=list(range(8)),
                    chap_scores=[0.0] * 8,
                )
            },
        )
        rt_empty = MatryoshkaSliceRuntime(empty_mask, top_k=2, min_experts_per_layer=2)
        rlg, rw, _ = rt_empty._compute_masked_routing(0, torch.randn((3, 8)), 2)
        self.assertTrue(torch.isfinite(rlg).all())
        self.assertTrue(torch.isfinite(rw).all())

        rlg_wide, rw_wide, _ = rt._compute_masked_routing(0, torch.randn((3, 12)), 2)
        self.assertFalse(torch.isnan(rlg_wide).any())
        self.assertTrue(torch.isfinite(rw_wide).all())

        # 3. Connectome 3D & TRN: reject NaN/Inf/negative config, clamp extreme finite tau/beta, sanitize affinities
        for bad_kw in (
            dict(tau_matrix=float("inf")),
            dict(tau_core=float("nan")),
            dict(beta_trn_core=-0.5),
            dict(beta_trn_core=float("inf")),
            dict(diffuse_gain=float("nan")),
        ):
            with self.assertRaises(ValueError):
                ThalamicGainConfig(**bad_kw)  # type: ignore[arg-type]

        aff_bad = torch.full((1, 8, 4), float("nan"))
        aff_bad[0, :, 0] = float("inf")
        topo_san = Connectome3DTopology.from_laminar_mask(mask, probe_affinities=aff_bad, seed=1969)
        ctrl_ext = ThalamicReticularController(
            topo_san,
            config=ThalamicGainConfig(tau_core=1e-30, tau_matrix=1e12, beta_trn_core=1e30),
            mode=ThalamicGainMode.CORE_AUDITOR,
        )
        mod_ext = ctrl_ext.modulate_layer_logits(0, torch.randn((3, 8)) * 1e3)
        self.assertFalse(torch.isnan(mod_ext).any())
        self.assertFalse(torch.isposinf(mod_ext).any())

        # 4. StatisticalPromotionGate rejects NaN/Inf thresholds
        for bad_gate in (
            dict(max_nullspace_kl=float("nan")),
            dict(max_mtp_kl_spike=float("inf")),
            dict(alpha_accept=float("nan")),
        ):
            with self.assertRaises(ValueError):
                StatisticalPromotionGate(**bad_gate)  # type: ignore[arg-type]

        # 5. ErrorBook malformed JSONL reload resilience & additional smuggling checks
        with tempfile.TemporaryDirectory() as td:
            eb = ErrorBook(td)
            eb.record_diagnostic(
                generation=0, split="SCREEN", track="arc_fluid_grid", lobe="SPATIAL_GRID",
                rung=1, diagnostic_summary="ok", mutation_hash="h0", outcome="REGRESSION",
            )
            for bad_raw in ([], "str", 123, None, {}, {"generation": True}):
                with self.assertRaises(ValueError):
                    OpenDiagnosticEntry.from_dict(bad_raw)  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    BlindAuditEntry.from_dict(bad_raw)  # type: ignore[arg-type]
            eb.open_ledger_path.write_text("[1, 2, 3]\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                eb.reload()
            self.assertEqual(len(eb.open_entries), 1)
            for smuggle in ('File "secret.py", line 1', "prompt: leak", "task_id=1", "cand\x85x", "cand\x00x"):
                with self.assertRaises(ValueError):
                    eb.record_blind_audit(
                        generation=0, rung=1, split="ACCEPT", candidate_id=smuggle,
                        n00=1, n01=5, n10=0, n11=5, mid_p=0.015625, delta_score=0.2,
                        reason_nullspace_kl=0.0, mtp_kl_spike=0.0, promoted=True,
                    )

        # 6. InductiveVennAbersCalibrator & HolisticTrajectoryCalibrator NaN/Inf defense
        for bad_s in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                InductiveVennAbersCalibrator().fit([0.1, bad_s], [0, 1])
            with self.assertRaises(ValueError):
                InductiveVennAbersCalibrator().fit_summary([(0.5, bad_s, 1.0)])

        ivap = InductiveVennAbersCalibrator().fit([0.1, 0.5, 0.9], [1, 1, 1])
        nan_pred = ivap.predict(float("nan"))
        self.assertEqual((nan_pred.p0, nan_pred.p1), (0.0, 1.0))
        self.assertAlmostEqual(nan_pred.p_cal, 0.5, places=5)
        for q in (float("-inf"), float("inf")):
            qp = ivap.predict(q)
            self.assertTrue(0.0 <= qp.p_cal <= 1.0)

        cal = HolisticTrajectoryCalibrator()
        r_nan = cal.calibrate_response(
            SimpleNamespace(answer=42, confidence=float("nan"), abstained=False, used_tools=[], metadata={})
        )
        self.assertTrue(math.isfinite(r_nan.confidence) and 0.0 <= r_nan.confidence <= 1.0)
        self.assertEqual(r_nan.answer, 42)


if __name__ == "__main__":
    unittest.main()
