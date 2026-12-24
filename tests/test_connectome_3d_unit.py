from __future__ import annotations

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
from armstrong.cortex.connectome_3d import (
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


def _make_synthetic_substrate(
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


def _make_hf_qwen35_substrate(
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


def _make_laminar_mask(num_layers: int = 4, num_experts: int = 16) -> BrodmannLaminarMask:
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
        mask = _make_laminar_mask(num_layers=4, num_experts=16)
        sub = _make_synthetic_substrate(num_layers=4, num_experts=16, seed=1969)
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
        mask = _make_laminar_mask(num_layers=2, num_experts=16)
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
        sub = _make_synthetic_substrate(num_layers=4, num_experts=16, seed=1969)
        mask = _make_laminar_mask(num_layers=4, num_experts=16)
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
        mask = _make_laminar_mask(num_layers=2, num_experts=16)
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
            ("synthetic", _make_synthetic_substrate),
            ("hf_qwen35", _make_hf_qwen35_substrate),
        ):
            with self.subTest(substrate=builder_name):
                sub = builder(num_layers=4, num_experts=16, seed=1969)
                mask = _make_laminar_mask(num_layers=4, num_experts=16)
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
        mask = _make_laminar_mask(num_layers=8, num_experts=16)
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
        sub = _make_synthetic_substrate(num_layers=4, num_experts=16, seed=1969)
        mask = _make_laminar_mask(num_layers=4, num_experts=16)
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
        mask = _make_laminar_mask(num_layers=4, num_experts=16)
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
        sub = _make_synthetic_substrate(num_layers=4, num_experts=16, top_k=4, seed=1969)
        self._assert_drift_invariants(sub, "SyntheticQwen36MoE")

    def test_cross_lobe_drift_hf_qwen35_moe_3d_fused(self) -> None:
        for top_k in (4, 8):
            with self.subTest(top_k=top_k):
                sub = _make_hf_qwen35_substrate(num_layers=4, num_experts=16, top_k=top_k, seed=1969)
                self._assert_drift_invariants(sub, f"HF_Qwen3_5MoeForCausalLM(top_k={top_k})")


class TestRing0AstFirewallCompliance(unittest.TestCase):
    def test_connectome_3d_passes_ring0_ast_firewall_and_node_budget(self) -> None:
        src_root = Path(__file__).resolve().parents[1] / "src" / "armstrong"
        connectome_file = src_root / "cortex" / "connectome_3d.py"
        self.assertTrue(connectome_file.exists())

        tree = ast.parse(connectome_file.read_text(encoding="utf-8"), filename=str(connectome_file))
        ast_nodes = sum(1 for _ in ast.walk(tree))
        self.assertLess(ast_nodes, 10_000)

        report = audit_ring1_tree(src_root)
        self.assertTrue(
            report.passed,
            msg=f"Ring-0 AST firewall violations: {report.violations}",
        )


if __name__ == "__main__":
    unittest.main()
