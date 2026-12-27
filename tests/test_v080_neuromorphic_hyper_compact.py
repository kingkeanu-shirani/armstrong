"""Tests for Project Armstrong v0.8.0-neuromorphic-hyper-compact."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import torch
import torch.nn as nn

from armstrong.cerebellum.mcp_hot_registry import McpHotToolRegistry
from armstrong.cerebellum.skill_compiler import CerebellarSkillCompiler
from armstrong.cortex.chap_surgery import BrodmannLaminarMask, LayerMaskSpec
from armstrong.cortex.compression_resilience import (
    BitPackedSafetensorsCodec,
    GdnRecurrentStateGuard,
    HybridMoeMixedPrecisionCompressor,
    capture_pre_compression_reference,
    heal_compressed_moe_and_mtp,
    pack_2bit_4per_byte,
    pack_4bit_2per_byte,
    pack_ternary_5per_byte,
    quantize_tensor_lowbit,
    unpack_2bit_4per_byte,
    unpack_4bit_2per_byte,
    unpack_ternary_5per_byte,
)
from armstrong.experimental.connectome_3d import ThalamicGainMode
from armstrong.experimental.matryoshka_slicing import MatryoshkaSliceTier
from armstrong.cortex.packer import CheckpointSurgicalPacker
from armstrong.experimental.prefrontal_world_model import PrefrontalWorldModel
from armstrong.experimental.recurrent_depth import MacroBlockRecurrentDepthEngine
from armstrong.cortex.ridge_compensation import ClosedFormRidgeCompensator, RidgeCompensationConfig
from armstrong.cortex.substrate import CorticalSubstrate
from armstrong.rsi import agi_gauntlet as _gauntlet
from armstrong.rsi.endogenous_rsi_runner import (
    EndogenousRsiConfig,
    EndogenousRsiRunner,
    RsiRung,
)
from armstrong.rsi.error_book import ErrorBook
from armstrong.rsi.hyper_archive import HyperArchive, HyperArchiveEntry, compute_ast_diversity
from armstrong.rsi.experimental.meta_ignition import Qwen35MoeWithMtpHead, build_miniature_qwen35_12l_32e
from armstrong.rsi.public_agi_benchmarks import (
    PUBLIC_SIX_SEEDS,
    PublicAgiSolver,
    PublicResponse,
    compute_abstention_f1,
    evaluate_public_agi_suite,
    evaluate_public_paired_blind,
    generate_public_agi_tasks,
    verify_public_six_seed_zero_overlap,
)
from armstrong.rsi.ring0_evaluator import RING0_PROTECTED_FILES, audit_ring1_tree, verify_integrity
from armstrong.experimental.cortical_plasticity import NullSpaceSleepConsolidator
from armstrong.subcortical.acc_ghost_monitor import (
    AccGhostMonitor,
    AlarmKind,
    NociceptiveAlarm,
    compute_depth_proportional_quorum,
    evaluate_ghost_consensus_arbiter,
)
from armstrong.subcortical.basal_ganglia_gate import (
    BasalGangliaGate,
    BasalGangliaGateConfig,
    BasalGangliaPathway,
)
from armstrong.subcortical.hippocampal_consolidation import (
    HippocampalEpisodicBuffer,
    SharpWaveRippleConsolidator,
)
from armstrong.subcortical.mtp_free_energy import ComputeRegime, FreeEnergyReading

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_mask(num_layers: int, num_experts: int = 32) -> BrodmannLaminarMask:
    layers = {
        i: LayerMaskSpec(
            layer_idx=i,
            active_experts=list(range(min(18, num_experts))),
            super_experts=[0, 1],
            outlier_experts=[2],
            ghost_fact_experts=[18, 19, 20],
            ghost_calc_experts=[21, 22, 23],
            ghost_dormant_experts=list(range(24, num_experts)),
            chap_scores=[1.0 - (e / float(num_experts)) for e in range(num_experts)],
        )
        for i in range(num_layers)
    }
    return BrodmannLaminarMask(
        model_id=f"test-{num_layers}l",
        num_layers=num_layers,
        num_experts_per_layer=num_experts,
        layers=layers,
    )


class TestBrainLayout3(unittest.TestCase):
    def test_depth_proportional_quorum_scaling(self) -> None:
        self.assertEqual(compute_depth_proportional_quorum(1), 1)
        self.assertEqual(compute_depth_proportional_quorum(12), 2)
        self.assertEqual(compute_depth_proportional_quorum(40), 6)

        m40 = _make_mask(40)
        acc40 = AccGhostMonitor(m40, tau_fact=0.14, tau_calc=0.14, min_trigger_layers=None, min_tau_floor=0.08)
        self.assertEqual(acc40.min_trigger_layers, 6)
        # Only 3 sentinels firing on 40L must NOT trip the depth-proportional quorum of 6
        kind, *_ = evaluate_ghost_consensus_arbiter(
            {l: (0.30 if l in (10, 11, 12) else 0.02) for l in range(40)},
            {l: 0.01 for l in range(40)},
            acc40.tau_fact,
            acc40.tau_calc,
            list(range(40)),
            min_trigger_layers=0,
            min_tau_floor=0.08,
            min_persistent_tokens=1,
        )
        self.assertEqual(kind, AlarmKind.NONE)
        # 6 mid-cortical sentinels firing on 40L MUST trip RETRIEVE_FACT
        kind2, *_ = evaluate_ghost_consensus_arbiter(
            {l: (0.30 if 10 <= l < 16 else 0.02) for l in range(40)},
            {l: 0.01 for l in range(40)},
            acc40.tau_fact,
            acc40.tau_calc,
            list(range(40)),
            min_trigger_layers=0,
            min_tau_floor=0.08,
            min_persistent_tokens=1,
        )
        self.assertEqual(kind2, AlarmKind.RETRIEVE_FACT)

    def test_basal_ganglia_three_pathways_and_recurrent_unroll(self) -> None:
        bundle = build_miniature_qwen35_12l_32e(seed=2027)
        gate = BasalGangliaGate(BasalGangliaGateConfig())
        trn = bundle.trn_controller

        trn.set_mode(ThalamicGainMode.MATRIX_PROPOSER)
        d1 = gate.arbitrate(
            NociceptiveAlarm(AlarmKind.NONE, 0.01, 0.01, [], 0.01),
            FreeEnergyReading(0.05, 0.12, 0.10, ComputeRegime.SYSTEM1_REFLEX),
            routing_entropy=0.7,
            trn_controller=trn,
        )
        self.assertEqual(d1.pathway, BasalGangliaPathway.DIRECT_D1_GO)
        self.assertEqual(d1.slice_tier, MatryoshkaSliceTier.SLICE_FAST_9P5B)
        self.assertGreaterEqual(d1.mtp_burst_len, 2)
        self.assertFalse(d1.halt_pre_token)

        d2 = gate.arbitrate(
            NociceptiveAlarm(AlarmKind.NONE, 0.02, 0.01, [], 0.02),
            FreeEnergyReading(0.70, 1.80, 0.95, ComputeRegime.SYSTEM2_DELIBERATE),
            routing_entropy=1.9,
            trn_controller=trn,
        )
        self.assertEqual(d2.pathway, BasalGangliaPathway.INDIRECT_D2_NOGO_DELIBERATE)
        self.assertEqual(d2.trn_mode, ThalamicGainMode.CORE_AUDITOR)
        self.assertTrue(d2.telemetry["trn_shifted_matrix_to_core"])
        rec_eng = MacroBlockRecurrentDepthEngine(bundle.substrate.model, layer_range=(4, 12), max_unrolls=4)
        rec_out = gate.dispatch_d2_recurrent_unroll(d2, rec_eng, bundle.d_reason_inputs[0][:, :6], use_cache=False)
        self.assertTrue(torch.isfinite(rec_out.logits).all().item())

        stn = gate.arbitrate(
            NociceptiveAlarm(AlarmKind.EXECUTE_CALC, 0.02, 0.35, [10, 14, 18], 0.35),
            FreeEnergyReading(0.08, 0.20, 0.15, ComputeRegime.SYSTEM1_REFLEX),
            trn_controller=trn,
        )
        self.assertEqual(stn.pathway, BasalGangliaPathway.HYPERDIRECT_STN_BRAKE)
        self.assertTrue(stn.halt_pre_token)
        self.assertEqual(stn.dispatch_target, "cerebellum")

    def test_hippocampal_ca3_wake_and_swr_sleep_consolidation(self) -> None:
        buf = HippocampalEpisodicBuffer(max_episodes=64, cue_dim=32)
        gen = torch.Generator().manual_seed(1969 + 123)
        lin = nn.Linear(16, 8, bias=False)
        ns = NullSpaceSleepConsolidator(energy_threshold=0.90)
        x_cal = torch.randn((10, 16), generator=gen)
        ns.fit_calibration_subspace("l0", x_cal, max_rank=4)
        x_ep = torch.randn((4, 16), generator=gen)
        y_ep = torch.randn((4, 8), generator=gen)

        src = (
            "def swr_mod_mix_test(x: int, k: int = 5, m: int = 19) -> int:\n"
            "    mod = abs(int(m)) if m != 0 else 1\n"
            "    return (int(x) * int(k) + 7) % mod\n"
        )
        gio = [({"x": 2, "k": 5, "m": 19}, 17), ({"x": 4, "k": 3, "m": 11}, 8)]
        for i in range(2):
            buf.store(
                domain="arith_mod",
                cue_text=f"modular mixing kernel case {i}",
                program_abstraction="(x * k + 7) % m",
                verified=True,
                target_layer_key="l0",
                layer_inputs=x_ep[2 * i : 2 * i + 2],
                target_outputs=y_ep[2 * i : 2 * i + 2],
                skill_name="swr_mod_mix_test",
                python_source=src,
                golden_io_cases=gio,
            )
        self.assertEqual(buf.parameter_delta, 0)
        hits = buf.recall_ca3("modular mixing kernel")
        self.assertGreaterEqual(len(hits), 1)

        compiler = CerebellarSkillCompiler(McpHotToolRegistry(), fuzz_trials=20)
        swr = SharpWaveRippleConsolidator(skill_compiler=compiler, nullspace_consolidator=ns, min_recurrences=2, max_ridge_rank=4)
        mask = _make_mask(4, 32)
        rep = swr.run_swr_consolidation(buf, target_modules={"l0": lin}, laminar_mask=mask)
        self.assertEqual(rep.skills_compiled, ["swr_mod_mix_test"])
        self.assertEqual(rep.ridge_layers_updated, ["l0"])
        self.assertLessEqual(rep.max_orthogonality_residual, 1e-5)
        self.assertTrue(len(rep.prunable_expert_candidates) >= 1)

    def test_prefrontal_world_model_curiosity_and_abduction(self) -> None:
        wm = PrefrontalWorldModel(latent_dim=12, rollout_horizon=2)
        wm.observe_transition("a", 0, "a", reward_delta=0.0, progressed=False)
        wm.observe_transition("a", 1, "b", reward_delta=1.0, progressed=True)
        wm.observe_transition("b", 2, "c", reward_delta=2.0, progressed=True)
        ranked = wm.rank_actions("a", [0, 1, 3])
        self.assertEqual(ranked[-1].action, 0)
        self.assertIn(ranked[0].action, (1, 3))

        cand, sc = wm.invert_abductive_candidates(
            [1, 2, 3, 4],
            lambda c, x: c * x + 1,
            [(2, 7), (5, 16)],
        )
        self.assertEqual(cand, 3)
        self.assertEqual(sc, 0.0)


class TestBitPackedSafetensorsCodec(unittest.TestCase):
    def test_ternary_2bit_4bit_pack_unpack_exact_roundtrip(self) -> None:
        gen = torch.Generator().manual_seed(1969 + 7)
        w = torch.randn((32, 128), generator=gen)

        for pack_fn, unpack_fn, ref_bits in (
            (pack_ternary_5per_byte, unpack_ternary_5per_byte, 1.58),
            (pack_2bit_4per_byte, unpack_2bit_4per_byte, 2.0),
            (pack_4bit_2per_byte, unpack_4bit_2per_byte, 4.0),
        ):
            pk, sc, meta = pack_fn(w, group_size=128, use_hadamard=True, hadamard_seed=1969)
            self.assertEqual(pk.dtype, torch.uint8)
            self.assertEqual(sc.dtype, torch.float16)
            rec = unpack_fn(pk, sc, meta)
            self.assertEqual(tuple(rec.shape), tuple(w.shape))
            self.assertTrue(torch.isfinite(rec).all().item())
            # Exact physical compression ratio check
            packed_bytes = pk.numel() + sc.numel() * 2
            bf16_bytes = w.numel() * 2
            ratio = bf16_bytes / float(packed_bytes)
            expected_min = 8.5 if ref_bits < 1.7 else (7.0 if ref_bits < 2.5 else 3.5)
            self.assertGreaterEqual(ratio, expected_min, msg=f"codec={meta['codec']} ratio={ratio:.3f}")
            # Sanity correlation with original
            cos = torch.nn.functional.cosine_similarity(w.reshape(-1), rec.reshape(-1), dim=0).item()
            self.assertGreater(cos, 0.70)

    def test_12l_32e_physical_pack_reload_and_mtp_agreement(self) -> None:
        from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeConfig
        from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM

        def _factory(raw_cfg: dict) -> nn.Module:
            clean = {k: v for k, v in raw_cfg.items() if k != "armstrong_surgery"}
            return Qwen35MoeWithMtpHead(Qwen3_5MoeForCausalLM(Qwen3_5MoeConfig.from_dict(clean)))

        for fmt in ("ternary_uint8", "mixed2p5_uint8"):
            bundle = build_miniature_qwen35_12l_32e(seed=2027)
            ref_snap = capture_pre_compression_reference(bundle.substrate, bundle.d_reason_inputs[:2])
            raw_cfg = bundle.substrate.model.base_model.config.to_dict()
            with tempfile.TemporaryDirectory() as td:
                packer = CheckpointSurgicalPacker(bundle.laminar_mask, pack_format=fmt, pack_group_size=128)
                rep = packer.pack_in_memory_substrate(bundle.substrate, td, raw_config=raw_cfg)
                self.assertGreaterEqual(rep["bitpack_stats"]["routed_compression_ratio"], 6.5)

                reloaded = CorticalSubstrate.from_pruned_checkpoint(
                    td, device_map="cpu", dtype=torch.bfloat16, model_factory=_factory
                )
                heal_compressed_moe_and_mtp(reloaded, ref_snap, bundle.d_reason_inputs[:2], mtp_alpha_align=0.99)
                self.assertTrue(reloaded.bitpack_enabled)
                self.assertEqual(reloaded.bitpack_installed_modules, 12)
                self.assertEqual(len(reloaded.ghost_router_weights), 12)
                with torch.no_grad():
                    out = reloaded.model(bundle.d_reason_inputs[0][:, :6])
                    self.assertTrue(torch.isfinite(out["logits"]).all().item())
                    top1 = (out["logits"].argmax(dim=-1) == out["mtp_logits"].argmax(dim=-1)).float().mean().item()
                    self.assertGreaterEqual(top1, 0.95)


class TestHyperArchiveAndPublicBenchmarks(unittest.TestCase):
    def test_hyper_archive_pareto_and_rung5_promotion(self) -> None:
        ha = HyperArchive(seed=2027)
        ha.add(HyperArchiveEntry("a", None, 0, "RUNG1", "SPATIAL_GRID", 0.60, 1000.0, 0.08, 0.1, 0.25))
        ha.add(HyperArchiveEntry("b", "a", 1, "RUNG4", "SYMBOLIC_FORMAL", 0.58, 700.0, 0.05, 0.4, 0.50))
        ha.add(HyperArchiveEntry("c", "a", 1, "RUNG1", "SPATIAL_GRID", 0.50, 1200.0, 0.10, 0.05, 0.20))
        front_ids = {e.variant_id for e in ha.pareto_front()}
        self.assertIn("a", front_ids)
        self.assertIn("b", front_ids)
        self.assertNotIn("c", front_ids)

        bundle = build_miniature_qwen35_12l_32e(seed=2027)
        with tempfile.TemporaryDirectory() as td:
            from tests._synthetic_accept_eval import make_unit_test_random_mini_accept_evaluator

            runner = EndogenousRsiRunner(
                substrate=bundle.substrate,
                orchestrator=bundle.orchestrator,
                topology=bundle.topology,
                trn_controller=bundle.trn_controller,
                matryoshka=bundle.matryoshka,
                ridge_compensator=ClosedFormRidgeCompensator(RidgeCompensationConfig(calibration_seed=1969)),
                nullspace_consolidator=NullSpaceSleepConsolidator(energy_threshold=0.95),
                error_book=ErrorBook(ledger_dir=Path(td)),
                cfg=EndogenousRsiConfig(
                    num_generations=2,
                    enable_rungs=(RsiRung.RUNG5_META_POLICY,),
                    seed=2027,
                ),
                d_reason_inputs=bundle.d_reason_inputs,
                hyper_archive=ha,
                accept_evaluator_fn=make_unit_test_random_mini_accept_evaluator(),
            )
            out = runner.run_generation(generation=0, total_generations=2, force_rung=RsiRung.RUNG5_META_POLICY)
            self.assertTrue(out.promoted)
            self.assertEqual(out.shared_backbone_weight_delta, 0.0)
            self.assertEqual(out.mtp_weight_delta, 0.0)
            self.assertGreater(compute_ast_diversity("x = 1\ny = 2\nz = 3", "a = 9\nb = 8\nc = 7"), 0.5)

    def test_public_agi_benchmarks_six_seed_wall_and_ring0_manifest(self) -> None:
        # Banned 1969 and unauthenticated 2029 blocked
        with self.assertRaises(ValueError):
            generate_public_agi_tasks(seed=1969)
        with self.assertRaises(PermissionError):
            generate_public_agi_tasks(seed=2029)

        ov = verify_public_six_seed_zero_overlap(seeds=PUBLIC_SIX_SEEDS, per_track=6)
        self.assertTrue(ov.zero_overlap)
        self.assertEqual(ov.overlap_count, 0)

        # Oracle passes 100% on 2027; blind 2029 redacts task_outcomes
        from armstrong.rsi.public_agi_benchmarks import _apply_arc_pipeline

        oracle = PublicAgiSolver(
            arc_solver=lambda t: PublicResponse(answer=t._ground_truth["test_output"], confidence=1.0),
            gsm_solver=lambda t: PublicResponse(answer=t._ground_truth["answer"], confidence=1.0),
            code_solver=lambda t: PublicResponse(answer=t._ground_truth["reference_code"], confidence=1.0),
            epistemic_solver=lambda t: PublicResponse(
                answer=t._ground_truth["expected_answer"],
                abstained=t._ground_truth["should_abstain"],
                confidence=1.0,
            ),
        )
        rep_dev = evaluate_public_agi_suite(oracle, seed=2027, per_track=4)
        self.assertAlmostEqual(rep_dev.composite_score, 1.0, places=6)
        self.assertAlmostEqual(rep_dev.abstention_f1, 1.0, places=6)
        self.assertIsNotNone(rep_dev.task_outcomes)

        rep_blind = evaluate_public_agi_suite(
            oracle, seed=2029, per_track=4, _ring0_auth_token=_gauntlet._RING0_INTERNAL_TOKEN
        )
        self.assertIsNone(rep_blind.task_outcomes)

        f1, hr = compute_abstention_f1([True, True, False, False], [True, False, False, False])
        self.assertAlmostEqual(f1, 2.0 / 3.0, places=5)
        self.assertAlmostEqual(hr, 0.5, places=5)

        # Ring-0 manifest includes public_agi_benchmarks.py and AST firewall passes
        self.assertIn("src/armstrong/rsi/public_agi_benchmarks.py", RING0_PROTECTED_FILES)
        digests = verify_integrity(REPO_ROOT / "artifacts" / "ring0_sha256_manifest.json", repo_root=REPO_ROOT)
        self.assertEqual(len(digests), len(RING0_PROTECTED_FILES))
        fw = audit_ring1_tree(REPO_ROOT / "src" / "armstrong")
        self.assertTrue(fw.passed, msg=fw.summary())


if __name__ == "__main__":
    unittest.main()
