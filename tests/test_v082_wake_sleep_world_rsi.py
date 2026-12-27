"""Tests for Project Armstrong v0.8.2-continual-wake-sleep-world-rsi."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

import torch

from armstrong.cerebellum.mcp_hot_registry import McpHotToolRegistry
from armstrong.cerebellum.skill_compiler import CerebellarSkillCompiler
from armstrong.cortex.chap_surgery import BrodmannLaminarMask, LayerMaskSpec
from armstrong.cortex.compression_resilience import (
    DEFAULT_PACK_GROUP_SIZE,
    HybridMoeMixedPrecisionCompressor,
    apply_progressive_skill_crystallization_prune,
)
from armstrong.experimental.connectome_3d import Connectome3DTopology, ThalamicGainMode
from armstrong.experimental.prefrontal_world_model import PrefrontalWorldModel
from armstrong.experimental.recurrent_depth import MacroBlockRecurrentDepthEngine
from armstrong.rsi.agi_gauntlet import InteractiveFrontierEnv, _generate_env_task
from armstrong.rsi.experimental.meta_ignition import build_miniature_qwen35_12l_32e
from armstrong.rsi.public_agi_benchmarks import _apply_arc_pipeline
from armstrong.rsi.ring0_evaluator import RING0_PROTECTED_FILES, audit_ring1_tree, verify_integrity
from armstrong.experimental.frontier_graph import FrontierGraph
from armstrong.runtime.orchestrator import build_omega_solver_hooks
from armstrong.subcortical.basal_ganglia_gate import BasalGangliaGate, BasalGangliaGateConfig
from armstrong.subcortical.hippocampal_consolidation import (
    HippocampalEpisodicBuffer,
    SharpWaveRippleConsolidator,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_s21():
    p = REPO_ROOT / "scripts" / "21_run_continual_wake_sleep_world_rsi.py"
    spec = importlib.util.spec_from_file_location("armstrong_s21_test", str(p))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["armstrong_s21_test"] = mod
    spec.loader.exec_module(mod)
    return mod


class TestWorldModelD2IntegrationV082(unittest.TestCase):
    def test_frontier_graph_world_model_d2_telemetry_and_no_regression(self) -> None:
        wm = PrefrontalWorldModel(latent_dim=16, rollout_horizon=2)
        bg = BasalGangliaGate(BasalGangliaGateConfig())
        d2_total = 0
        halts_total = 0
        for idx in range(12):
            task = _generate_env_task(2027, 0, idx, difficulty="standard")
            spec = task._ground_truth["env_spec"]
            r_base = FrontierGraph(num_actions=spec["num_actions"]).solve_interactive_env(
                InteractiveFrontierEnv.from_spec(spec)
            )
            wm.reset()
            r_wm = FrontierGraph.solve_env(
                InteractiveFrontierEnv.from_spec(spec),
                enable_world_model_d2=True,
                prefrontal_world_model=wm,
                basal_ganglia_gate=bg,
            )
            self.assertEqual(r_wm.goal_reached, r_base.goal_reached)
            self.assertIn("d2_deliberations", r_wm.telemetry)
            self.assertIn("world_model", r_wm.telemetry)
            d2_total += int(r_wm.telemetry["d2_deliberations"])
            halts_total += int(r_wm.telemetry["d2_kl_halts"])
        self.assertGreater(d2_total, 0)
        self.assertGreater(halts_total, 0)

        hooks = build_omega_solver_hooks(enable_world_model_d2=True)
        self.assertIn("env_solver", hooks)

    def test_prefrontal_arc_d1_to_d2_escalation_with_recurrent_unroll(self) -> None:
        bundle = build_miniature_qwen35_12l_32e(seed=2027)
        wm = PrefrontalWorldModel(latent_dim=16, rollout_horizon=2)
        bg = BasalGangliaGate(BasalGangliaGateConfig())
        rec = MacroBlockRecurrentDepthEngine(bundle.substrate.model, layer_range=(4, 12), max_unrolls=3, tau_halt=0.08)
        sample_ids = bundle.d_reason_inputs[0][:, :6]
        grid_in = [[1, 0, 2], [0, 0, 0], [3, 0, 0]]
        cmap = {1: 4, 2: 5, 3: 6}

        # D1 exact hit (single flip_h)
        bundle.trn_controller.set_mode(ThalamicGainMode.MATRIX_PROPOSER)
        pair_d1 = [{"input": grid_in, "output": _apply_arc_pipeline(grid_in, ["flip_h", "recolor"], cmap)}]
        ops1, cm1, info1 = wm.select_arc_pipeline_with_d2(
            pair_d1,
            [("flip_h",), ("flip_v",)],
            [("rot90", "gravity_down")],
            _apply_arc_pipeline,
            bg_gate=bg,
            trn_controller=bundle.trn_controller,
            recurrent_engine=rec,
            sample_input_ids=sample_ids,
        )
        self.assertEqual(ops1, ["flip_h", "recolor"])
        self.assertEqual(cm1[1], 4)
        self.assertEqual(info1["pathway"], "DIRECT_D1_GO")
        self.assertEqual(info1["d2_unrolls_executed"], 0)

        # D1 miss -> D2 escalation shifts TRN to CORE_AUDITOR + runs recurrent unroll
        bundle.trn_controller.set_mode(ThalamicGainMode.MATRIX_PROPOSER)
        pair_d2 = [{"input": grid_in, "output": _apply_arc_pipeline(grid_in, ["rot90", "gravity_down", "recolor"], cmap)}]
        ops2, cm2, info2 = wm.select_arc_pipeline_with_d2(
            pair_d2,
            [("flip_h",), ("flip_v",)],
            [("rot90", "gravity_down")],
            _apply_arc_pipeline,
            bg_gate=bg,
            trn_controller=bundle.trn_controller,
            recurrent_engine=rec,
            sample_input_ids=sample_ids,
        )
        self.assertEqual(ops2, ["rot90", "gravity_down", "recolor"])
        self.assertEqual(cm2[2], 5)
        self.assertEqual(info2["pathway"], "INDIRECT_D2_NOGO_DELIBERATE")
        self.assertEqual(bundle.trn_controller.mode, ThalamicGainMode.CORE_AUDITOR)
        self.assertGreaterEqual(info2["d2_unrolls_executed"], 1)


class TestCompositionalSkillsAndSwrPruneV082(unittest.TestCase):
    def test_compositional_dag_security_and_40_fuzz_trials(self) -> None:
        reg = McpHotToolRegistry()
        comp = CerebellarSkillCompiler(reg, fuzz_trials=40)

        r1 = comp.compile_and_mount(
            "base_add_one",
            "Adds one.",
            "def base_add_one(x: int) -> int:\n    return int(x) + 1\n",
            [({"x": 2}, 3)],
            numeric_fuzz_arg_ranges={"x": (-20, 20)},
        )
        self.assertTrue(r1.accepted)
        self.assertEqual(r1.fuzz_trials_run, 40)
        self.assertEqual(r1.composition_depth, 1)

        r2 = comp.compile_and_mount(
            "mid_double_inc",
            "Composes base_add_one.",
            "def mid_double_inc(x: int) -> int:\n    return base_add_one(x) * 2\n",
            [({"x": 2}, 6)],
            numeric_fuzz_arg_ranges={"x": (-20, 20)},
            allowed_composed_skills=["base_add_one"],
        )
        self.assertTrue(r2.accepted)
        self.assertEqual(r2.fuzz_trials_run, 40)
        self.assertEqual(r2.composed_skills, ("base_add_one",))
        self.assertEqual(r2.composition_depth, 2)
        self.assertEqual(reg.call("mid_double_inc", x=5), 12)

        r3 = comp.compile_and_mount(
            "top_triple_chain",
            "Depth-3 composition.",
            "def top_triple_chain(x: int) -> int:\n    return base_add_one(mid_double_inc(x))\n",
            [({"x": 2}, 7)],
            numeric_fuzz_arg_ranges={"x": (-20, 20)},
            allowed_composed_skills=["base_add_one", "mid_double_inc"],
        )
        self.assertTrue(r3.accepted)
        self.assertEqual(r3.composition_depth, 3)

        # Depth 4 rejected when max_composition_depth=3
        r4 = comp.compile_and_mount(
            "too_deep_skill",
            "Exceeds depth 3.",
            "def too_deep_skill(x: int) -> int:\n    return top_triple_chain(x)\n",
            [({"x": 2}, 8)],
            allowed_composed_skills=["top_triple_chain"],
            max_composition_depth=3,
        )
        self.assertFalse(r4.accepted)

        # Self-recursion rejected
        r_rec = comp.compile_and_mount(
            "self_rec",
            "Recursion attempt.",
            "def self_rec(x: int) -> int:\n    return self_rec(x - 1)\n",
            [({"x": 1}, 0)],
        )
        self.assertFalse(r_rec.accepted)

        # Cycle rejected (trying to overwrite base_add_one calling mid_double_inc)
        r_cyc = comp.compile_and_mount(
            "base_add_one",
            "Cycle attempt.",
            "def base_add_one(x: int) -> int:\n    return mid_double_inc(x)\n",
            [({"x": 1}, 4)],
            allowed_composed_skills=["mid_double_inc"],
        )
        self.assertFalse(r_cyc.accepted)

        # Builtin non-cerebellar tool reference rejected
        r_builtin = comp.compile_and_mount(
            "bad_builtin_dep",
            "Tries to compose python_sandbox.",
            "def bad_builtin_dep(x: int) -> int:\n    return 1\n",
            [({"x": 1}, 1)],
            allowed_composed_skills=["python_sandbox"],
        )
        self.assertFalse(r_builtin.accepted)

        # Parameter shadowing composed skill name rejected
        r_shadow = comp.compile_and_mount(
            "bad_shadow",
            "Shadows base_add_one.",
            "def bad_shadow(base_add_one: int) -> int:\n    return int(base_add_one) + 1\n",
            [({"base_add_one": 1}, 2)],
            allowed_composed_skills=["base_add_one"],
        )
        self.assertFalse(r_shadow.accepted)

        # Unallowlisted skill cannot be invoked
        r_unlisted = comp.compile_and_mount(
            "bad_unlisted",
            "Calls base_add_one without allowlist.",
            "def bad_unlisted(x: int) -> int:\n    return base_add_one(x)\n",
            [({"x": 1}, 2)],
        )
        self.assertFalse(r_unlisted.accepted)

    def test_progressive_swr_prune_shrinks_bytes_and_preserves_locked(self) -> None:
        bundle = build_miniature_qwen35_12l_32e(seed=2027)
        comp = HybridMoeMixedPrecisionCompressor(profile="ternary_1p58bit", group_size=DEFAULT_PACK_GROUP_SIZE, use_hadamard=True)
        ledger, _ = comp.compress(bundle.substrate, bundle.laminar_mask, bundle.topology)
        b0 = ledger.total_compressed_bytes()
        locked_before = {l: (set(sp.super_experts) | set(sp.outlier_experts)) for l, sp in bundle.laminar_mask.layers.items()}

        # Feed a locked expert AND an unlocked expert; locked MUST be skipped
        l0_locked = next(iter(locked_before[0]))
        l0_unlocked = [e for e in bundle.laminar_mask.layers[0].active_experts if e not in locked_before[0]][-1]
        rep = apply_progressive_skill_crystallization_prune(
            bundle.laminar_mask,
            ledger,
            {0: [l0_locked, l0_unlocked]},
            min_active_per_layer=6,
            max_experts_per_cycle=2,
            allow_evict_ternary=True,
        )
        self.assertEqual(rep["experts_evicted"], 1)
        self.assertLess(rep["byte_delta"], 0)
        self.assertLess(ledger.total_compressed_bytes(), b0)
        self.assertIn(l0_locked, bundle.laminar_mask.layers[0].active_experts)
        self.assertNotIn(l0_unlocked, bundle.laminar_mask.layers[0].active_experts)


class TestContinualWakeSleepScript21V082(unittest.TestCase):
    def test_end_to_end_smoke_and_ring0_integrity(self) -> None:
        s21 = _load_s21()
        with tempfile.TemporaryDirectory() as td:
            rep = s21.run_continual_wake_sleep_campaign(
                cycles=4,
                pack_format="ternary_uint8",
                per_track=16,
                output_dir=Path(td),
                synthetic_smoke=True,
                eval_mode="legacy_proxy_opt_in",
            )
            self.assertTrue(rep["overall_passed"], msg=f"Smoke failed: {rep.get('cycles_promoted')} {rep.get('wake_sleep_summary')}")
            self.assertGreaterEqual(rep["cycles_promoted"], 3)
            self.assertGreaterEqual(rep["wake_sleep_summary"]["compositional_skills_count"], 2)
            self.assertLess(rep["wake_sleep_summary"]["cumulative_byte_delta"], 0)
            self.assertLess(rep["final_checkpoint"]["physical_byte_delta"], 0)
            self.assertTrue(rep["final_checkpoint"]["bitpack_enabled"])
            self.assertTrue(rep["final_checkpoint"]["ghost_receptors_intact"])
            self.assertEqual(rep["final_checkpoint"]["protected_shared_mtp_max_delta"], 0.0)
            self.assertGreaterEqual(rep["internal_gauntlet_vault"]["interactive_frontier_env_after"], 0.875)
            self.assertEqual(rep["secret_scan"], "SECRET_SCAN_CLEAN")

        digests = verify_integrity(REPO_ROOT / "artifacts" / "ring0_sha256_manifest.json", repo_root=REPO_ROOT)
        self.assertEqual(len(digests), len(RING0_PROTECTED_FILES))
        fw = audit_ring1_tree(REPO_ROOT / "src" / "armstrong")
        self.assertTrue(fw.passed, msg=fw.summary())


if __name__ == "__main__":
    unittest.main()
