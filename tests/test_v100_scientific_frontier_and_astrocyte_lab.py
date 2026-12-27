"""Unit tests for Project Armstrong v1.0.0 Scientific Frontier Sweep & Astrocyte Discovery Lab."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest

import torch

from armstrong.rsi.ring0_evaluator import RING0_PROTECTED_FILES, audit_ring1_tree, verify_integrity
from armstrong.experimental.experimental_discovery_lab import (
    CatsMaskedFoldLayer,
    NestedSwiGLUBitmaskCartridge,
    NeuronClusterGhostMonitor,
    run_experiment_1_astrocyte_switchboard,
    run_experiment_2_cats_maskedfold_scaling,
    run_experiment_3_carrier_kv_law,
    run_experiment_4_physics_equation_discovery,
)
from armstrong.subcortical.astrocyte_switchboard import (
    AstrocyteConfig,
    AstrocyteContextualSwitchboard,
    CalciumTaggedTrace,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_s25():
    p = REPO_ROOT / "scripts" / "25_run_scientific_frontier_sweep.py"
    spec = importlib.util.spec_from_file_location("armstrong_s25_test", str(p))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["armstrong_s25_test"] = mod
    spec.loader.exec_module(mod)
    return mod


class TestAstrocyteSwitchboard(unittest.TestCase):
    def test_breaks_cyclic_loop_and_clears_on_progress(self) -> None:
        sw = AstrocyteContextualSwitchboard(AstrocyteConfig(min_persist_steps=2, futility_break_threshold=0.56))
        # Valid multi-step progress with transient error spikes must NOT false-alarm abort
        for t in range(10):
            out = sw.step(
                state_key=f"step_{t}",
                prediction_error=0.95 if t == 3 else 0.15,
                basal_signal=0.80,
                apical_signal=0.35,
                progressed=True,
                epistemic_hunger=0.05,
            )
            self.assertFalse(out.break_loop)

        # Repeated cyclic dead-end MUST accumulate calcium and break loop
        broke = False
        for t in range(12):
            out = sw.step(
                state_key="loop_a" if (t % 2 == 0) else "loop_b",
                prediction_error=0.72,
                basal_signal=0.30,
                apical_signal=0.95,
                progressed=False,
                epistemic_hunger=0.45,
                perturbation_spike=0.8 if t == 4 else 0.0,
            )
            if out.break_loop:
                broke = True
                self.assertEqual(out.recommended_mode, "GLIAL_PERTURB_ESCAPE")
                self.assertLess(out.dendritic.apical_gain, 0.70)
                break
        self.assertTrue(broke)
        self.assertGreaterEqual(sw.inhibitory_recoveries, 1)

    def test_calcium_gated_replay_respects_threshold_and_budget(self) -> None:
        sw = AstrocyteContextualSwitchboard(AstrocyteConfig(ca_replay_threshold=0.45))
        traces = [
            CalciumTaggedTrace("low", calcium_tag=0.10, novelty=0.10, verified=True, payload_bytes=200),
            CalciumTaggedTrace("unverified", calcium_tag=0.90, novelty=0.90, verified=False, payload_bytes=200),
            CalciumTaggedTrace("high1", calcium_tag=0.85, novelty=0.40, verified=True, payload_bytes=300),
            CalciumTaggedTrace("high2", calcium_tag=0.60, novelty=0.50, verified=True, payload_bytes=300),
            CalciumTaggedTrace("novel", calcium_tag=0.20, novelty=0.95, verified=True, payload_bytes=300),
        ]
        sel, stats = sw.calcium_gated_replay(traces, max_traces=4, byte_budget=650)
        ids = [t.trace_id for t in sel]
        self.assertEqual(len(ids), 2)
        self.assertIn("high1", ids)
        self.assertNotIn("low", ids)
        self.assertNotIn("unverified", ids)
        self.assertLessEqual(stats["retained_bytes"], 650)


class TestScientificDiscoveryExperiments(unittest.TestCase):
    def test_experiment_1_astrocyte_vs_neuron_only(self) -> None:
        res = run_experiment_1_astrocyte_switchboard(n_cyclic=30, n_deep_valid=30)
        self.assertTrue(res["hypothesis_supported"], msg=str(res))
        self.assertLess(res["astrocyte_false_alarm_rate"], res["neuron_only_false_alarm_rate"])
        self.assertLessEqual(res["paired_mcnemar_mid_p"], 0.05)

    def test_cats_maskedfold_cartridge_and_experiment_2(self) -> None:
        cart = NestedSwiGLUBitmaskCartridge(40, 256, 512)
        self.assertEqual(cart.size_bytes, 655_360)
        self.assertLess(cart.size_bytes, 1_048_576)
        cart.pack_rank_order_mask(3, 17, [0, 7, 8, 511])
        unpacked = cart.unpack_mask(3, 17)
        self.assertEqual(int(unpacked.sum().item()), 4)
        self.assertTrue(bool(unpacked[0] and unpacked[7] and unpacked[8] and unpacked[511]))

        layer = CatsMaskedFoldLayer(64, 128, seed=1969)
        g = torch.Generator(device="cpu").manual_seed(1969)
        x_cal = torch.randn((32, 64), generator=g)
        m = torch.zeros(128, dtype=torch.bool)
        m[:16] = True
        b_fold = layer.fit_folded_bias(x_cal, m)
        y_ref = layer.forward_full(x_cal)
        raw_mse = float((y_ref - layer.forward_masked(x_cal, m, None)).pow(2).mean().item())
        fold_mse = float((y_ref - layer.forward_masked(x_cal, m, b_fold)).pow(2).mean().item())
        self.assertLess(fold_mse, raw_mse)

        ghost = NeuronClusterGhostMonitor(torch.ones(128))
        tau = ghost.calibrate_threshold(torch.tensor([0.1, 0.2, 0.3, 0.4]), quantile=0.75)
        self.assertGreater(tau, 0.2)
        self.assertTrue(ghost.should_escalate(tau + 0.05))

        res = run_experiment_2_cats_maskedfold_scaling(hidden_size=64, intermediate_size=256)
        self.assertTrue(res["hypothesis_supported"], msg=str(res))
        self.assertTrue(res["nested_masks_valid"])
        self.assertIsNotNone(res["phase_transition_density"])

    def test_experiment_3_carrier_kv_and_rope_residual(self) -> None:
        res = run_experiment_3_carrier_kv_law(seq_len=256, num_heads=4, head_dim=64)
        self.assertTrue(res["hypothesis_supported"], msg=str(res))
        self.assertEqual(res["hybrid_geometry"], "30_GDN+10_FullAttn")
        self.assertLess(res["carrier_kv_plus_rope10_nmse"], res["carrier_kv_fp4_nmse"])
        self.assertLess(res["carrier_kv_fp4_nmse"], res["raw_fp4_nmse"])
        self.assertLessEqual(res["paired_nmse_perm_p"], 0.05)

    def test_experiment_4_pit_po_symbolic_discovery(self) -> None:
        res = run_experiment_4_physics_equation_discovery(n_train_probes=40, n_ood_eval=120)
        self.assertTrue(res["hypothesis_supported"], msg=str(res))
        self.assertEqual(res["duffing_term_f1"], 1.0)
        self.assertTrue(res["cerebellar_skill_compiled"])
        self.assertEqual(res["cerebellar_skill_fuzz_trials"], 40)
        self.assertLessEqual(res["dualgpm_orthogonality_residual"], 1e-5)
        self.assertLess(res["duffing_ood_rmse_curiosity_pit_po"], res["duffing_ood_rmse_pure_neural"])


class TestSweepScriptAndStaleLockReclaim(unittest.TestCase):
    def test_sweep_script_offline_generates_clean_artifacts(self) -> None:
        s25 = _load_s25()
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            rc = s25.main(["--output-dir", str(out_dir), "--skip-network"])
            self.assertEqual(rc, 0)
            for name in (
                "inbound_science_matrix.json",
                "experimental_discovery_report.json",
                "SCIENTIFIC_FRONTIER_SWEEP_2026.md",
            ):
                p = out_dir / name
                self.assertTrue(p.is_file(), f"Missing {p}")
            disc = json.loads((out_dir / "experimental_discovery_report.json").read_text(encoding="utf-8"))
            self.assertEqual(disc["secret_scan"], "SECRET_SCAN_CLEAN")
            self.assertEqual(disc["airgap_guard"]["blocked_attempts"], 0)
            self.assertTrue(disc["airgap_guard"]["restored_cleanly"])
            self.assertEqual(disc["hypotheses_supported"], 4)

    def test_ring0_and_ring1_firewall_clean(self) -> None:
        hashes = verify_integrity(
            REPO_ROOT / "artifacts" / "ring0_sha256_manifest.json",
            repo_root=REPO_ROOT,
            protected_files=RING0_PROTECTED_FILES,
        )
        self.assertEqual(len(hashes), len(RING0_PROTECTED_FILES))
        fw = audit_ring1_tree(REPO_ROOT / "src" / "armstrong")
        self.assertTrue(fw.passed, msg=fw.summary())

    def test_stale_lock_reclaim_logic(self) -> None:
        script = REPO_ROOT / "scripts" / "run_queue_tick_lock.sh"
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            lock_file = td_path / "test_queue.lock"
            # Mock runpodctl returning empty []
            mock_rp_empty = td_path / "runpodctl_empty"
            mock_rp_empty.write_text("#!/usr/bin/env bash\necho '[]'\n", encoding="utf-8")
            mock_rp_empty.chmod(mock_rp_empty.stat().st_mode | stat.S_IXUSR)

            # Mock runpodctl returning an active pod
            mock_rp_busy = td_path / "runpodctl_busy"
            mock_rp_busy.write_text('#!/usr/bin/env bash\necho \'[{"id":"active1"}]\'\n', encoding="utf-8")
            mock_rp_busy.chmod(mock_rp_busy.stat().st_mode | stat.S_IXUSR)

            base_env = dict(os.environ)
            base_env["ARMSTRONG_SKIP_PROC_CHECK"] = "1"

            # 1. Dead PID + 0 pods -> automatically reclaimed
            lock_file.write_text("pid=999999\nstarted_utc=2026-01-01T00:00:00Z\ntask_id=STALE\n", encoding="utf-8")
            env1 = {**base_env, "ARMSTRONG_RUNPODCTL_BIN": str(mock_rp_empty)}
            r1 = subprocess.run(
                ["bash", str(script), "--lock-file", str(lock_file), "--check-only"],
                env=env1,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("RECLAIMED_STALE_LOCK", r1.stdout)
            self.assertIn("LOCK_ACQUIRED", r1.stdout)
            self.assertFalse(lock_file.exists())

            # 2. Dead PID + active RunPod pod -> blocked from reclaiming
            lock_file.write_text("pid=999999\nstarted_utc=2026-01-01T00:00:00Z\ntask_id=STALE_POD\n", encoding="utf-8")
            env2 = {**base_env, "ARMSTRONG_RUNPODCTL_BIN": str(mock_rp_busy)}
            r2 = subprocess.run(
                ["bash", str(script), "--lock-file", str(lock_file), "--check-only"],
                env=env2,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("NOOP:", r2.stdout)
            self.assertTrue(lock_file.exists())

            # 3. Live PID holding flock in a separate descriptor -> NOT reclaimed
            import fcntl

            lock_file.write_text(f"pid={os.getpid()}\nstarted_utc=2026-12-27T00:00:00Z\ntask_id=LIVE\n", encoding="utf-8")
            with lock_file.open("a+", encoding="utf-8") as holder_fh:
                fcntl.flock(holder_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                r3 = subprocess.run(
                    ["bash", str(script), "--lock-file", str(lock_file), "--check-only"],
                    env=env1,
                    capture_output=True,
                    text=True,
                    check=True,
                )
            self.assertIn("NOOP: worker already running", r3.stdout)
            self.assertTrue(lock_file.exists())

            # 4. Dead PID while an orphaned descriptor holds flock + 0 pods -> reclaimed!
            lock_file.write_text("pid=999999\nstarted_utc=2026-01-01T00:00:00Z\ntask_id=ORPHAN\n", encoding="utf-8")
            with lock_file.open("a+", encoding="utf-8") as orphan_fh:
                fcntl.flock(orphan_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                r4 = subprocess.run(
                    ["bash", str(script), "--lock-file", str(lock_file), "--check-only"],
                    env=env1,
                    capture_output=True,
                    text=True,
                    check=True,
                )
            self.assertIn("RECLAIMED_STALE_LOCK", r4.stdout)
            self.assertIn("LOCK_ACQUIRED", r4.stdout)
            self.assertFalse(lock_file.exists())


if __name__ == "__main__":
    unittest.main()
