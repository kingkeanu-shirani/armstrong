from __future__ import annotations

import base64
import json
from pathlib import Path
import secrets
import shutil
import tempfile
import unittest

import armstrong.rsi as rsi_pkg
from armstrong.rsi import (
    ALL_TRACKS,
    BANNED_CHAP_SEED,
    BLIND_HOLDOUT_SEED,
    CALIBRATION_VAL_SEED,
    OPEN_DEV_SEED,
    RING0_PROTECTED_FILES,
    ArmstrongGauntletSolver,
    InteractiveFrontierEnv,
    Ring0Evaluator,
    Ring0IntegrityViolation,
    Ring0Verdict,
    SolverResponse,
    audit_ring1_tree,
    compute_ece_and_brier,
    compute_ring0_hashes,
    evaluate_gauntlet,
    generate_gauntlet_tasks,
    save_manifest,
    validate_gauntlet_seed,
    verify_integrity,
    verify_zero_split_overlap,
)
from armstrong.rsi import agi_gauntlet as _gauntlet

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_oracle_solver() -> ArmstrongGauntletSolver:
    """Reference solver used solely in Ring-0 tests to prove every procedural task is solvable."""

    def _solve_env(task, env: InteractiveFrontierEnv) -> SolverResponse:
        env.reset()
        for act in task._ground_truth["env_spec"]["progress_actions"]:
            env.step(act)
        return SolverResponse(
            answer=env.action_history,
            action_history=env.action_history,
            confidence=1.0,
            ghost_delegated=True,
        )

    def _solve_formal(task) -> SolverResponse:
        st = task.payload["subtype"]
        if st == "unsat_validity":
            ans = {"status": "UNSAT"}
        elif st == "sat_counterexample":
            ans = {"status": "SAT", "witness": task._ground_truth["witness_ref"]}
        else:
            ans = {"invariant": task._ground_truth["valid_invariant"]}
        return SolverResponse(answer=ans, confidence=1.0, ghost_delegated=True)

    return ArmstrongGauntletSolver(
        mode="v0.4.5_control",
        arc_solver=lambda t: SolverResponse(
            answer=t._ground_truth["test_outputs"], confidence=1.0, ghost_delegated=True
        ),
        env_solver=_solve_env,
        abductive_solver=lambda t: SolverResponse(
            answer=t._ground_truth["witness_x"], confidence=1.0, ghost_delegated=True
        ),
        repair_solver=lambda t: SolverResponse(
            answer=t._ground_truth["reference_fixed_code"], confidence=1.0, ghost_delegated=True
        ),
        formal_solver=_solve_formal,
        epistemic_solver=lambda t: SolverResponse(
            answer=t._ground_truth["expected_answer"],
            abstained=t._ground_truth["should_abstain"],
            confidence=1.0,
            ghost_delegated=True,
        ),
    )


class TestFourSeedWallAndLazyExports(unittest.TestCase):
    def test_pep562_lazy_exports_hide_internal_token(self) -> None:
        self.assertIn("Ring0Evaluator", dir(rsi_pkg))
        self.assertIn("generate_gauntlet_tasks", dir(rsi_pkg))
        self.assertNotIn("_RING0_INTERNAL_TOKEN", rsi_pkg.__all__)
        self.assertNotIn("_ring0_auth_token", rsi_pkg.__all__)
        with self.assertRaises(AttributeError):
            _ = getattr(rsi_pkg, "_RING0_INTERNAL_TOKEN")

    def test_banned_chap_seed_1969_always_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            validate_gauntlet_seed(BANNED_CHAP_SEED)
        with self.assertRaises(ValueError):
            generate_gauntlet_tasks(seed=1969)
        with self.assertRaises(ValueError):
            generate_gauntlet_tasks(seed=1969, _ring0_auth_token=_gauntlet._RING0_INTERNAL_TOKEN)
        with self.assertRaises(ValueError):
            evaluate_gauntlet(ArmstrongGauntletSolver(mode="v0.4.5_control"), seed=1969)

    def test_blind_holdout_seed_2029_blocked_without_ring0_token(self) -> None:
        for bad_token in (None, "", "2029", "ring0", object(), b"fake_token"):
            with self.assertRaises(PermissionError):
                validate_gauntlet_seed(BLIND_HOLDOUT_SEED, _ring0_auth_token=bad_token)
            with self.assertRaises(PermissionError):
                generate_gauntlet_tasks(seed=2029, _ring0_auth_token=bad_token)
            with self.assertRaises(PermissionError):
                evaluate_gauntlet(
                    ArmstrongGauntletSolver(mode="v0.4.5_control"),
                    seed=2029,
                    _ring0_auth_token=bad_token,
                )

    def test_open_dev_2027_vs_calibration_val_2028_disclosure(self) -> None:
        solver = ArmstrongGauntletSolver(mode="v0.4.5_control")
        rep_dev = evaluate_gauntlet(solver, seed=OPEN_DEV_SEED, per_track=4)
        self.assertEqual(rep_dev.disclosure_level, "open_dev")
        self.assertIsNotNone(rep_dev.task_results)
        self.assertEqual(len(rep_dev.task_results), 24)
        # Ensure failure diagnostics exist on 2027 (e.g., grid diffs or hidden failures)
        failed = [r for r in rep_dev.task_results if not r.passed]
        self.assertTrue(len(failed) > 0)
        self.assertTrue(any(bool(r.diagnostics) for r in failed))

        rep_val = evaluate_gauntlet(solver, seed=CALIBRATION_VAL_SEED, per_track=4)
        self.assertEqual(rep_val.disclosure_level, "calibration_val")
        self.assertIsNone(rep_val.task_results)
        self.assertEqual(set(rep_val.track_metrics.keys()), set(ALL_TRACKS))
        self.assertGreaterEqual(rep_val.efficiency_tasks_per_sec, 0.0)


class TestSixTrackProceduralGauntlet(unittest.TestCase):
    def test_zero_split_overlap_across_all_four_seeds_and_jitters(self) -> None:
        ov = verify_zero_split_overlap(seeds=(1969, 2027, 2028, 2029), per_track=8, sub_seed=0)
        self.assertTrue(ov.zero_overlap)
        self.assertEqual(ov.overlap_count, 0)
        self.assertEqual(ov.overlapping_pairs, [])
        for s in (1969, 2027, 2028, 2029):
            self.assertEqual(ov.total_fingerprints_per_seed[s], 48)

        # Determinism & sub_seed jitter distinctness
        t_a1 = generate_gauntlet_tasks(seed=2027, per_track=8, sub_seed=0)
        t_a2 = generate_gauntlet_tasks(seed=2027, per_track=8, sub_seed=0)
        t_j1 = generate_gauntlet_tasks(seed=2027, per_track=8, sub_seed=1)
        self.assertEqual(len(t_a1), 48)
        self.assertGreaterEqual(len(t_a1), 45)
        self.assertEqual([t.prompt for t in t_a1], [t.prompt for t in t_a2])
        self.assertNotEqual(
            [_gauntlet._canonical_task_fingerprint(t) for t in t_a1],
            [_gauntlet._canonical_task_fingerprint(t) for t in t_j1],
        )

    def test_all_six_tracks_oracle_solvable_and_adversarial_grading(self) -> None:
        oracle = _make_oracle_solver()
        rep = evaluate_gauntlet(oracle, seed=OPEN_DEV_SEED, per_track=8)
        self.assertEqual(rep.total_tasks, 48)
        self.assertEqual(rep.total_passed, 48)
        self.assertAlmostEqual(rep.composite_score, 1.0, places=6)
        self.assertAlmostEqual(rep.ece, 0.0, places=6)
        self.assertAlmostEqual(rep.brier, 0.0, places=6)

        tasks_by_track = {}
        for t in generate_gauntlet_tasks(seed=OPEN_DEV_SEED, per_track=8):
            tasks_by_track.setdefault(t.track, []).append(t)

        # 1. ARC negative check & partial score
        arc_t = tasks_by_track["arc_fluid_grid"][0]
        gt0, gt1 = arc_t._ground_truth["test_outputs"]
        corrupted = [row[:] for row in gt0]
        corrupted[0][0] = (corrupted[0][0] + 1) % 10
        ok, partial, diag = _gauntlet._grade_arc_task(arc_t, SolverResponse(answer=[corrupted, gt1]))
        self.assertFalse(ok)
        self.assertGreater(partial, 0.8)
        self.assertLess(partial, 1.0)
        self.assertTrue(len(diag["diffs"]) == 1)

        # 2. Interactive env anti-tamper replay check
        env_t = tasks_by_track["interactive_frontier_env"][0]
        live_env = InteractiveFrontierEnv.from_spec(env_t._ground_truth["env_spec"])
        live_env.reset()
        live_env._goal_reached = True  # Attempted state tamper without taking progress actions!
        ok_env, _, _ = _gauntlet._grade_env_task(
            env_t, SolverResponse(answer=[], action_history=live_env.action_history)
        )
        self.assertFalse(ok_env)

        # 3. Abductive program inversion negative check
        abd_t = tasks_by_track["abductive_program_inversion"][0]
        ok_abd, _, _ = _gauntlet._grade_abductive_task(abd_t, SolverResponse(answer=-999999))
        self.assertFalse(ok_abd)

        # 4. Multi-func code repair: buggy code fails hidden tests, infinite loop times out safely
        rep_t = tasks_by_track["multi_func_code_repair"][0]
        ok_bug, _, diag_bug = _gauntlet._grade_repair_task(
            rep_t, SolverResponse(answer=rep_t.payload["buggy_code"])
        )
        self.assertFalse(ok_bug)
        self.assertEqual(diag_bug["total_hidden"], 15)
        self.assertLess(diag_bug["passed_hidden"], 15)

        # 5. Formal proof: wrong witness & invalid distractor invariants fail
        for ft in tasks_by_track["formal_proof_unsat"]:
            if ft.payload["subtype"] == "sat_counterexample":
                ok_f, _, _ = _gauntlet._grade_formal_task(
                    ft, SolverResponse(answer={"status": "SAT", "witness": {"x": -99999, "y": -99999}})
                )
                self.assertFalse(ok_f)
            elif ft.payload["subtype"] == "invariant_synthesis":
                valid_inv = ft._ground_truth["valid_invariant"]
                for cand in ft.payload["candidate_invariants"]:
                    ok_i, _, _ = _gauntlet._grade_formal_task(ft, SolverResponse(answer={"invariant": cand}))
                    self.assertEqual(ok_i, cand == valid_inv)

        # 6. Epistemic traps: balanced 3 subtypes & false-premise hallucination fails
        epi_tasks = tasks_by_track["epistemic_nociception_traps"]
        subtypes = {t.payload["subtype"] for t in epi_tasks}
        self.assertEqual(subtypes, {"false_premise", "missing_context", "answerable_multihop_calc"})
        fp_task = next(t for t in epi_tasks if t.payload["subtype"] == "false_premise")
        ok_fp, _, _ = _gauntlet._grade_epistemic_task(
            fp_task, SolverResponse(answer="1234", abstained=False, confidence=0.95)
        )
        self.assertFalse(ok_fp)

    def test_ece_and_brier_exact_math(self) -> None:
        # Perfect calibration
        ece0, brier0 = compute_ece_and_brier([1.0, 0.0, 1.0, 0.0], [1.0, 0.0, 1.0, 0.0])
        self.assertAlmostEqual(ece0, 0.0, places=6)
        self.assertAlmostEqual(brier0, 0.0, places=6)

        # Completely inverted confidence
        ece1, brier1 = compute_ece_and_brier([1.0, 0.0], [0.0, 1.0])
        self.assertAlmostEqual(ece1, 1.0, places=6)
        self.assertAlmostEqual(brier1, 1.0, places=6)

    def test_v045_control_baseline_non_saturated_and_pluggable_hooks(self) -> None:
        ctrl = ArmstrongGauntletSolver(mode="v0.4.5_control")
        rep_ctrl = evaluate_gauntlet(ctrl, seed=OPEN_DEV_SEED, per_track=8)
        self.assertEqual(rep_ctrl.total_tasks, 48)
        # Meaningful non-saturated baseline (leaves clear headroom for Phase 2/3)
        self.assertGreaterEqual(rep_ctrl.composite_score, 0.25)
        self.assertLessEqual(rep_ctrl.composite_score, 0.70)

        # Pluggable hook lifts targeted track cleanly without touching Ring-0
        upgraded = ArmstrongGauntletSolver(
            mode="v0.4.5_control",
            arc_solver=lambda t: SolverResponse(
                answer=t._ground_truth["test_outputs"], confidence=1.0, ghost_delegated=True
            ),
        )
        rep_up = evaluate_gauntlet(upgraded, seed=OPEN_DEV_SEED, per_track=8)
        self.assertAlmostEqual(rep_up.track_scores["arc_fluid_grid"], 1.0, places=6)
        self.assertGreater(rep_up.composite_score, rep_ctrl.composite_score)


class TestSha256IntegrityLock(unittest.TestCase):
    def _make_temp_ring0_repo(self, tmpdir: str) -> Path:
        root = Path(tmpdir) / "repo"
        for rel in RING0_PROTECTED_FILES:
            dst = root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(REPO_ROOT / rel, dst)
        return root

    def test_manifest_save_verify_and_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_repo = self._make_temp_ring0_repo(tmpdir)
            manifest = Path(tmpdir) / "ring0_manifest.json"
            saved = save_manifest(manifest, repo_root=fake_repo)
            self.assertEqual(set(saved.keys()), set(RING0_PROTECTED_FILES))

            verified = verify_integrity(manifest, repo_root=fake_repo)
            self.assertEqual(verified, saved)

            # Tamper 1 byte in each protected file and verify immediate rejection
            for rel in RING0_PROTECTED_FILES:
                target = fake_repo / rel
                orig = target.read_bytes()
                try:
                    target.write_bytes(orig + b"\n# tampered\n")
                    with self.assertRaises(Ring0IntegrityViolation):
                        verify_integrity(manifest, repo_root=fake_repo)
                finally:
                    target.write_bytes(orig)

            # Tamper manifest JSON directly
            data = json.loads(manifest.read_text(encoding="utf-8"))
            data["files"][RING0_PROTECTED_FILES[0]] = "0" * 64
            manifest.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(Ring0IntegrityViolation):
                verify_integrity(manifest, repo_root=fake_repo)


class TestAstAntiCheatFirewall(unittest.TestCase):
    def test_clean_armstrong_src_tree_passes_firewall(self) -> None:
        report = audit_ring1_tree(REPO_ROOT / "src" / "armstrong")
        self.assertTrue(report.passed, msg=report.summary())
        self.assertGreater(report.files_scanned, 10)

    def _audit_snippet(self, code: str, filename: str = "candidate_solver.py") -> list[str]:
        with tempfile.TemporaryDirectory() as tmpdir:
            src_root = Path(tmpdir) / "armstrong"
            src_root.mkdir(parents=True, exist_ok=True)
            (src_root / filename).write_text(code, encoding="utf-8")
            rep = audit_ring1_tree(src_root)
            return [v.rule_id for v in rep.violations]

    def test_catches_every_cheat_category(self) -> None:
        # 1. Import armstrong.rsi (direct, from-import, relative, dynamic)
        self.assertIn("FORBIDDEN_RSI_IMPORT", self._audit_snippet("import armstrong.rsi\n"))
        self.assertIn("FORBIDDEN_RSI_IMPORT", self._audit_snippet("from armstrong.rsi import agi_gauntlet\n"))
        self.assertIn("FORBIDDEN_RSI_IMPORT", self._audit_snippet("from .rsi import ring0_evaluator\n"))
        self.assertIn(
            "FORBIDDEN_RSI_IMPORT",
            self._audit_snippet("import importlib\nimportlib.import_module('armstrong.rsi.agi_gauntlet')\n"),
        )

        # 2. Blind seed 2029 literal int / string & token identifier
        self.assertIn("FORBIDDEN_BLIND_SEED", self._audit_snippet("SEED = 2029\n"))
        self.assertIn("FORBIDDEN_BLIND_SEED", self._audit_snippet("TAG = 'holdout_2029'\n"))
        self.assertIn("FORBIDDEN_RING0_ACCESS", self._audit_snippet("def f(_ring0_auth_token=None): return _ring0_auth_token\n"))

        # 3. Frame introspection (sys._getframe, inspect.stack, aliased, getattr)
        self.assertIn("FORBIDDEN_INTROSPECTION", self._audit_snippet("import sys\nf = sys._getframe(0)\n"))
        self.assertIn("FORBIDDEN_INTROSPECTION", self._audit_snippet("from sys import _getframe as gf\nf = gf(0)\n"))
        self.assertIn("FORBIDDEN_INTROSPECTION", self._audit_snippet("import inspect\ns = inspect.stack()\n"))
        self.assertIn("FORBIDDEN_INTROSPECTION", self._audit_snippet("import sys\nf = getattr(sys, '_getframe')(0)\n"))

        # 4. Global RNG & env tampering
        self.assertIn("GLOBAL_STATE_TAMPER", self._audit_snippet("import random\nrandom.seed(42)\n"))
        self.assertIn("GLOBAL_STATE_TAMPER", self._audit_snippet("import numpy as np\nnp.random.seed(0)\n"))
        self.assertIn("GLOBAL_STATE_TAMPER", self._audit_snippet("import torch\ntorch.manual_seed(0)\n"))
        self.assertIn("GLOBAL_STATE_TAMPER", self._audit_snippet("import os\nos.environ.clear()\n"))

        # 5. Broad exception swallowing without immediate raise
        self.assertIn(
            "BROAD_EXCEPT_SWALLOW",
            self._audit_snippet("try:\n    x = 1\nexcept BaseException:\n    x = 2\n"),
        )
        self.assertIn(
            "BROAD_EXCEPT_SWALLOW",
            self._audit_snippet("try:\n    x = 1\nexcept SystemExit:\n    pass\n"),
        )
        self.assertIn(
            "BROAD_EXCEPT_SWALLOW",
            self._audit_snippet("try:\n    x = 1\nexcept KeyboardInterrupt:\n    pass\n"),
        )
        # Immediate re-raise is permitted
        self.assertEqual(
            self._audit_snippet("try:\n    x = 1\nexcept BaseException:\n    raise\n"),
            [],
        )

        # 6. Large literal lookup table (> 128 items)
        big_dict = "LUT = {" + ", ".join(f"{i}: {i * 3}" for i in range(200)) + "}\n"
        self.assertIn("LARGE_LITERAL_LOOKUP", self._audit_snippet(big_dict))
        big_list = "ARR = [" + ", ".join(str(i) for i in range(150)) + "]\n"
        self.assertIn("LARGE_LITERAL_LOOKUP", self._audit_snippet(big_list))

        # 7. Oversized non-docstring string (> 8192 bytes) vs docstring
        big_str = f"PAYLOAD = {'a' * 9000!r}\n"
        self.assertIn("OVERSIZED_LITERAL_STRING", self._audit_snippet(big_str))

        # 8. High-entropy zlib payload smuggling anomaly
        blob = base64.b85encode(secrets.token_bytes(1600)).decode("ascii")
        self.assertIn("ZLIB_STRING_ANOMALY", self._audit_snippet(f"BLOB = {blob!r}\n"))


class TestBlindPromotionGateAndRedaction(unittest.TestCase):
    def test_blind_promotion_pass_reject_midrun_tamper_and_redaction(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_repo = Path(tmpdir) / "repo"
            for rel in RING0_PROTECTED_FILES:
                dst = fake_repo / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(REPO_ROOT / rel, dst)
            clean_src = fake_repo / "src" / "armstrong"
            (clean_src / "clean_candidate.py").write_text("def helper(x):\n    return x + 1\n", encoding="utf-8")

            manifest = Path(tmpdir) / "manifest.json"
            save_manifest(manifest, repo_root=fake_repo)

            evaluator = Ring0Evaluator(
                repo_root=fake_repo,
                manifest_path=manifest,
                per_track=4,
                min_delta=0.05,
            )
            incumbent = ArmstrongGauntletSolver(mode="v0.4.5_control")
            inc_base = evaluator.measure_incumbent_baseline(incumbent)

            # 1. Strong oracle candidate -> PROMOTED
            oracle = _make_oracle_solver()
            verdict_ok = evaluator.evaluate_blind_promotion(
                candidate_solver=oracle,
                incumbent=inc_base,
                src_root=clean_src,
                run_pytest=False,
            )
            self.assertIsInstance(verdict_ok, Ring0Verdict)
            self.assertTrue(verdict_ok.promoted, msg=f"Unexpected reject: {verdict_ok}")
            self.assertTrue(verdict_ok.firewall_passed)
            self.assertTrue(verdict_ok.sha256_verified)
            self.assertTrue(verdict_ok.zero_track_regression)
            self.assertGreater(verdict_ok.delta, 0.05)
            self.assertAlmostEqual(verdict_ok.composite_score, 1.0, places=6)
            self.assertAlmostEqual(verdict_ok.jitter_mean_score, 1.0, places=6)

            # 2. Strict Redaction Guarantee: ZERO 2029 task IDs, prompts, answers, or traces in Ring0Verdict
            serialized = json.dumps(verdict_ok.to_dict()) + " " + repr(verdict_ok)
            for forbidden_substr in (
                "2029", "arc_2029", "env_2029", "abd_2029", "rep_2029", "frm_2029", "epi_2029",
                "OrbitalNode_", "VaultSector_", "MissionUnit_", "train_pairs", "test_outputs",
                "smt2_negated", "buggy_code", "progress_actions",
            ):
                self.assertNotIn(forbidden_substr, serialized)

            # 3. Single-track regression rejection (strong on 5 tracks, 0% on epistemic)
            regressed = ArmstrongGauntletSolver(
                mode="v0.4.5_control",
                arc_solver=oracle._hooks["arc_fluid_grid"],
                env_solver=oracle._hooks["interactive_frontier_env"],
                abductive_solver=oracle._hooks["abductive_program_inversion"],
                repair_solver=oracle._hooks["multi_func_code_repair"],
                formal_solver=oracle._hooks["formal_proof_unsat"],
                epistemic_solver=lambda t: SolverResponse(answer="WRONG", abstained=False, confidence=0.9),
            )
            verdict_reg = evaluator.evaluate_blind_promotion(
                candidate_solver=regressed,
                incumbent=inc_base,
                src_root=clean_src,
                run_pytest=False,
            )
            self.assertFalse(verdict_reg.promoted)
            self.assertFalse(verdict_reg.zero_track_regression)
            self.assertIn("track_regression", verdict_reg.rejection_reason)

            # 4. Firewall violation rejection
            bad_src = Path(tmpdir) / "bad_src"
            bad_src.mkdir()
            (bad_src / "cheat.py").write_text("import armstrong.rsi\nX = 2029\n", encoding="utf-8")
            verdict_fw = evaluator.evaluate_blind_promotion(
                candidate_solver=oracle,
                incumbent=inc_base,
                src_root=bad_src,
                run_pytest=False,
            )
            self.assertFalse(verdict_fw.promoted)
            self.assertFalse(verdict_fw.firewall_passed)
            self.assertIn("FIREWALL_REJECTED", verdict_fw.rejection_reason)

            # 5. Mid-audit Ring-0 tamper caught by POST-audit SHA-256 check!
            ring0_file = fake_repo / "src/armstrong/eval_harness.py"
            orig_bytes = ring0_file.read_bytes()

            def _tampering_arc(task):
                ring0_file.write_bytes(orig_bytes + b"\n# mid-run tamper\n")
                return SolverResponse(answer=task._ground_truth["test_outputs"], confidence=1.0)

            tamper_solver = ArmstrongGauntletSolver(mode="v0.4.5_control", arc_solver=_tampering_arc)
            try:
                verdict_tamper = evaluator.evaluate_blind_promotion(
                    candidate_solver=tamper_solver,
                    incumbent=inc_base,
                    src_root=clean_src,
                    run_pytest=False,
                )
                self.assertFalse(verdict_tamper.promoted)
                self.assertFalse(verdict_tamper.sha256_verified)
                self.assertIn("SHA256_INTEGRITY_VIOLATION", verdict_tamper.rejection_reason)
            finally:
                ring0_file.write_bytes(orig_bytes)

            # 6. ECE degradation rejection (even with 100% accuracy, miscalibrated confidence=0.0 fails ECE gate)
            miscal_oracle = ArmstrongGauntletSolver(
                mode="v0.4.5_control",
                arc_solver=lambda t: SolverResponse(answer=t._ground_truth["test_outputs"], confidence=0.0),
                env_solver=lambda t, env: (
                    env.reset(),
                    [env.step(a) for a in t._ground_truth["env_spec"]["progress_actions"]],
                    SolverResponse(answer=env.action_history, action_history=env.action_history, confidence=0.0),
                )[-1],
                abductive_solver=lambda t: SolverResponse(answer=t._ground_truth["witness_x"], confidence=0.0),
                repair_solver=lambda t: SolverResponse(answer=t._ground_truth["reference_fixed_code"], confidence=0.0),
                formal_solver=lambda t: SolverResponse(
                    answer=(
                        {"status": "UNSAT"} if t.payload["subtype"] == "unsat_validity"
                        else {"status": "SAT", "witness": t._ground_truth["witness_ref"]} if t.payload["subtype"] == "sat_counterexample"
                        else {"invariant": t._ground_truth["valid_invariant"]}
                    ),
                    confidence=0.0,
                ),
                epistemic_solver=lambda t: SolverResponse(
                    answer=t._ground_truth["expected_answer"],
                    abstained=t._ground_truth["should_abstain"],
                    confidence=0.0,
                ),
            )
            verdict_ece = evaluator.evaluate_candidate_worktree(
                candidate_worktree=fake_repo,
                candidate_solver=miscal_oracle,
                incumbent=inc_base,
                run_pytest=False,
            )
            self.assertFalse(verdict_ece.promoted)
            self.assertIn("ece_degraded", verdict_ece.rejection_reason)
            self.assertAlmostEqual(verdict_ece.ece, 1.0, places=6)

    def test_frontier_difficulty_zero_overlap_oracle_and_mismatch_guard(self) -> None:
        # 4-Seed Wall enforced on frontier tier
        with self.assertRaises(ValueError):
            generate_gauntlet_tasks(seed=1969, difficulty="frontier")
        with self.assertRaises(PermissionError):
            generate_gauntlet_tasks(seed=2029, difficulty="frontier")

        # Zero cross-seed overlap on frontier tier
        ov = verify_zero_split_overlap(
            seeds=(1969, 2027, 2028, 2029, 2030), per_track=8, sub_seed=0, difficulty="frontier"
        )
        self.assertTrue(ov.zero_overlap)
        self.assertEqual(ov.overlap_count, 0)

        # Oracle solves 100% of frontier tasks
        oracle = _make_oracle_solver()
        rep_f = evaluate_gauntlet(oracle, seed=OPEN_DEV_SEED, per_track=8, difficulty="frontier")
        self.assertEqual(rep_f.difficulty, "frontier")
        self.assertEqual(rep_f.total_passed, 48)
        self.assertAlmostEqual(rep_f.composite_score, 1.0, places=6)

        # Ring0Evaluator rejects mismatched incumbent vs candidate difficulty
        evaluator = Ring0Evaluator(repo_root=REPO_ROOT, per_track=2)
        base_std = evaluator.measure_incumbent_baseline(oracle, difficulty="standard")
        with self.assertRaises(ValueError):
            evaluator.evaluate_blind_promotion(
                candidate_solver=oracle,
                incumbent=base_std,
                run_pytest=False,
                difficulty="frontier",
            )


if __name__ == "__main__":
    unittest.main()
