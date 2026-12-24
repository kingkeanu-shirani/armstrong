"""
Project Armstrong — Phase-2 Track D Wildcard Mechanisms Test & Kill-or-Keep Ablation Suite.

Validates all three falsifiable Track D frontier mechanisms:
  - W1: ConformalEpistemicCalibrator (CP-Router split-conformal + HippoRAG/symbolic falsifiability)
  - W2: VarentropyDeepConfGate + SymbolicAbductiveRepairEngine (optillm + CrossHair + ABPR)
  - W3: AdaptiveBucketAndDraftFilter (BES anti-reward-hacking + ShinkaEvolve MAD + MTP draft filter)

Runs automated head-to-head Kill-or-Keep ablations against ``v0.4.5_control`` strictly
on ``OPEN_DEV_SEED=2027`` and ``CALIBRATION_VAL_SEED=2028`` (never accessing blind holdout).
"""

from __future__ import annotations

from pathlib import Path
import time
import unittest

import torch

from armstrong.rsi.agi_gauntlet import (
    ALL_TRACKS,
    CALIBRATION_VAL_SEED,
    OPEN_DEV_SEED,
    ArmstrongGauntletSolver,
    SolverResponse,
    evaluate_gauntlet,
    generate_gauntlet_tasks,
)
from armstrong.rsi.ring0_evaluator import audit_ring1_tree
from armstrong.runtime.wildcard_mechanisms import (
    AdaptiveBucketAndDraftFilter,
    ConformalEpistemicCalibrator,
    PlattAndIsotonicCalibrator,
    SymbolicAbductiveRepairEngine,
    VarentropyDeepConfGate,
    build_wildcard_solver_bundle,
    compute_calibration_metrics,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestWildcard1ConformalEpistemic(unittest.TestCase):
    def test_split_conformal_quantile_and_fbe_entropy(self) -> None:
        scores = [0.05, 0.10, 0.12, 0.18, 0.25, 0.30, 0.40, 0.55, 0.70]
        # n=9, alpha=0.10 -> ceil(10 * 0.90) = 9 -> index 8 -> 0.70
        q90 = ConformalEpistemicCalibrator.compute_split_conformal_quantile(scores, alpha=0.10)
        self.assertAlmostEqual(q90, 0.70, places=6)
        # alpha=0.20 -> ceil(10 * 0.80) = 8 -> index 7 -> 0.55
        q80 = ConformalEpistemicCalibrator.compute_split_conformal_quantile(scores, alpha=0.20)
        self.assertAlmostEqual(q80, 0.55, places=6)

        h_sharp = ConformalEpistemicCalibrator.compute_fbe_entropy([0.99, 0.01])
        h_flat = ConformalEpistemicCalibrator.compute_fbe_entropy([0.50, 0.50])
        self.assertLess(h_sharp, 0.15)
        self.assertAlmostEqual(h_flat, 1.0, places=5)

    def test_platt_and_isotonic_reduce_overconfident_ece_and_brier(self) -> None:
        raw_probs = [0.92, 0.90, 0.88, 0.85, 0.82, 0.80, 0.75, 0.72, 0.65, 0.60, 0.55, 0.50]
        outcomes = [1, 1, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0]
        raw_ece, raw_brier = compute_calibration_metrics(raw_probs, outcomes)

        cal = PlattAndIsotonicCalibrator().fit(raw_probs, outcomes)
        self.assertTrue(cal.fitted)
        cal_probs = [cal.predict(p) for p in raw_probs]
        cal_ece, cal_brier = compute_calibration_metrics(cal_probs, outcomes)

        self.assertLess(cal_brier, raw_brier)
        self.assertLess(cal_ece, raw_ece)

    def test_symbolic_system_falsifiability_contradiction_and_free_vars(self) -> None:
        # Impossible arithmetic contradiction
        st_contra, sol_c, _ = ConformalEpistemicCalibrator.check_symbolic_system_consistency(
            ["x + y == 5", "x + y == 11"], ["x", "y"]
        )
        self.assertEqual(st_contra, "CONTRADICTORY")
        self.assertIsNone(sol_c)

        # Underdetermined free-variable system
        st_under, sol_u, _ = ConformalEpistemicCalibrator.check_symbolic_system_consistency(
            ["2*x + 3*y == 12"], ["x", "y"]
        )
        self.assertEqual(st_under, "UNDERDETERMINED")
        self.assertIsNone(sol_u)

        # Unique solvable system
        st_ok, sol_ok, _ = ConformalEpistemicCalibrator.check_symbolic_system_consistency(
            ["x + y == 10", "x - y == 4"], ["x", "y"]
        )
        self.assertEqual(st_ok, "UNIQUE_SOLVABLE")
        self.assertIsNotNone(sol_ok)
        assert sol_ok is not None
        self.assertAlmostEqual(sol_ok["x"], 7.0, places=6)
        self.assertAlmostEqual(sol_ok["y"], 3.0, places=6)

    def test_conformal_router_calibrated_on_2028_lifts_2027_epistemic(self) -> None:
        w1 = ConformalEpistemicCalibrator(alpha=0.10, response_factory=SolverResponse)

        # Fit calibration strictly using held-out seed=2028 epistemic records + synthetic negative calibration traces
        val_tasks = generate_gauntlet_tasks(
            seed=CALIBRATION_VAL_SEED, per_track=8, tracks=("epistemic_nociception_traps",)
        )
        cal_confs, cal_outs, cal_ghosts, cal_routes = [], [], [], []
        for task in val_tasks:
            resp = w1.solve_epistemic_task(task)
            cal_confs.append(resp.confidence)
            # Determine calibration correctness via public report outcome matching
            gt = task._ground_truth
            if gt["should_abstain"]:
                ok = 1.0 if resp.abstained else 0.0
            else:
                ok = 1.0 if (not resp.abstained and str(resp.answer).strip() == str(gt["expected_answer"]).strip()) else 0.0
            cal_outs.append(ok)
            cal_ghosts.append(0.85 if resp.abstained else 0.25)
            cal_routes.append(resp.metadata.get("audit_status", "UNCERTAIN"))

        fit_stats = w1.fit_calibration(cal_confs, cal_outs, ghost_masses=cal_ghosts, routes=cal_routes)
        self.assertGreater(fit_stats["conformal_quantile"], 0.0)
        self.assertLess(fit_stats["calibrated_brier"], 0.05)

        # Evaluate on OPEN_DEV_SEED=2027
        ctrl = ArmstrongGauntletSolver(mode="v0.4.5_control")
        w1_solver = ArmstrongGauntletSolver(mode="v0.4.5_control", epistemic_solver=w1.solve_epistemic_task)

        rep_ctrl = evaluate_gauntlet(ctrl, seed=OPEN_DEV_SEED, per_track=8, tracks=("epistemic_nociception_traps",))
        rep_w1 = evaluate_gauntlet(w1_solver, seed=OPEN_DEV_SEED, per_track=8, tracks=("epistemic_nociception_traps",))

        self.assertEqual(rep_w1.track_scores["epistemic_nociception_traps"], 1.0)
        self.assertGreater(rep_w1.track_scores["epistemic_nociception_traps"], rep_ctrl.track_scores["epistemic_nociception_traps"])
        self.assertLess(rep_w1.ece, rep_ctrl.ece * 0.35)
        self.assertLess(rep_w1.brier, rep_ctrl.brier * 0.10)


class TestWildcard2VarentropyAndSymbolicEngine(unittest.TestCase):
    def test_varentropy_deepconf_gate_4_quadrants_and_early_pruning(self) -> None:
        gate = VarentropyDeepConfGate(
            entropy_high=1.5,
            varentropy_fork=1.2,
            deepconf_top_k=4,
            deepconf_window=3,
            prune_threshold=1.2,
        )
        vocab = 32
        # Construct 4 distinct token logit archetypes:
        #  0: GREEDY (one sharp peak -> low H, low V, high C_t)
        greedy = torch.full((vocab,), -10.0)
        greedy[0] = 6.0
        #  1: CLARIFY (near-uniform over all 32 tokens -> high H ~5 bits, low V ~0)
        clarify = torch.zeros((vocab,))
        #  2: TARGETED_FORK (one dominant 0.72 mass + thin long tail -> moderate H, high V)
        fork = torch.full((vocab,), -3.0)
        fork[0] = 1.4
        #  3: EXPLORE_BRANCH (bimodal split + broad noisy tail -> high H, high V)
        explore = torch.full((vocab,), -2.2)
        explore[0] = 1.8
        explore[1] = 1.7
        explore[2] = 0.9

        # Batch of 2 traces of length 4:
        # Trace 0: confident greedy trace (should NOT prune)
        # Trace 1: flat uncertain trace (low DeepConf C_lowest -> SHOULD prune unless tool-protected)
        trace_confident = torch.stack([greedy, greedy, fork, greedy], dim=0)
        trace_uncertain = torch.stack([clarify, clarify, clarify, explore], dim=0)
        logits = torch.stack([trace_confident, trace_uncertain], dim=0)  # [2, 4, 32]

        out = gate(logits)
        self.assertEqual(tuple(out.entropy_bits.shape), (2, 4))
        self.assertEqual(tuple(out.varentropy.shape), (2, 4))
        self.assertEqual(tuple(out.deepconf_lowest_group.shape), (2,))

        # Greedy position must have low H and quadrant 0
        self.assertEqual(int(out.quadrant_ids[0, 0].item()), 0)
        self.assertLess(float(out.entropy_bits[0, 0].item()), 0.2)
        # Clarify position must have high H (~5 bits), low V (~0), quadrant 1
        self.assertEqual(int(out.quadrant_ids[1, 0].item()), 1)
        self.assertGreater(float(out.entropy_bits[1, 0].item()), 4.5)
        self.assertLess(float(out.varentropy[1, 0].item()), 0.1)
        # Fork/Explore positions must have elevated varentropy
        self.assertGreater(float(out.varentropy[0, 2].item()), 1.2)
        self.assertTrue(bool(out.should_fork[0, 2].item()))

        # DeepConf: confident trace has higher C_lowest than uncertain trace
        self.assertGreater(
            float(out.deepconf_lowest_group[0].item()),
            float(out.deepconf_lowest_group[1].item()),
        )

        # Warmup threshold calibration & tool-call protection
        tau = gate.calibrate_warmup_threshold(logits, percentile=50.0)
        self.assertGreater(tau, 0.0)
        out_unprotected = gate(logits)
        self.assertFalse(bool(out_unprotected.should_prune[0].item()))
        self.assertTrue(bool(out_unprotected.should_prune[1].item()))

        out_protected = gate(logits, has_tool_call_mask=torch.tensor([False, True]))
        self.assertFalse(bool(out_protected.should_prune[1].item()))

    def test_symbolic_abductive_and_repair_engine_100pct_on_2027(self) -> None:
        w2 = SymbolicAbductiveRepairEngine(response_factory=SolverResponse)
        solver = ArmstrongGauntletSolver(
            mode="v0.4.5_control",
            abductive_solver=w2.solve_abductive_task,
            repair_solver=w2.solve_repair_task,
        )
        rep = evaluate_gauntlet(
            solver,
            seed=OPEN_DEV_SEED,
            per_track=8,
            tracks=("abductive_program_inversion", "multi_func_code_repair"),
        )
        self.assertEqual(rep.track_scores["abductive_program_inversion"], 1.0)
        self.assertEqual(rep.track_scores["multi_func_code_repair"], 1.0)
        self.assertLess(rep.ece, 0.05)
        self.assertLess(rep.brier, 0.01)


class TestWildcard3BucketRankerAndDraftFilter(unittest.TestCase):
    def test_bes_anti_reward_hacking_monotonicity_and_mad_scale_invariance(self) -> None:
        w3 = AdaptiveBucketAndDraftFilter(bucket_precision=0.125, bw_safety=0.01, mad_lambda=2.5)

        # Adversarial reward-hacking test:
        # cand_low_hack has lower raw exact solves (0.375) but maximal dense shaping (bw=1.0).
        # Naive additive shaping `raw + 0.30 * bw` gives 0.675 > 0.50 (reward hacked!).
        # BES bucket interpolation MUST strictly keep cand_high_clean > cand_low_hack!
        candidates = [
            {"id": "cand_high_clean", "raw_score": 0.500, "dense_bw": 0.00, "children_count": 0},
            {"id": "cand_low_hack", "raw_score": 0.375, "dense_bw": 1.00, "children_count": 0},
            {"id": "cand_mid_zero", "raw_score": 0.375, "dense_bw": 0.20, "children_count": 4},
            {"id": "cand_top", "raw_score": 0.625, "dense_bw": 0.10, "children_count": 1},
        ]
        ranked = w3.rank_candidates(candidates)
        self.assertTrue(w3.verify_bucket_monotonicity(ranked))
        order = [r.candidate_id for r in ranked]
        self.assertEqual(order, ["cand_top", "cand_high_clean", "cand_low_hack", "cand_mid_zero"])

        by_id = {r.candidate_id: r for r in ranked}
        self.assertGreater(by_id["cand_high_clean"].effective_score, by_id["cand_low_hack"].effective_score)
        # Child penalty: cand_low_hack (children=0) gets higher selection prob than cand_mid_zero (children=4)
        self.assertGreater(by_id["cand_low_hack"].selection_prob, by_id["cand_mid_zero"].selection_prob)

        # ShinkaEvolve MAD scale invariance: multiplying scores by 1000x preserves exact probabilities
        effs = [r.effective_score for r in ranked]
        kids = [r.children_count for r in ranked]
        p1 = w3.compute_shinka_mad_parent_probs(effs, kids)
        p2 = w3.compute_shinka_mad_parent_probs([e * 1000.0 + 42.0 for e in effs], kids)
        for a, b in zip(p1, p2):
            self.assertAlmostEqual(a, b, places=6)

        # Deterministic local-RNG sampling
        s1 = [c.candidate_id for c in w3.sample_parents(ranked, num_parents=2, seed=2027)]
        s2 = [c.candidate_id for c in w3.sample_parents(ranked, num_parents=2, seed=2027)]
        self.assertEqual(s1, s2)

    def test_speculative_draft_filter_kl_vs_varentropy_vs_aggressive_skip(self) -> None:
        w3 = AdaptiveBucketAndDraftFilter(tau_kl=0.35, tau_varentropy=1.1, tau_entropy=1.6)
        vocab = 24
        gen = torch.Generator()
        gen.manual_seed(2027)

        # Build 6 sequences of length 12:
        # - Positions 0..7: easy reflex tokens (main & draft agree sharply)
        # - Positions 8..11: high-varentropy reasoning bifurcation tokens where draft picks wrong branch
        #   with moderate KL (catches tau_kl weakness & aggressive_skip failure!)
        main_logits = torch.zeros((6, 12, vocab))
        draft_logits = torch.zeros((6, 12, vocab))

        for b in range(6):
            for t in range(8):
                base = torch.full((vocab,), -6.0)
                base[t % vocab] = 5.0
                noise = torch.randn((vocab,), generator=gen) * 0.05
                main_logits[b, t] = base + noise
                draft_logits[b, t] = base + torch.randn((vocab,), generator=gen) * 0.05
            for t in range(8, 12):
                # High-varentropy bifurcation: main slightly favors token 0 over token 1 with noisy tail;
                # draft flips preference to token 1 while keeping KL relatively small (~0.25-0.45)
                m_vec = torch.full((vocab,), -3.2)
                m_vec[0] = 1.65
                m_vec[1] = 1.15
                d_vec = torch.full((vocab,), -3.2)
                d_vec[0] = 1.05
                d_vec[1] = 1.65
                main_logits[b, t] = m_vec
                draft_logits[b, t] = d_vec

        rep_kl = w3.evaluate_speculative_drafts(main_logits, draft_logits, policy="tau_kl")
        rep_var = w3.evaluate_speculative_drafts(main_logits, draft_logits, policy="tau_varentropy")
        rep_joint = w3.evaluate_speculative_drafts(main_logits, draft_logits, policy="joint_kl_varentropy")
        rep_agg = w3.evaluate_speculative_drafts(main_logits, draft_logits, policy="aggressive_skip")

        # Joint (KL + varentropy) MUST block bifurcation false accepts far better than aggressive_skip & tau_kl
        self.assertGreater(rep_agg.false_accept_rate, rep_joint.false_accept_rate)
        self.assertGreater(rep_agg.bifurcation_miss_rate, rep_joint.bifurcation_miss_rate)
        self.assertGreaterEqual(rep_joint.effective_accuracy, rep_kl.effective_accuracy)
        self.assertGreater(rep_joint.effective_accuracy, rep_agg.effective_accuracy)
        self.assertGreater(rep_joint.compute_saved_fraction, 0.35)
        self.assertGreaterEqual(rep_var.effective_accuracy, rep_agg.effective_accuracy)


class TestHeadToHeadKillOrKeepAblation(unittest.TestCase):
    def test_head_to_head_ablation_2027_and_2028_and_firewall_zero_violations(self) -> None:
        # 1. Ring-0 AST Firewall verification
        fw = audit_ring1_tree(REPO_ROOT / "src" / "armstrong")
        self.assertTrue(fw.passed, msg=fw.summary())
        self.assertEqual(len(fw.violations), 0)

        # 2. Build wildcard bundle wired to SolverResponse
        bundle = build_wildcard_solver_bundle(response_factory=SolverResponse)
        w1: ConformalEpistemicCalibrator = bundle["w1_conformal_epistemic"]
        w2: SymbolicAbductiveRepairEngine = bundle["w2_symbolic_abductive_repair"]
        w3: AdaptiveBucketAndDraftFilter = bundle["w3_bucket_draft_filter"]
        ctrl = ArmstrongGauntletSolver(mode="v0.4.5_control")

        solvers = {
            "v0.4.5_control": ctrl,
            "W1_only": ArmstrongGauntletSolver(
                mode="v0.4.5_control",
                epistemic_solver=w1.solve_epistemic_task,
            ),
            "W2_only": ArmstrongGauntletSolver(
                mode="v0.4.5_control",
                abductive_solver=w2.solve_abductive_task,
                repair_solver=w2.solve_repair_task,
            ),
            "W3_agg_skip": ArmstrongGauntletSolver(
                mode="v0.4.5_control",
                epistemic_solver=w3.wrap_with_speculative_skip_ablation(
                    w1.solve_epistemic_task, ctrl._baseline_epistemic, policy="aggressive_skip"
                ),
                abductive_solver=w3.wrap_with_speculative_skip_ablation(
                    w2.solve_abductive_task, ctrl._baseline_abductive, policy="aggressive_skip"
                ),
                repair_solver=w3.wrap_with_speculative_skip_ablation(
                    w2.solve_repair_task, ctrl._baseline_repair, policy="aggressive_skip"
                ),
            ),
            "W3_conservative": ArmstrongGauntletSolver(
                mode="v0.4.5_control",
                epistemic_solver=w3.wrap_with_speculative_skip_ablation(
                    w1.solve_epistemic_task, ctrl._baseline_epistemic, policy="conservative_joint"
                ),
                abductive_solver=w3.wrap_with_speculative_skip_ablation(
                    w2.solve_abductive_task, ctrl._baseline_abductive, policy="conservative_joint"
                ),
                repair_solver=w3.wrap_with_speculative_skip_ablation(
                    w2.solve_repair_task, ctrl._baseline_repair, policy="conservative_joint"
                ),
            ),
            "W1+W2_combined": ArmstrongGauntletSolver(
                mode="v0.4.5_control",
                epistemic_solver=w1.solve_epistemic_task,
                abductive_solver=w2.solve_abductive_task,
                repair_solver=w2.solve_repair_task,
            ),
        }

        for seed in (OPEN_DEV_SEED, CALIBRATION_VAL_SEED):
            reports = {}
            for name, slv in solvers.items():
                t0 = time.perf_counter()
                rep = evaluate_gauntlet(slv, seed=seed, per_track=8)
                elapsed_s = time.perf_counter() - t0
                reports[name] = (rep, elapsed_s)

            r_ctrl = reports["v0.4.5_control"][0]
            r_w1 = reports["W1_only"][0]
            r_w2 = reports["W2_only"][0]
            r_w3_agg = reports["W3_agg_skip"][0]
            r_w3_cons = reports["W3_conservative"][0]
            r_comb = reports["W1+W2_combined"][0]

            # W1 KEEP checks: massive epistemic accuracy + ECE/Brier lift
            self.assertEqual(r_w1.track_scores["epistemic_nociception_traps"], 1.0)
            self.assertGreater(r_w1.composite_score, r_ctrl.composite_score)
            self.assertLess(
                r_w1.track_metrics["epistemic_nociception_traps"].ece,
                r_ctrl.track_metrics["epistemic_nociception_traps"].ece * 0.25,
            )
            self.assertLess(
                r_w1.track_metrics["epistemic_nociception_traps"].brier,
                r_ctrl.track_metrics["epistemic_nociception_traps"].brier * 0.05,
            )
            self.assertLess(r_w1.brier, r_ctrl.brier)

            # W2 KEEP checks: 100% abductive + 100% multi-func repair + massive ECE/Brier drop
            self.assertEqual(r_w2.track_scores["abductive_program_inversion"], 1.0)
            self.assertEqual(r_w2.track_scores["multi_func_code_repair"], 1.0)
            self.assertGreaterEqual(r_w2.composite_score - r_ctrl.composite_score, 0.24)
            self.assertLess(r_w2.ece, r_ctrl.ece - 0.10)
            self.assertLess(r_w2.brier, r_ctrl.brier - 0.05)

            # W3b aggressive_skip HONEST KILL check: hurts accuracy & calibration vs W1+W2
            self.assertLess(r_w3_agg.composite_score, r_comb.composite_score)
            self.assertGreater(r_w3_agg.ece, r_comb.ece)
            self.assertGreater(r_w3_agg.brier, r_comb.brier)

            # W3b conservative_joint preserves W1+W2 full accuracy & calibration
            self.assertAlmostEqual(r_w3_cons.composite_score, r_comb.composite_score, places=6)
            self.assertAlmostEqual(r_w3_cons.ece, r_comb.ece, places=6)

            # Combined W1+W2: >= +0.30 composite gain, zero per-track regression, strong ECE/Brier drop
            self.assertGreaterEqual(r_comb.composite_score - r_ctrl.composite_score, 0.30)
            self.assertLess(r_comb.ece, r_ctrl.ece - 0.10)
            self.assertLess(r_comb.brier, r_ctrl.brier - 0.10)
            for track in ALL_TRACKS:
                self.assertGreaterEqual(
                    r_comb.track_scores[track],
                    r_ctrl.track_scores[track],
                    msg=f"Regression on {track} for seed={seed}",
                )


if __name__ == "__main__":
    unittest.main()
