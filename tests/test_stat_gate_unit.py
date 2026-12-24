from __future__ import annotations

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

        # Verify against real repo manifest if present, and also round-trip a temp manifest on worktree
        repo_manifest = Path(
            "/home/keanu/.gemini/antigravity/worktrees/armstrong/"
            "project_armstrong_omega_frontier/artifacts/ring0_sha256_manifest.json"
        )
        if repo_manifest.is_file():
            verified = verify_integrity(repo_manifest, repo_root=WORKTREE_ROOT)
            self.assertEqual(len(verified), 4)
        else:
            with tempfile.TemporaryDirectory() as tmpdir:
                m_path = Path(tmpdir) / "ring0_sha256_manifest.json"
                save_manifest(m_path, repo_root=WORKTREE_ROOT)
                verified = verify_integrity(m_path, repo_root=WORKTREE_ROOT)
                self.assertEqual(len(verified), 4)


if __name__ == "__main__":
    unittest.main()
