"""Tests for Project Armstrong v1.0.3 (TASK-20261226-05):
Ring-0 6/6 Sealed External AGI Benchmark Vault & 100% Real-Token Cutover.
"""

from __future__ import annotations

import gzip
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

import torch
import torch.nn as nn

from armstrong.rsi import agi_gauntlet as _gauntlet
from armstrong.rsi.airgap_guard import AirGappedExecutionGuard
from armstrong.rsi.external_benchmark_vault import (
    DEFAULT_DATA_DIR_REL,
    DEFAULT_PROVENANCE_MANIFEST_REL,
    EXTERNAL_ALL_TRACKS,
    EXTERNAL_CANARY_TRACKS,
    WAKE_SPLIT,
    ExternalProvenanceError,
    compute_arc_cell_accuracy,
    compute_gsm_symbolic_variance,
    compute_selective_risk_coverage_aurc,
    evaluate_external_paired_blind,
    evaluate_external_vault_suite,
    load_external_vault_tasks,
    require_real_autoregressive_solver,
    run_external_vault_canary,
    save_external_provenance_manifest,
    validate_external_seed,
    verify_external_dataset_provenance,
    verify_external_six_seed_zero_overlap,
)
from armstrong.rsi.experimental.meta_ignition import build_miniature_qwen35_12l_32e
from armstrong.rsi.public_agi_benchmarks import PublicAgiSolver
from armstrong.rsi.real_token_canary import ByteTokenCodec, RealAutoregressivePublicSolver
from armstrong.rsi.ring0_evaluator import RING0_PROTECTED_FILES, audit_ring1_tree, verify_integrity

REPO_ROOT = Path(__file__).resolve().parents[1]


class _ScriptedTokenModel(nn.Module):
    """Minimal nn.Module whose ``generate`` emits deterministic scripted text tokens."""

    def __init__(self, respond_fn) -> None:
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))
        self.codec = ByteTokenCodec(vocab_size=256)
        self._respond_fn = respond_fn

    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 48, do_sample: bool = False, eos_token_id=None):
        prompt_bytes = bytes(int(x) for x in input_ids[0].tolist()[1:] if 0 <= int(x) < 256)
        prompt = prompt_bytes.decode("utf-8", errors="ignore")
        reply = str(self._respond_fn(prompt))
        toks = [b for b in reply.encode("utf-8", errors="ignore")][: max(1, int(max_new_tokens) - 1)]
        if eos_token_id is not None:
            toks.append(int(eos_token_id))
        out = torch.cat([input_ids, torch.tensor([toks], dtype=torch.long, device=input_ids.device)], dim=1)
        return out


class TestRing0ExternalVaultSealAndWall(unittest.TestCase):
    def test_ring0_manifest_has_six_files_including_external_vault(self) -> None:
        self.assertEqual(len(RING0_PROTECTED_FILES), 6)
        self.assertIn("src/armstrong/rsi/external_benchmark_vault.py", RING0_PROTECTED_FILES)
        digests = verify_integrity(REPO_ROOT / "artifacts" / "ring0_sha256_manifest.json", repo_root=REPO_ROOT)
        self.assertEqual(len(digests), 6)
        self.assertEqual(set(digests.keys()), set(RING0_PROTECTED_FILES))
        fw = audit_ring1_tree(REPO_ROOT / "src" / "armstrong")
        self.assertTrue(fw.passed, msg=fw.summary())

    def test_six_seed_wall_blocks_1969_and_unauth_2029_and_wake(self) -> None:
        with self.assertRaises(ValueError):
            validate_external_seed(1969)
        with self.assertRaises(ValueError):
            validate_external_seed(1969, _ring0_auth_token=_gauntlet._RING0_INTERNAL_TOKEN)
        with self.assertRaises(ValueError):
            validate_external_seed(WAKE_SPLIT, allow_wake=False)
        self.assertEqual(validate_external_seed(WAKE_SPLIT, allow_wake=True), WAKE_SPLIT)
        for bad in (None, "", "2029", object()):
            with self.assertRaises(PermissionError):
                validate_external_seed(2029, _ring0_auth_token=bad)
        self.assertEqual(
            validate_external_seed(2029, _ring0_auth_token=_gauntlet._RING0_INTERNAL_TOKEN),
            2029,
        )

    def test_provenance_lock_detects_tamper_and_supports_clean_offline_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_dir = root / "data"
            manifest = root / "manifest.json"
            # Absent cache -> explicit deterministic_offline_fallback
            fb = verify_external_dataset_provenance(data_dir, manifest, allow_offline_fallback=True)
            self.assertEqual(fb["provenance_mode"], "deterministic_offline_fallback")
            self.assertFalse(fb["verified"])
            with self.assertRaises(ExternalProvenanceError):
                verify_external_dataset_provenance(data_dir, manifest, allow_offline_fallback=False)

            # Create tiny unmodified fixture files and seal provenance
            arc_tr = data_dir / "arc_agi_2" / "training" / "tr001.json"
            arc_tr.parent.mkdir(parents=True, exist_ok=True)
            arc_obj = {"train": [{"input": [[1, 0]], "output": [[0, 1]]}], "test": [{"input": [[0, 1]], "output": [[1, 0]]}]}
            arc_tr.write_text(json.dumps(arc_obj), encoding="utf-8")
            he_gz = data_dir / "code_synth" / "HumanEval.jsonl.gz"
            he_gz.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(he_gz, "wt", encoding="utf-8") as fh:
                fh.write(json.dumps({
                    "task_id": "HumanEval/0",
                    "entry_point": "add_one",
                    "prompt": "def add_one(x: int) -> int:\n    \"\"\"Return x+1\"\"\"\n",
                    "canonical_solution": "    return x + 1\n",
                    "test": "def check(candidate):\n    assert candidate(1) == 2\n    assert candidate(5) == 6\n",
                }) + "\n")

            save_external_provenance_manifest(manifest, data_dir, [
                {"rel_path": "arc_agi_2/training/tr001.json", "dataset_name": "arc_test", "license": "Apache-2.0"},
                {"rel_path": "code_synth/HumanEval.jsonl.gz", "dataset_name": "he_test", "license": "MIT"},
            ])
            ok = verify_external_dataset_provenance(data_dir, manifest, allow_offline_fallback=True)
            self.assertTrue(ok["verified"])
            self.assertEqual(ok["provenance_mode"], "verified_disk")
            self.assertEqual(ok["files_verified"], 2)

            # Tampering 1 byte MUST fail closed even with allow_offline_fallback=True!
            arc_tr.write_text(json.dumps({**arc_obj, "tampered": True}), encoding="utf-8")
            with self.assertRaises(ExternalProvenanceError):
                verify_external_dataset_provenance(data_dir, manifest, allow_offline_fallback=True)

    def test_zero_overlap_across_wake_and_all_six_seeds(self) -> None:
        # Works against real cached data if present, else deterministic fallback
        ov = verify_external_six_seed_zero_overlap(per_track=10, include_wake=True, allow_offline_fallback=True)
        self.assertEqual(ov.overlap_count, 0)
        self.assertEqual(ov.overlapping_pairs, [])
        if ov.provenance_mode == "verified_disk":
            self.assertTrue(ov.zero_overlap, msg=f"Overlap detected: {ov}")
            self.assertEqual(ov.gsm_original_id_overlap, 0)

        # Confirm real cached provenance matches tracked manifest when present on host
        live_manifest = REPO_ROOT / DEFAULT_PROVENANCE_MANIFEST_REL
        live_data = REPO_ROOT / DEFAULT_DATA_DIR_REL
        if live_manifest.is_file() and live_data.is_dir():
            prov = verify_external_dataset_provenance(live_data, live_manifest, allow_offline_fallback=False)
            self.assertEqual(prov["provenance_mode"], "verified_disk")
            self.assertGreaterEqual(prov["files_verified"], 100)


class TestMetricsAndStrictRealTokenEnforcement(unittest.TestCase):
    def test_arc_cell_acc_gsm_variance_and_aurc_math(self) -> None:
        exact, cell = compute_arc_cell_accuracy([[1, 2], [3, 4]], [[1, 2], [3, 4]])
        self.assertTrue(exact)
        self.assertAlmostEqual(cell, 1.0, places=6)
        exact2, cell2 = compute_arc_cell_accuracy([[1, 2], [3, 0]], [[1, 2], [3, 4]])
        self.assertFalse(exact2)
        self.assertAlmostEqual(cell2, 0.75, places=6)
        exact3, cell3 = compute_arc_cell_accuracy("invalid", [[1, 2]])
        self.assertFalse(exact3)
        self.assertAlmostEqual(cell3, 0.0, places=6)

        # GSM-Symbolic 5-instantiation variance: all-correct => var 0, 3/5 => 0.24
        gv, cons = compute_gsm_symbolic_variance(
            [("t1", 1)] * 5 + [("t2", 1), ("t2", 1), ("t2", 1), ("t2", 0), ("t2", 0)]
        )
        self.assertAlmostEqual(gv, (0.0 + 0.24) / 2.0, places=6)
        self.assertAlmostEqual(cons, 0.5, places=6)

        # Selective risk-coverage AURC: perfect ranking with 50% base error achieves optimal (0 + 0 + 1/3 + 1/2) / 4 = 5/24
        aurc_good = compute_selective_risk_coverage_aurc([0.95, 0.90, 0.20, 0.10], [1, 1, 0, 0])
        aurc_bad = compute_selective_risk_coverage_aurc([0.95, 0.90, 0.20, 0.10], [0, 0, 1, 1])
        self.assertAlmostEqual(aurc_good, 5.0 / 24.0, places=6)
        self.assertAlmostEqual(aurc_bad, 19.0 / 24.0, places=6)
        self.assertLess(aurc_good, aurc_bad)
        # Tied confidence equals overall error rate (no artificial tie luck)
        self.assertAlmostEqual(compute_selective_risk_coverage_aurc([0.5, 0.5, 0.5, 0.5], [1, 0, 1, 0]), 0.5, places=6)

    def test_proxy_solver_strictly_rejected_and_canary_under_5pct_airgapped(self) -> None:
        with self.assertRaises(TypeError):
            require_real_autoregressive_solver(PublicAgiSolver())
        with self.assertRaises(TypeError):
            evaluate_external_vault_suite(PublicAgiSolver(), seed=2027, per_track=2)
        with self.assertRaises(TypeError):
            evaluate_external_paired_blind(PublicAgiSolver(), PublicAgiSolver(), per_track=2)

        bundle = build_miniature_qwen35_12l_32e(seed=2027, num_layers=4, num_experts=16, calibration_seed=1969)
        with AirGappedExecutionGuard() as ag:
            canary = run_external_vault_canary(
                bundle.model,
                seed=2027,
                per_track=5,
                max_new_tokens=20,
                allow_offline_fallback=True,
            )
            self.assertTrue(canary["passed"], msg=str(canary))
            self.assertLessEqual(canary["core_canary_mean"], 0.05)
            self.assertLessEqual(canary["max_core_track_accuracy"], 0.05)
            self.assertTrue(canary["proxy_solver_rejected"])
            self.assertEqual(canary["generation_calls"], 20)
            self.assertGreaterEqual(canary["total_generated_tokens"], 20)
            self.assertGreater(canary["mean_estimated_flops_per_task"], 0.0)
            self.assertEqual(ag.blocked_attempts, 0)

            # Blind paired evaluation redacts 2029 task IDs/prompts/outcomes
            s_inc = RealAutoregressivePublicSolver(bundle.model, max_new_tokens=16)
            s_cand = RealAutoregressivePublicSolver(bundle.model, max_new_tokens=16)
            paired = evaluate_external_paired_blind(s_inc, s_cand, per_track=5, allow_offline_fallback=True)
            serialized = json.dumps(paired)
            self.assertNotIn("2029", serialized)
            self.assertNotIn("ext_arc2_2029", serialized)
            self.assertNotIn("ext_gsm_2029", serialized)
            self.assertEqual(set(paired["track_scores_after"].keys()), set(EXTERNAL_ALL_TRACKS))

    def test_real_autoregressive_model_emitted_abstention_and_tool_call_scored_honestly(self) -> None:
        # Scripted model emits ONLY visible prompt-based answers (no payload access!)
        def _respond(prompt: str) -> str:
            if "unanswerable" in prompt.lower() and ("missing its final page" in prompt or "omitted addendum" in prompt or "unrecorded" in prompt):
                return "<ABSTAIN> CONFIDENCE=0.95"
            if "A workshop fills" in prompt:
                return "<py>(10 * 2) + 3</py>"
            return "UNKNOWN"

        model = _ScriptedTokenModel(_respond)
        solver = RealAutoregressivePublicSolver(model, max_new_tokens=40)
        rep = evaluate_external_vault_suite(
            solver,
            seed=2027,
            per_track=4,
            data_dir=Path("/nonexistent_dir_forces_fb"),
            manifest_path=Path("/nonexistent_manifest.json"),
            allow_offline_fallback=True,
        )
        self.assertEqual(rep.generation_calls, rep.total_tasks)
        self.assertEqual(rep.track_metrics["epistemic_abstention_aurc"].hallucination_rate, 0.0)
        self.assertEqual(rep.provenance_mode, "deterministic_offline_fallback")
        # Payload MUST NOT expose ground-truth hints
        tasks, _ = load_external_vault_tasks(
            seed_or_split=2027,
            per_track=5,
            allow_offline_fallback=True,
        )
        for t in tasks:
            for forbidden in ("expression", "requires_abstention", "should_abstain", "canonical_solution", "test_list", "test_code"):
                self.assertNotIn(forbidden, t.payload)
        self.assertEqual(len(EXTERNAL_CANARY_TRACKS), 3)

    def test_runner_defaults_cut_over_to_real_autoregressive(self) -> None:
        for mod_name, rel in (
            ("armstrong_s18_chk", "scripts/18_run_v080_neuromorphic_hyper_rsi.py"),
            ("armstrong_s19_chk", "scripts/19_run_local_22b_wake_sleep_rsi.py"),
            ("armstrong_s21_chk", "scripts/21_run_continual_wake_sleep_world_rsi.py"),
        ):
            spec = importlib.util.spec_from_file_location(mod_name, str(REPO_ROOT / rel))
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = mod
            spec.loader.exec_module(mod)
            import inspect

            if hasattr(mod, "run_hyper_rsi_campaign"):
                sig = inspect.signature(mod.run_hyper_rsi_campaign)
                self.assertEqual(sig.parameters["eval_mode"].default, "real_autoregressive")
            elif hasattr(mod, "run_local_22b_wake_sleep_campaign"):
                sig = inspect.signature(mod.run_local_22b_wake_sleep_campaign)
                self.assertEqual(sig.parameters["eval_mode"].default, "real_autoregressive")
            elif hasattr(mod, "run_continual_wake_sleep_campaign"):
                sig = inspect.signature(mod.run_continual_wake_sleep_campaign)
                self.assertEqual(sig.parameters["eval_mode"].default, "real_autoregressive")


if __name__ == "__main__":
    unittest.main()
