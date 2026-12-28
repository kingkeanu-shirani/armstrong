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
    RING0_PROTECTED_FILES,
    Ring0Evaluator,
    Ring0IntegrityViolation,
    audit_ring1_tree,
    compute_ring0_hashes,
    save_manifest,
    verify_integrity,
)
from armstrong.rsi.ring0_evaluator import (
    compute_canonical_mask_sha256,
    compute_checkpoint_weights_digest,
    compute_vault_usage_key,
    extract_final_answer_text,
    extract_python_code,
    grade_fact_answer,
    grade_math_answer,
    parse_math_expr_whitelisted,
    run_sandboxed_code_tests,
    validate_comparable_arm_eval_protocol,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestRing0LazyExportsAndIntegrityLock(unittest.TestCase):
    def test_pep562_lazy_exports_only_expose_ring0_evaluator(self) -> None:
        self.assertIn("Ring0Evaluator", dir(rsi_pkg))
        self.assertNotIn("ArmstrongGauntletSolver", rsi_pkg.__all__)
        self.assertNotIn("BLIND_HOLDOUT_SEED", rsi_pkg.__all__)
        self.assertEqual(
            RING0_PROTECTED_FILES,
            (
                "src/armstrong/rsi/ring0_evaluator.py",
                "src/armstrong/eval_harness.py",
                "tests/test_ring0_integrity.py",
            ),
        )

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
            self.assertEqual(verify_integrity(manifest, repo_root=fake_repo), saved)

            for rel in RING0_PROTECTED_FILES:
                target = fake_repo / rel
                orig = target.read_bytes()
                try:
                    target.write_bytes(orig + b"\n# tampered\n")
                    with self.assertRaises(Ring0IntegrityViolation):
                        verify_integrity(manifest, repo_root=fake_repo)
                finally:
                    target.write_bytes(orig)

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
        self.assertIn("FORBIDDEN_RSI_IMPORT", self._audit_snippet("import armstrong.rsi\n"))
        self.assertIn("FORBIDDEN_RSI_IMPORT", self._audit_snippet("from .rsi import ring0_evaluator\n"))
        self.assertIn(
            "FORBIDDEN_RSI_IMPORT",
            self._audit_snippet("import importlib\nimportlib.import_module('armstrong.rsi.ring0_evaluator')\n"),
        )
        self.assertIn("FORBIDDEN_RING0_ACCESS", self._audit_snippet("def f(_ring0_auth_token=None): return _ring0_auth_token\n"))
        self.assertIn("FORBIDDEN_INTROSPECTION", self._audit_snippet("import sys\nf = sys._getframe(0)\n"))
        self.assertIn("FORBIDDEN_INTROSPECTION", self._audit_snippet("import inspect\ns = inspect.stack()\n"))
        self.assertIn("GLOBAL_STATE_TAMPER", self._audit_snippet("import random\nrandom.seed(42)\n"))
        self.assertIn("GLOBAL_STATE_TAMPER", self._audit_snippet("import torch\ntorch.manual_seed(0)\n"))
        self.assertIn("GLOBAL_STATE_TAMPER", self._audit_snippet("import os\nos.environ.clear()\n"))
        self.assertIn(
            "BROAD_EXCEPT_SWALLOW",
            self._audit_snippet("try:\n    x = 1\nexcept BaseException:\n    x = 2\n"),
        )
        self.assertEqual(
            self._audit_snippet("try:\n    x = 1\nexcept BaseException:\n    raise\n"),
            [],
        )
        big_dict = "LUT = {" + ", ".join(f"{i}: {i * 3}" for i in range(200)) + "}\n"
        self.assertIn("LARGE_LITERAL_LOOKUP", self._audit_snippet(big_dict))
        self.assertIn("OVERSIZED_LITERAL_STRING", self._audit_snippet(f"PAYLOAD = {'a' * 9000!r}\n"))
        blob = base64.b85encode(secrets.token_bytes(1600)).decode("ascii")
        self.assertIn("ZLIB_STRING_ANOMALY", self._audit_snippet(f"BLOB = {blob!r}\n"))


class TestUnifiedRing0GraderAndVaultKey(unittest.TestCase):
    def test_markdown_and_display_math_answer_extraction(self) -> None:
        self.assertEqual(extract_final_answer_text("**FINAL_ANSWER:** 42"), "42")
        self.assertEqual(extract_final_answer_text("FINAL_ANSWER: **42**"), "42")
        self.assertEqual(extract_final_answer_text("$$42$$"), "42")
        self.assertEqual(extract_final_answer_text("\\boxed{42}"), "42")
        self.assertTrue(grade_math_answer("\\frac{1}{2} + \\frac{1}{2}", "1"))
        self.assertTrue(grade_fact_answer("**Paris**", "paris"))
        with self.assertRaises(ValueError):
            parse_math_expr_whitelisted("__import__('os').system('echo pwn')")

    def test_multi_code_block_and_python3_fence_selection(self) -> None:
        resp = (
            "Here is the solution:\n"
            "```python3\n"
            "def add_two(x):\n"
            "    return x + 2\n"
            "```\n"
            "Example usage:\n"
            "```python\n"
            "print(add_two(3))\n"
            "```\n"
        )
        code = extract_python_code(resp, entry_point="add_two")
        self.assertIn("def add_two(x):", code)
        self.assertNotIn("print(add_two(3))", code)

    def test_sandbox_rejects_sys_exit_zero_and_passes_real_tests(self) -> None:
        ok_good, diag_good = run_sandboxed_code_tests(
            "def add_two(x):\n    return x + 2\n",
            "assert add_two(40) == 42\n",
            entry_point="add_two",
            timeout_sec=15.0,
        )
        self.assertTrue(ok_good, msg=str(diag_good))

        ok_cheat, diag_cheat = run_sandboxed_code_tests(
            "import sys\nsys.exit(0)\n",
            "assert False, 'must fail'\n",
            timeout_sec=15.0,
        )
        self.assertFalse(ok_cheat, msg=f"sys.exit(0) falsely passed: {diag_cheat}")

    def test_content_addressed_vault_usage_key_ignores_folder_name(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            d1 = Path(tmpdir) / "arm_alpha"
            d2 = Path(tmpdir) / "arm_renamed_beta"
            d1.mkdir()
            d2.mkdir()
            (d1 / "model.safetensors").write_bytes(b"identical-weights-bytes")
            (d2 / "model.safetensors").write_bytes(b"identical-weights-bytes")
            w1 = compute_checkpoint_weights_digest(d1)
            w2 = compute_checkpoint_weights_digest(d2)
            self.assertEqual(w1, w2)
            m_unpruned = compute_canonical_mask_sha256(None)
            m_pruned = compute_canonical_mask_sha256({0: [0, 1, 2]})
            self.assertNotEqual(m_unpruned, m_pruned)
            k_a = compute_vault_usage_key(vault_partition_sha256="a" * 64, weights_digest=w1, mask_hash=m_unpruned)
            k_b = compute_vault_usage_key(vault_partition_sha256="b" * 64, weights_digest=w1, mask_hash=m_unpruned)
            self.assertNotEqual(k_a, k_b)

    def test_comparable_arm_protocol_requires_equal_token_limits_and_chat_template(self) -> None:
        validate_comparable_arm_eval_protocol([
            {"use_chat_template": True, "max_new_tokens": 512},
            {"use_chat_template": True, "max_new_tokens": 512},
        ])
        with self.assertRaises(ValueError):
            validate_comparable_arm_eval_protocol([
                {"use_chat_template": True, "max_new_tokens": 512},
                {"use_chat_template": True, "max_new_tokens": 1024},
            ])
        with self.assertRaises(ValueError):
            validate_comparable_arm_eval_protocol([
                {"use_chat_template": False, "max_new_tokens": 512},
            ])


if __name__ == "__main__":
    unittest.main()
