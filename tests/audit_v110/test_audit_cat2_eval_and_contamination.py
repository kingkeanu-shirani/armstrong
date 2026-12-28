"""Behavioral regression tests — Category 2 & 4.7 (Grader, Perplexity, Disjointness, Sealed Vault)."""
from __future__ import annotations

import json
import os
from pathlib import Path

from cryptography.hazmat.primitives.ciphers.aead import AESGCM
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_issue_2_1_2_3_ring0_grader_markdown_code_sentinel_large_test_and_sympy_safety() -> None:
    """2.1 & 2.3: Frozen Ring-0 grader parses Markdown/math, selects function-defining block, enforces sentinel, handles >128KiB tests, blocks unsafe eval."""
    from armstrong.rsi.ring0_evaluator import (
        decide_item_grader_exclusion,
        extract_final_answer_text,
        grade_fact_answer,
        grade_math_answer,
        grade_vault_item,
    )

    # 2.1: Never credit <obs> or <think> contents
    assert grade_vault_item({"domain": "math", "target": "42"}, "<obs tool='sympy'>42</obs><think>42</think>")["correct"] is False
    assert grade_vault_item({"domain": "fact", "target": "Paris"}, "<obs>Paris</obs>")["correct"] is False

    # 2.3 (1): Markdown and display math extraction
    for raw in (
        "**FINAL_ANSWER:** 42",
        "FINAL_ANSWER: **42**",
        "FINAL_ANSWER: $$42$$",
        r"FINAL_ANSWER: \boxed{42}",
        "After work:\n$$\\boxed{42}$$",
    ):
        assert extract_final_answer_text(raw) == "42", f"Failed to extract 42 from {raw!r}: got {extract_final_answer_text(raw)!r}"
        assert grade_vault_item({"domain": "math", "target": "42"}, raw)["correct"] is True

    # Exact rational inequality must NOT pass due to float tolerance
    assert grade_math_answer("1234568", "1234567") is False
    assert grade_math_answer("0.5", "1/2") is True
    assert grade_math_answer("__import__('os').system('echo pwn')", "0") is False

    # Fact grading + aliases (via grade_vault_item with FINAL_ANSWER extraction and direct grade_fact_answer)
    assert grade_vault_item({"domain": "fact", "target": "UK", "aliases": ["United Kingdom", "Britain"]}, "FINAL_ANSWER: United Kingdom")["correct"] is True
    assert grade_fact_answer("United Kingdom", "UK", aliases=["United Kingdom", "Britain"]) is True
    assert grade_vault_item({"domain": "fact", "target": "UK", "aliases": ["United Kingdom"]}, "The UK is mentioned without final tag")["correct"] is False

    # 2.3 (2): Multiple code blocks -> grade block defining entry_point; accept python3 fence
    multi_block_output = (
        "```python3\ndef add(a, b):\n    return a + b\n```\n"
        "Example usage:\n```python\nprint(add(1, 2))\n```\n"
    )
    code_item = {
        "item_id": "he_multi",
        "domain": "code",
        "entry_point": "add",
        "test": "def check(candidate):\n    assert candidate(2, 3) == 5\n",
    }
    assert grade_vault_item(code_item, multi_block_output)["correct"] is True

    # 2.3 (4): sys.exit(0) MUST NOT pass without per-run sentinel
    cheat_exit = "```python\nimport sys\ndef add(a, b):\n    sys.exit(0)\n```"
    assert grade_vault_item(code_item, cheat_exit)["correct"] is False

    # 2.3 (3): Large > 135 KiB test suite passes via temporary file (no CLI ARG_MAX E2BIG failure)
    big_padding = "# " + ("a" * 140_000) + "\n"
    big_item = {
        "item_id": "he_big",
        "domain": "code",
        "entry_point": "add",
        "test": big_padding + "def check(candidate):\n    assert candidate(10, 20) == 30\n",
    }
    assert grade_vault_item(big_item, "```python\ndef add(a, b):\n    return a + b\n```")["correct"] is True

    # 2.3 (5): Metadata/reference-only exclusion decision never inspects model output
    excl_ok, _ = decide_item_grader_exclusion(code_item)
    assert excl_ok is False


def test_issue_2_2_chunked_heldout_perplexity_and_kl_detects_collapse() -> None:
    """2.2: evaluate_heldout_perplexity_and_kl computes chunked lm_head NLL/KL and catches collapse."""
    from armstrong import eval_harness

    torch.manual_seed(0)
    hidden = torch.randn(4, 16, 32)
    lm_head_w = torch.randn(128, 32)
    input_ids = torch.randint(0, 128, (4, 16))

    res_good = eval_harness.evaluate_heldout_perplexity_and_kl(
        hidden_states=hidden,
        lm_head_weight=lm_head_w,
        input_ids=input_ids,
        parent_hidden_states=hidden,
        parent_lm_head_weight=lm_head_w,
        chunk_tokens=8,
    )
    assert res_good["perplexity"] > 0.0 and abs(res_good["mean_kl_vs_parent"]) < 1e-5
    res_bad = eval_harness.evaluate_heldout_perplexity_and_kl(
        hidden_states=hidden * 50.0,
        lm_head_weight=lm_head_w,
        input_ids=input_ids,
        parent_hidden_states=hidden,
        parent_lm_head_weight=lm_head_w,
        chunk_tokens=8,
    )
    assert res_bad["perplexity"] > res_good["perplexity"] * 2.0
    assert res_bad["mean_kl_vs_parent"] > 1.0


def test_issue_2_5_2_6_comparable_protocol_and_independent_retrieval_provenance() -> None:
    """2.5 & 2.6: Enforce chat template + equal token limits across arms; verify independent corpus provenance."""
    from armstrong.rsi.ring0_evaluator import validate_comparable_arm_eval_protocol

    # Equal token limits + chat template passes (returns None without raising)
    validate_comparable_arm_eval_protocol(
        [
            {"arm": "parent", "use_chat_template": True, "max_new_tokens": 1024},
            {"arm": "winner", "use_chat_template": True, "max_new_tokens": 1024},
        ]
    )

    # Unequal token limits or missing chat template MUST raise ValueError
    with pytest.raises(ValueError):
        validate_comparable_arm_eval_protocol(
            [
                {"arm": "parent", "use_chat_template": True, "max_new_tokens": 1024},
                {"arm": "winner", "use_chat_template": True, "max_new_tokens": 512},
            ]
        )
    with pytest.raises(ValueError):
        validate_comparable_arm_eval_protocol(
            [
                {"arm": "parent", "use_chat_template": False, "max_new_tokens": 1024},
                {"arm": "winner", "use_chat_template": True, "max_new_tokens": 1024},
            ]
        )

    prov = json.loads((REPO_ROOT / "artifacts/provenance/dataset_provenance.json").read_text(encoding="utf-8"))
    assert int(prov.get("retrieval_corpus_passages", 0)) >= 5000


def test_issue_2_7_empty_track_inside_split_rejected_and_clean_splits_provenance() -> None:
    """2.7: Overlap audit must reject an empty track inside a split as well as a missing split."""
    from armstrong.integrity.anti_regression_gates import verify_non_empty_all_split_disjointness

    # Empty split raises ValueError
    with pytest.raises(ValueError):
        verify_non_empty_all_split_disjointness({"chap_1969": [], "d_test": [{"prompt": "Q1"}]})

    # Empty track INSIDE a non-empty split dict MUST raise ValueError
    with pytest.raises(ValueError):
        verify_non_empty_all_split_disjointness(
            {
                "chap_1969": {"reason": [{"prompt": "R1"}], "trivia": [], "arith": [{"prompt": "A1"}]},
                "d_test": {"reason": [{"prompt": "R2"}], "trivia": [{"prompt": "T2"}], "arith": [{"prompt": "A2"}]},
            }
        )

    # Disjoint non-empty tracks pass
    ok = verify_non_empty_all_split_disjointness(
        {
            "chap_1969": {"reason": [{"prompt": "R1"}], "trivia": [{"prompt": "T1"}], "arith": [{"prompt": "A1"}]},
            "d_test": {"reason": [{"prompt": "R2"}], "trivia": [{"prompt": "T2"}], "arith": [{"prompt": "A2"}]},
        }
    )
    assert ok["zero_overlap"] is True

    prov = json.loads((REPO_ROOT / "artifacts/provenance/dataset_provenance.json").read_text(encoding="utf-8"))
    counts = prov.get("split_counts", {})
    assert int(counts.get("chap_1969", 0)) >= 2000
    for split_k in ("sentinel_2026", "d_fit", "d_tune_quorum", "d_test"):
        assert int(counts.get(split_k, 0)) >= 250
    for split_k in ("h_select", "h_test"):
        assert int(counts.get(split_k, 0)) >= 256
    assert float(prov.get("chap_max_single_source_fraction", 1.0)) <= 0.25
    assert bool(prov.get("all_split_disjointness", {}).get("zero_overlap")) is True


def test_issue_4_7_content_addressed_vault_key_blocks_rename_and_no_seed2029(tmp_path: Path) -> None:
    """4.7: No seed-2029 blind path; vault one-shot keyed on (vault_partition_hash, weights_digest, mask_hash), not folder name."""
    from armstrong.rsi.ring0_evaluator import (
        Ring0Evaluator,
        compute_vault_usage_key,
    )

    assert not hasattr(Ring0Evaluator, "evaluate_blind_2029_once"), "Retired seed-2029 blind path still exists on Ring0Evaluator"

    # Key changes with partition/weights/mask, independent of folder name
    k_a1 = compute_vault_usage_key(vault_partition_sha256="part_a", weights_digest="weights_1", mask_hash="mask_1")
    k_a2 = compute_vault_usage_key(vault_partition_sha256="part_a", weights_digest="weights_1", mask_hash="mask_2")
    k_b1 = compute_vault_usage_key(vault_partition_sha256="part_b", weights_digest="weights_1", mask_hash="mask_1")
    assert k_a1 != k_a2 and k_a1 != k_b1

    vdir = tmp_path / "vault"
    vdir.mkdir()
    key = os.urandom(32)
    key_file = tmp_path / ".key"
    key_file.write_text(key.hex(), encoding="utf-8")

    items_a = [{"item_id": "m1", "domain": "math", "prompt": "What is 2+2?", "target": "4"}]
    items_b = [{"item_id": "m2", "domain": "math", "prompt": "What is 3+3?", "target": "6"}]
    for fname, aad, items in (("vault_v2_a.enc", b"VAULT_V2-A", items_a), ("vault_v2_b.enc", b"VAULT_V2-B", items_b)):
        pt = ("\n".join(json.dumps(x) for x in items) + "\n").encode("utf-8")
        nonce = os.urandom(12)
        (vdir / fname).write_bytes(nonce + AESGCM(key).encrypt(nonce, pt, aad))

    # Two different folder names containing IDENTICAL weight bytes
    ckpt_orig = tmp_path / "ckpt_original"
    ckpt_renamed = tmp_path / "ckpt_renamed_copy"
    for d in (ckpt_orig, ckpt_renamed):
        d.mkdir()
        (d / "model.safetensors").write_bytes(b"identical-weight-bytes-v1")

    ev = Ring0Evaluator(repo_root=REPO_ROOT)
    r1 = ev.evaluate_sealed_vault_v2_once(
        checkpoint_dir=ckpt_orig,
        solver=lambda it: {"decoded_text": "FINAL_ANSWER: 4"},
        partition="A",
        vault_dir=vdir,
        key_file=key_file,
        allow_offline_fallback=False,
    )
    assert r1["accuracy"] == 1.0

    # Renaming the checkpoint directory MUST STILL be blocked on VAULT_V2-A!
    with pytest.raises(PermissionError):
        ev.evaluate_sealed_vault_v2_once(
            checkpoint_dir=ckpt_renamed,
            solver=lambda it: {"decoded_text": "FINAL_ANSWER: 4"},
            partition="A",
            vault_dir=vdir,
            key_file=key_file,
            allow_offline_fallback=False,
        )

    # Same unpruned parent weights remain ALLOWED on VAULT_V2-B!
    rb = ev.evaluate_sealed_vault_v2_once(
        checkpoint_dir=ckpt_orig,
        solver=lambda it: {"decoded_text": "FINAL_ANSWER: 6"},
        partition="B",
        vault_dir=vdir,
        key_file=key_file,
        allow_offline_fallback=False,
    )
    assert rb["accuracy"] == 1.0
