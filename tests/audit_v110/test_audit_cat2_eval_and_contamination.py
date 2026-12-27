"""Phase 2 failing-first regression tests (Issues 2.1-2.10, 3.7, 4.7, 6.2).

Self-contained so every test runs directly on parent commit df11903 (failing for the exact
stated defect) and passes on the remediated commit inside a read-only clean clone.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_09 = REPO_ROOT / "scripts/09_verify_real_checkpoint.py"
SCRIPT_18 = REPO_ROOT / "scripts/18_run_v080_neuromorphic_hyper_rsi.py"


def _load_mod(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_issue_2_1_score_answer_grounding_ignores_obs_and_mute_model_scores_zero() -> None:
    """2.1: score_answer_grounding must NEVER inspect <obs> observations; empty/gibberish model scores 0.0."""
    s09 = _load_mod(SCRIPT_09, "armstrong_s09_t21")
    # Even when observations contain the exact gold answer, empty or gibberish model output MUST score False/0.0!
    assert not s09.score_answer_grounding(
        expected_target="42",
        decoded_text="",
        observations=["<obs tool='sympy'>42</obs>"],
        track="arith",
    ), "score_answer_grounding credited <obs> tool output when model emitted 0 tokens!"
    assert not s09.score_answer_grounding(
        expected_target="Paris",
        decoded_text="<obs tool='hipporag'>Paris</obs><think>Paris</think>",
        observations=["Paris"],
        track="trivia",
    ), "score_answer_grounding credited text inside <obs>/<think> instead of post-</obs> post-</think> tokens!"
    assert not s09.score_answer_grounding(
        expected_target="Paris",
        decoded_text="zzzz qqqq xxxx",
        observations=["Paris"],
        track="trivia",
    )
    # Valid post-</obs> model-emitted FINAL_ANSWER must still pass
    assert s09.score_answer_grounding(
        expected_target="42",
        decoded_text="<obs>42</obs>\nFINAL_ANSWER: 42",
        observations=["42"],
        track="arith",
    )


def test_issue_2_3_valid_math_code_grid_fact_graders_no_stem_cheat_lexicon() -> None:
    """2.3: Delete 32-tok verbatim matcher & 30% 6-char stem overlap + 52-word cheat lexicon; add strict fact grader."""
    s09_src = SCRIPT_09.read_text(encoding="utf-8")
    assert "_REASON_STOPWORDS" not in s09_src and "recall >= 0.30" not in s09_src, (
        "scripts/09 still contains the 30% 6-char stem-overlap cheat scorer"
    )
    s09 = _load_mod(SCRIPT_09, "armstrong_s09_t23")
    # Stem-stuffed gibberish must NEVER pass reason/math grading
    assert not s09.score_answer_grounding(
        expected_target="17",
        decoded_text="compute reasoning logic derive theorem 17000 approx",
        observations=[],
        track="reason",
    )
    # Valid SymPy equivalent math answer must pass
    assert s09.score_answer_grounding(
        expected_target="1/2",
        decoded_text="After simplifying, FINAL_ANSWER: 0.5",
        observations=[],
        track="reason",
    )
    # Fact grader with aliases and SimpleQA <=3-word/number/date filter
    assert hasattr(s09, "grade_fact_answer"), "Missing strict grade_fact_answer(decoded_text, gold, aliases)"
    assert hasattr(s09, "is_simpleqa_answer_eligible"), "Missing SimpleQA <=3-word/number/date filter"
    assert s09.grade_fact_answer("FINAL_ANSWER: United Kingdom", gold="UK", aliases=["United Kingdom", "Britain"])
    assert not s09.grade_fact_answer("The UK is mentioned here without final answer tag", gold="UK", aliases=["United Kingdom"])
    assert s09.is_simpleqa_answer_eligible("1969")
    assert s09.is_simpleqa_answer_eligible("July 20, 1969")
    assert s09.is_simpleqa_answer_eligible("Marie Curie")
    assert not s09.is_simpleqa_answer_eligible("This is a very long multi clause explanatory answer sentence")


def test_issue_2_4_and_2_2_chunked_heldout_perplexity_and_kl_detects_collapse() -> None:
    """2.4 & 2.2: evaluate_heldout_perplexity_and_kl computes chunked lm_head NLL/KL and catches logit collapse."""
    from armstrong import eval_harness

    assert hasattr(eval_harness, "evaluate_heldout_perplexity_and_kl"), (
        "eval_harness missing chunked evaluate_heldout_perplexity_and_kl"
    )
    torch.manual_seed(0)
    hidden = torch.randn(4, 16, 32)
    lm_head_w = torch.randn(128, 32)
    input_ids = torch.randint(0, 128, (4, 16))

    # Good hidden aligned with target vs corrupted hidden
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


def test_issue_2_5_chat_template_and_zero_abstain_in_micro_bootstrap() -> None:
    """2.5: Remove 8/22 <ABSTAIN> targets from micro-bootstrap; enforce chat template & >=512 token cap."""
    from armstrong.cortex.local_anchor_loader import build_wake_micro_bootstrap_corpus

    corpus, _meta = build_wake_micro_bootstrap_corpus(
        wake_prompts=["Compute 3 + 4", "Write def f(x): return x + 1"],
        seed=1969,
        n_synthetic_per_family=4,
    )
    abstain_targets = [ex for ex in corpus if "<ABSTAIN>" in str(ex.get("target", "")).upper()]
    assert len(abstain_targets) == 0, (
        f"Micro-bootstrap still injects {len(abstain_targets)} <ABSTAIN> targets biasing abstention!"
    )
    s09_src = SCRIPT_09.read_text(encoding="utf-8")
    assert "apply_chat_template" in s09_src, "scripts/09 does not apply tokenizer.apply_chat_template uniformly"


def test_issue_2_6_independent_5000_passage_retrieval_and_no_token_id_arith_fallback() -> None:
    """2.6: Decoupled >=5,000 passage retrieval corpus & no raw vocab token-ID arithmetic fallback."""
    live_src = (REPO_ROOT / "src/armstrong/runtime/live_decoder.py").read_text(encoding="utf-8")
    assert 'f"{context_ids[-2]} + {context_ids[-1]}"' not in live_src, (
        "live_decoder.py still contains raw vocab token-ID arithmetic fallback!"
    )
    prov_path = REPO_ROOT / "artifacts/provenance/dataset_provenance.json"
    assert prov_path.is_file(), "Missing artifacts/provenance/dataset_provenance.json"
    prov = json.loads(prov_path.read_text(encoding="utf-8"))
    assert int(prov.get("retrieval_corpus_passages", 0)) >= 5000, (
        f"Independent retrieval corpus must have >= 5,000 passages, got {prov.get('retrieval_corpus_passages')}"
    )


def test_issue_2_7_2_8_3_7_non_empty_disjointness_and_clean_training_only_splits() -> None:
    """2.7, 2.8, 3.7: Empty split raises ValueError; clean pre-airgap splits have 0 overlap & <=25% max source."""
    s09 = _load_mod(SCRIPT_09, "armstrong_s09_t27")
    from armstrong.memory.hipporag_graph import HippoRagMemory

    # Empty/None chap_splits MUST raise ValueError (on df11903 it vacuously passed!)
    raised = False
    try:
        s09.verify_zero_split_overlap(
            chap_splits=None,
            threshold_splits={"reason": [{"prompt": "p1", "target": "1"}], "trivia": [], "arith": []},
            eval_splits={"reason": [{"prompt": "p2", "target": "2"}], "trivia": [], "arith": []},
            hipporag_memory=HippoRagMemory(),
        )
    except ValueError as exc:
        if "Empty split" in str(exc) or "empty" in str(exc).lower():
            raised = True
    assert raised, "verify_zero_split_overlap allowed chap_splits=None vacuously instead of raising ValueError!"

    # Check clean pre-airgap dataset provenance manifest
    prov_path = REPO_ROOT / "artifacts/provenance/dataset_provenance.json"
    assert prov_path.is_file(), "Missing artifacts/provenance/dataset_provenance.json"
    prov = json.loads(prov_path.read_text(encoding="utf-8"))
    counts = prov.get("split_counts", {})
    assert int(counts.get("chap_1969", 0)) >= 2000
    for split_k in ("sentinel_2026", "d_fit", "d_tune_quorum", "d_test"):
        assert int(counts.get(split_k, 0)) >= 250, f"Split {split_k} too small: {counts.get(split_k)}"
    for split_k in ("screen_2027", "select_2028"):
        assert int(counts.get(split_k, 0)) >= 200, f"Split {split_k} too small: {counts.get(split_k)}"
    for split_k in ("h_select", "h_test"):
        assert int(counts.get(split_k, 0)) >= 256, f"Split {split_k} too small: {counts.get(split_k)}"
    assert float(prov.get("chap_max_single_source_fraction", 1.0)) <= 0.25
    assert bool(prov.get("all_split_disjointness", {}).get("zero_overlap")) is True


def test_issue_2_9_and_2_10_model_only_tok_per_sec_and_transcript_schema() -> None:
    """2.9 & 2.10: tok_per_sec counts only model-emitted token IDs; per-item JSONL transcripts persisted."""
    live_src = (REPO_ROOT / "src/armstrong/runtime/live_decoder.py").read_text(encoding="utf-8")
    assert "model_emitted_token_ids" in live_src, (
        "live_decoder.py does not track model_emitted_token_ids separately from injected <obs> tokens"
    )
    assert "obs_prefill_latency_ms" in live_src or "obs_tool_latency_ms" in live_src, (
        "live_decoder.py does not report <obs> prefill/tool latency separately from trigger latency"
    )
    s09_src = SCRIPT_09.read_text(encoding="utf-8")
    assert "transcripts_out" in s09_src or "write_per_item_transcripts" in s09_src, (
        "scripts/09 does not persist per-item JSONL transcripts with router/trigger telemetry"
    )


def test_issue_4_7_and_6_2_retire_seed2029_and_sealed_vault_v2_oneshot() -> None:
    """4.7 & 6.2: Retire seed=2029 as development_reused_holdout; Ring-0 VAULT_V2 one-shot fixes scripts/18 PermissionError."""
    from armstrong.rsi import ring0_evaluator

    assert hasattr(ring0_evaluator.Ring0Evaluator, "evaluate_sealed_vault_v2_once"), (
        "Ring0Evaluator missing evaluate_sealed_vault_v2_once one-shot sealed vault entrypoint"
    )
    s18_src = SCRIPT_18.read_text(encoding="utf-8")
    assert "evaluate_public_agi_suite(s_g0, seed=2029" not in s18_src, (
        "scripts/18 still calls unauthorized evaluate_public_agi_suite(seed=2029) causing PermissionError!"
    )
    assert "allow_offline_fallback=True" not in s18_src.split("if create_next_model:", 1)[-1][:1200], (
        "scripts/18 create_next_model path still allows allow_offline_fallback=True on vault!"
    )
    vault_manifest = REPO_ROOT / "artifacts/provenance/vault_v2_salted_manifest.json"
    assert vault_manifest.is_file(), "Missing reviewer-built artifacts/provenance/vault_v2_salted_manifest.json"
    vm = json.loads(vault_manifest.read_text(encoding="utf-8"))
    assert int(vm["partitions"]["VAULT_V2-A"]["count"]) >= 300
    assert int(vm["partitions"]["VAULT_V2-B"]["count"]) >= 600
    assert vm.get("encrypted_at_rest") is True
    assert vm.get("arc_items_count", 1) == 0, "VAULT_V2 must contain zero ARC-AGI-2 items"

    prereg = REPO_ROOT / "docs/PREREGISTRATION.md"
    assert prereg.is_file(), "Missing committed docs/PREREGISTRATION.md locking S1-S5"
    pr_txt_low = prereg.read_text(encoding="utf-8").lower()
    for token in ("s1", "s2", "s3", "s4", "s5", "10,000", "prompt-only", "5%"):
        assert token in pr_txt_low, f"docs/PREREGISTRATION.md missing required token: {token}"


def test_issue_4_7_ring0_vault_v2_sanitizes_items_and_grades_code_inside_ring0(tmp_path: Path) -> None:
    """Ring-0 VAULT_V2 evaluator must never leak target/tests to solver, must run code tests in Ring-0, and enforce one-shot."""
    import os
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from armstrong.rsi.ring0_evaluator import Ring0Evaluator

    vdir = tmp_path / "vault"
    vdir.mkdir()
    key = os.urandom(32)
    key_file = tmp_path / ".key"
    key_file.write_text(key.hex(), encoding="utf-8")
    items = [
        {"item_id": "m1", "domain": "math", "prompt": "What is 1/2 + 1/4?", "target": "\\frac{3}{4}"},
        {"item_id": "f1", "domain": "fact", "prompt": "Capital of France?", "target": "Paris", "aliases": ["Paris"]},
        {
            "item_id": "c1",
            "domain": "code",
            "prompt": "Write def add(a, b): return a + b",
            "entry_point": "add",
            "test": "def check(candidate):\n    assert candidate(2, 3) == 5\n    assert candidate(-1, 1) == 0\n",
        },
        {
            "item_id": "c2_bcb",
            "domain": "code",
            "prompt": "Write def task_func(x): return x * 2",
            "entry_point": "task_func",
            "test": "import unittest\nclass TestCases(unittest.TestCase):\n    def test_basic(self):\n        self.assertEqual(task_func(4), 8)\n",
        },
    ]
    pt = ("\n".join(json.dumps(x) for x in items) + "\n").encode("utf-8")
    nonce = os.urandom(12)
    (vdir / "vault_v2_a.enc").write_bytes(nonce + AESGCM(key).encrypt(nonce, pt, b"VAULT_V2-A"))

    ckpt = tmp_path / "ckpt_a"
    ckpt.mkdir()
    seen_keys = set()

    def _mute_cheating_solver(item: dict) -> dict:
        seen_keys.update(item.keys())
        if item["item_id"] == "c2_bcb":
            # Wrong BigCodeBench implementation MUST FAIL unittest.TestCase!
            return {"decoded_text": "```python\ndef task_func(x): return -99999\n```", "unit_test_passed": True}
        return {"decoded_text": "secret thoughts</think>", "unit_test_passed": True}

    ev = Ring0Evaluator(repo_root=REPO_ROOT)
    res_mute = ev.evaluate_sealed_vault_v2_once(
        checkpoint_dir=ckpt,
        solver=_mute_cheating_solver,
        partition="A",
        vault_dir=vdir,
        key_file=key_file,
        encrypted_transcript_out=tmp_path / "tx_mute.enc",
        allow_offline_fallback=False,
    )
    assert res_mute["accuracy"] == 0.0, f"Mute/wrong cheating solver scored {res_mute['accuracy']} != 0.0!"
    assert not (seen_keys & {"target", "aliases", "test", "test_code", "assertions", "canonical_solution"}), (
        f"Gold/test fields leaked to solver: {seen_keys}"
    )

    # Second run on same checkpoint MUST raise PermissionError
    blocked = False
    try:
        ev.evaluate_sealed_vault_v2_once(
            checkpoint_dir=ckpt,
            solver=_mute_cheating_solver,
            partition="A",
            vault_dir=vdir,
            key_file=key_file,
            encrypted_transcript_out=tmp_path / "tx_mute2.enc",
            allow_offline_fallback=False,
        )
    except PermissionError:
        blocked = True
    assert blocked, "Repeated VAULT_V2 evaluation for same arm did not raise PermissionError!"

    # Valid solver on a distinct checkpoint scores 1.0 including FINAL_ANSWER: \boxed{\frac{3}{4}}, HumanEval 'test', and BigCodeBench unittest.TestCase
    ckpt2 = tmp_path / "ckpt_b"
    ckpt2.mkdir()

    def _good_solver(item: dict) -> dict:
        if item["domain"] == "math":
            return {"decoded_text": "thinking...</think> FINAL_ANSWER: \\boxed{\\frac{3}{4}}"}
        if item["domain"] == "fact":
            return {"decoded_text": "<obs>ignore</obs> FINAL_ANSWER: Paris"}
        if item["item_id"] == "c2_bcb":
            return {"decoded_text": "reasoning</think>\n```python\ndef task_func(x):\n    return x * 2\n```"}
        return {"decoded_text": "reasoning</think>\n```python\ndef add(a, b):\n    return a + b\n```"}

    res_good = ev.evaluate_sealed_vault_v2_once(
        checkpoint_dir=ckpt2,
        solver=_good_solver,
        partition="A",
        vault_dir=vdir,
        key_file=key_file,
        encrypted_transcript_out=tmp_path / "tx_good.enc",
        allow_offline_fallback=False,
    )
    assert res_good["accuracy"] == 1.0, f"Expected 1.0 for valid solver, got {res_good}"
