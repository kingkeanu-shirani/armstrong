from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple
import unittest
from unittest import mock

import torch
import torch.nn as nn
import torch.utils.checkpoint as torch_checkpoint

import armstrong
from armstrong.memory.hipporag_graph import HippoRagMemory, KnowledgeTriple
from armstrong.cerebellum.mcp_hot_registry import McpHotToolRegistry
from armstrong.subcortical.thalamus_gate import ThalamusSensoryGate
from armstrong.training import (
    DistillationTrajectoryRewriter,
    GigpoAdvantageResult,
    RewrittenToolCall,
    RewrittenTrajectory,
    TreeBranchSample,
    TreeGrpoLoss,
    build_token_advantage_tensor,
    compute_gigpo_advantages,
    configure_qwen35_moe_checkpointing,
    extract_obs_char_spans,
)


def _make_seeded_registry() -> McpHotToolRegistry:
    mem = HippoRagMemory()
    mem.ingest_triple(
        KnowledgeTriple(
            "Qwen3.6-35B-A3B",
            "has",
            "40 hybrid Gated DeltaNet and Full Attention layers",
            surprise=1.5,
        )
    )
    mem.ingest_triple(
        KnowledgeTriple(
            "Apollo 11",
            "landed on the Moon in",
            "1969",
            surprise=1.4,
        )
    )
    return McpHotToolRegistry(hipporag=mem, sandbox_timeout_sec=2.0)


def _make_tiny_qwen35_moe():
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM

    torch.manual_seed(2027)
    cfg = Qwen3_5MoeTextConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        num_experts=8,
        num_experts_per_tok=2,
        full_attention_interval=4,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        tie_word_embeddings=False,
    )
    return Qwen3_5MoeForCausalLM(cfg)


class _SimpleWordTokenizer:
    """Minimal slow tokenizer without offset_mapping to exercise decode-alignment fallback."""

    def __init__(self) -> None:
        self._id_to_tok: List[str] = ["<pad>", "<bos>", "<eos>"]
        self._tok_to_id: Dict[str, int] = {tok: i for i, tok in enumerate(self._id_to_tok)}

    def _intern(self, piece: str) -> int:
        if piece not in self._tok_to_id:
            self._tok_to_id[piece] = len(self._id_to_tok)
            self._id_to_tok.append(piece)
        return self._tok_to_id[piece]

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        # Split into 3-char chunks so some tokens straddle <obs> and </obs> boundaries.
        ids = [self._intern(text[i : i + 3]) for i in range(0, len(text), 3)]
        if add_special_tokens:
            return [1] + ids + [2]
        return ids

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        pieces: List[str] = []
        for tid in token_ids:
            tok = self._id_to_tok[int(tid)]
            if skip_special_tokens and tok in ("<pad>", "<bos>", "<eos>"):
                continue
            pieces.append(tok)
        return "".join(pieces)


class TestWave4VersionAndExports(unittest.TestCase):
    def test_version_is_0_4_0_and_training_exports(self):
        import re as _re
        version_tuple = tuple(int(_re.match(r"\d+", part).group()) for part in armstrong.__version__.split(".")[:3])
        self.assertGreaterEqual(version_tuple, (0, 4, 0))
        from armstrong import training

        expected_exports = {
            "DistillationTrajectoryRewriter",
            "GigpoAdvantageResult",
            "RewrittenToolCall",
            "RewrittenTrajectory",
            "TreeBranchSample",
            "TreeGrpoLoss",
            "build_token_advantage_tensor",
            "compute_gigpo_advantages",
            "configure_qwen35_moe_checkpointing",
            "extract_obs_char_spans",
        }
        self.assertTrue(expected_exports.issubset(set(training.__all__)))


class TestDistillationTrajectoryRewriter(unittest.TestCase):
    def setUp(self) -> None:
        self.registry = _make_seeded_registry()
        self.thalamus = ThalamusSensoryGate(max_chars=512)
        self.rewriter = DistillationTrajectoryRewriter(self.registry, thalamus=self.thalamus)

    def test_live_verification_across_all_four_mcp_tools(self):
        teacher_trace = (
            "Step 1: Multiply 17 by 19: <<17*19=323>>.\n"
            "Step 2: Solve system: [Z3: x + y == 10; x - y == 2 => x=6, y=4].\n"
            "Step 3: Double-check in Python:\n"
            "```python\n"
            "vals = [17, 19]\n"
            "print(vals[0] * vals[1])\n"
            "``` => 323\n"
            "Step 4: Recall mission year: [FACT: Apollo 11 Moon landing => 1969].\n"
            "Final Answer: 323."
        )
        traj = self.rewriter.rewrite(teacher_trace)
        self.assertIsInstance(traj, RewrittenTrajectory)
        self.assertTrue(traj.all_verified, msg=f"Unexpected rejections: {traj.rejection_reasons}")
        self.assertEqual(traj.rejection_reasons, [])
        self.assertEqual(len(traj.tool_calls), 4)
        self.assertEqual(
            [tc.tool_name for tc in traj.tool_calls],
            ["sympy_calc", "z3_solve", "python_sandbox", "hipporag_query"],
        )
        for tc in traj.tool_calls:
            self.assertIsInstance(tc, RewrittenToolCall)
            self.assertTrue(tc.verified)
            self.assertIsNone(tc.mismatch_reason)

        # Verify <CALL:...> and normalized double-quoted <obs tool="...">...</obs> tags
        self.assertIn('<CALL:sympy_calc(expression="17*19")>', traj.rewritten_text)
        self.assertIn('<obs tool="sympy_calc">', traj.rewritten_text)
        self.assertIn('<CALL:z3_solve(', traj.rewritten_text)
        self.assertIn('<obs tool="z3_solve">', traj.rewritten_text)
        self.assertIn('<CALL:python_sandbox(', traj.rewritten_text)
        self.assertIn('<obs tool="python_sandbox">', traj.rewritten_text)
        self.assertIn('<CALL:hipporag_query(query="Apollo 11 Moon landing")>', traj.rewritten_text)
        self.assertIn('<obs tool="hipporag_query">', traj.rewritten_text)
        self.assertEqual(len(traj.obs_char_spans), 4)

        # Every emitted <CALL:...> tag must parse cleanly with the tree search parser
        from armstrong.experimental.tree_search import _extract_call_tags, _parse_call_tag_kwargs

        parsed_calls = _extract_call_tags(traj.rewritten_text)
        self.assertEqual(
            [name for name, _raw, _s, _e in parsed_calls],
            ["sympy_calc", "z3_solve", "python_sandbox", "hipporag_query"],
        )
        for name, raw_args, _s, _e in parsed_calls:
            kwargs = _parse_call_tag_kwargs(name, raw_args)
            self.assertGreaterEqual(len(kwargs), 1)

        # SFT record structure
        rec = traj.to_sft_record(metadata={"source": "unit_test"})
        self.assertTrue(rec["accepted"])
        self.assertTrue(rec["all_verified"])
        self.assertEqual(rec["text"], traj.rewritten_text)
        self.assertEqual(rec["original_text"], teacher_trace)
        self.assertEqual(len(rec["obs_char_spans"]), 4)
        self.assertEqual(len(rec["tool_calls"]), 4)
        self.assertEqual(rec["metadata"], {"source": "unit_test"})

    def test_z3_unsat_xml_tag_and_bracketed_python_nested_lists(self):
        trace = (
            "Contradiction check: <Z3>x > 5; x < 2 => UNSAT</Z3>. "
            "Sum check: [PYTHON: arr = [10, 20, 30]; print(sum(arr)) => 60]."
        )
        traj = self.rewriter.rewrite(trace)
        self.assertTrue(traj.all_verified, msg=f"Unexpected rejections: {traj.rejection_reasons}")
        self.assertEqual([tc.tool_name for tc in traj.tool_calls], ["z3_solve", "python_sandbox"])
        self.assertIn("UNSAT", traj.tool_calls[0].verified_output.upper())
        self.assertEqual(traj.tool_calls[1].verified_output, "60")

    def test_rejects_hallucinated_and_mismatched_teacher_claims(self):
        # 1. Hallucinated arithmetic claim
        bad_math = self.rewriter.rewrite("Compute <<17*19=399>> carefully.")
        self.assertFalse(bad_math.all_verified)
        self.assertFalse(bad_math.to_sft_record()["accepted"])
        self.assertEqual(len(bad_math.rejection_reasons), 1)
        self.assertIn("399", bad_math.rejection_reasons[0])
        self.assertIn("323", bad_math.rejection_reasons[0])

        # 2. Wrong factual claim
        bad_fact = self.rewriter.rewrite("History: [FACT: Apollo 11 Moon landing => 1975].")
        self.assertFalse(bad_fact.all_verified)
        self.assertEqual(len(bad_fact.rejection_reasons), 1)
        self.assertIn("1975", bad_fact.rejection_reasons[0])

        # 3. Crashing Python block
        bad_py = self.rewriter.rewrite(
            "Verify:\n```python\nx = 1 / 0\nprint(x)\n``` => 0\nDone."
        )
        self.assertFalse(bad_py.all_verified)
        self.assertEqual(len(bad_py.rejection_reasons), 1)
        self.assertIn("python_sandbox", bad_py.rejection_reasons[0])

        # 4. Wrong Z3 model claim
        bad_z3 = self.rewriter.rewrite("Solve [Z3: x + y == 10; x - y == 2 => x=5, y=5].")
        self.assertFalse(bad_z3.all_verified)
        self.assertEqual(len(bad_z3.rejection_reasons), 1)
        self.assertIn("z3_solve", bad_z3.rejection_reasons[0])

    def test_rewrite_batch_drop_rejected(self):
        batch = [
            "Valid math: <<17*19=323>>.",
            "Hallucinated math: <<17*19=399>>.",
            "Valid fact: [FACT: Apollo 11 Moon landing => 1969].",
            "Wrong Z3: [Z3: x + y == 10; x - y == 2 => x=9, y=1].",
            "Crashing python: ```python\nraise ValueError('boom')\n```",
        ]
        kept = self.rewriter.rewrite_batch(batch, drop_rejected=True)
        self.assertEqual(len(kept), 2)
        self.assertTrue(all(t.all_verified for t in kept))
        self.assertEqual(kept[0].tool_calls[0].tool_name, "sympy_calc")
        self.assertEqual(kept[1].tool_calls[0].tool_name, "hipporag_query")

        kept_all = self.rewriter.rewrite_batch(batch, drop_rejected=False)
        self.assertEqual(len(kept_all), 5)
        self.assertEqual(sum(1 for t in kept_all if t.all_verified), 2)
        self.assertEqual(sum(1 for t in kept_all if not t.all_verified), 3)

    def test_extract_obs_char_spans_and_build_obs_token_mask(self):
        # Single-quoted, double-quoted, and bare <obs> spans
        mixed_text = (
            'Think <CALL:sympy_calc(expression="2+2")>'
            '<obs tool="sympy_calc">4</obs>'
            " then "
            "<obs tool='hipporag_query'>Apollo 11 -> 1969</obs>"
            " and <obs>bare</obs> end."
        )
        spans = extract_obs_char_spans(mixed_text)
        self.assertEqual(len(spans), 3)
        self.assertEqual(mixed_text[spans[0][0] : spans[0][1]], '<obs tool="sympy_calc">4</obs>')
        self.assertEqual(
            mixed_text[spans[1][0] : spans[1][1]],
            "<obs tool='hipporag_query'>Apollo 11 -> 1969</obs>",
        )
        self.assertEqual(mixed_text[spans[2][0] : spans[2][1]], "<obs>bare</obs>")

        # Rewrite a real trace containing multi-byte UTF-8 ("π")
        traj = self.rewriter.rewrite("Compute π: <<17*19=323>> done.")
        text = traj.rewritten_text
        self.assertEqual(len(traj.obs_char_spans), 1)
        obs_start, obs_end = traj.obs_char_spans[0]
        self.assertTrue(text[obs_start:obs_end].startswith('<obs tool="sympy_calc">'))
        self.assertTrue(text[obs_start:obs_end].endswith("</obs>"))

        # (1) Explicit offset_mapping (including special (0, 0) token and boundary-straddling tokens)
        offsets: List[Tuple[int, int]] = [
            (0, 0),  # BOS special token -> 1
            (0, obs_start - 2),  # Pure reasoning + <CALL:...> -> 1
            (obs_start - 2, obs_start + 3),  # Straddles <obs opening -> 0
            (obs_start + 3, obs_end - 2),  # Strictly inside <obs>...</obs> -> 0
            (obs_end - 2, obs_end + 2),  # Straddles </obs> closing -> 0
            (obs_end + 2, len(text)),  # Trailing reasoning "one." -> 1
            (0, 0),  # EOS special token -> 1
        ]
        mask_offsets = self.rewriter.build_obs_token_mask(text, offset_mapping=offsets)
        self.assertEqual(mask_offsets, [1, 1, 0, 0, 0, 1, 1])

        # Tensor offset_mapping with single-batch wrapper [1, T, 2]
        mask_tensor = self.rewriter.build_obs_token_mask(
            text, offset_mapping=torch.tensor([offsets], dtype=torch.long)
        )
        self.assertEqual(mask_tensor, mask_offsets)

        # (2) Deterministic UTF-8 byte fallback (offset_mapping=None, tokenizer=None)
        byte_mask = self.rewriter.build_obs_token_mask(text)
        raw_bytes = text.encode("utf-8")
        self.assertEqual(len(byte_mask), len(raw_bytes))
        prefix_bytes_len = len(text[:obs_start].encode("utf-8"))
        obs_bytes_len = len(text[obs_start:obs_end].encode("utf-8"))
        suffix_bytes_len = len(text[obs_end:].encode("utf-8"))
        self.assertTrue(all(v == 1 for v in byte_mask[:prefix_bytes_len]))
        self.assertTrue(all(v == 0 for v in byte_mask[prefix_bytes_len : prefix_bytes_len + obs_bytes_len]))
        self.assertTrue(all(v == 1 for v in byte_mask[prefix_bytes_len + obs_bytes_len :]))
        self.assertEqual(prefix_bytes_len + obs_bytes_len + suffix_bytes_len, len(byte_mask))

        # (3) Slow tokenizer decode-alignment fallback
        tok = _SimpleWordTokenizer()
        ids = tok.encode(text, add_special_tokens=True)
        tok_mask = self.rewriter.build_obs_token_mask(text, tokenizer=tok, input_ids=ids)
        self.assertEqual(len(tok_mask), len(ids))
        # Special tokens at start/end are 1; reasoning prefix is 1; <obs> tokens are 0; suffix is 1
        self.assertEqual(tok_mask[0], 1)
        self.assertEqual(tok_mask[-1], 1)
        self.assertIn(0, tok_mask)
        # Verify exact parity with direct chunk-span overlap
        expected_tok_mask = [1]  # <bos>
        for i in range(0, len(text), 3):
            c_start, c_end = i, min(len(text), i + 3)
            overlaps = c_start < obs_end and obs_start < c_end
            expected_tok_mask.append(0 if overlaps else 1)
        expected_tok_mask.append(1)  # <eos>
        self.assertEqual(tok_mask, expected_tok_mask)


class TestTreeGrpoLossMasking(unittest.TestCase):
    def test_exact_zero_gradient_on_obs_tokens_even_with_extreme_nan_inf_logits(self):
        torch.manual_seed(2027)
        bsz, seq_len, vocab = 2, 10, 32

        # Raw logits with extreme values, +inf, -inf, and NaN at masked <obs> positions
        obs_mask = torch.tensor(
            [
                [1, 1, 1, 0, 0, 0, 0, 1, 1, 1],
                [1, 0, 0, 0, 1, 1, 0, 0, 1, 1],
            ],
            dtype=torch.long,
        )
        raw_logits = torch.randn(bsz, seq_len, vocab, dtype=torch.float32) * 0.5
        raw_logits[0, 3, :] = float("nan")
        raw_logits[0, 4, :] = float("inf")
        raw_logits[0, 5, :] = float("-inf")
        raw_logits[0, 6, :] = 1e9
        raw_logits[1, 1, :] = float("nan")
        raw_logits[1, 2, :] = -1e9
        raw_logits[1, 3, 0] = float("inf")
        raw_logits[1, 6, :] = float("nan")
        raw_logits[1, 7, :] = 1e8

        logits = raw_logits.clone().detach().requires_grad_(True)
        target_ids = torch.randint(0, vocab, (bsz, seq_len), dtype=torch.long)
        # Put invalid -100 target IDs at masked positions to ensure safe clamping/masking
        target_ids = torch.where(obs_mask == 1, target_ids, torch.full_like(target_ids, -100))

        # Rollout and reference log-probs (also poisoned at masked positions)
        old_log_probs = torch.full((bsz, seq_len), -2.5, dtype=torch.float32)
        ref_log_probs = torch.full((bsz, seq_len), -3.0, dtype=torch.float32)
        advantages = torch.tensor(
            [
                [0.8, 0.8, 0.8, 999.0, float("nan"), float("inf"), -999.0, 1.2, 1.2, 1.2],
                [-0.7, float("nan"), -500.0, float("-inf"), -0.7, -0.7, 1e6, float("nan"), -0.4, -0.4],
            ],
            dtype=torch.float32,
        )
        old_log_probs = torch.where(obs_mask == 1, old_log_probs, torch.full_like(old_log_probs, float("nan")))
        ref_log_probs = torch.where(obs_mask == 1, ref_log_probs, torch.full_like(ref_log_probs, float("inf")))

        loss_fn = TreeGrpoLoss(clip_eps=0.2, kl_beta=0.05, entropy_coef=0.01)
        loss, metrics = loss_fn.compute_from_logits(
            logits=logits,
            target_ids=target_ids,
            old_log_probs=old_log_probs,
            ref_log_probs=ref_log_probs,
            advantages=advantages,
            obs_token_mask=obs_mask,
            compute_entropy=True,
        )

        self.assertTrue(torch.isfinite(loss), msg=f"Loss is not finite: {loss}")
        expected_metric_keys = {
            "policy_loss",
            "kl_loss",
            "entropy_loss",
            "approx_kl",
            "clip_fraction",
            "active_tokens",
            "masked_obs_tokens",
        }
        self.assertEqual(set(metrics.keys()), expected_metric_keys)
        self.assertEqual(int(metrics["active_tokens"].item()), int((obs_mask == 1).sum().item()))
        self.assertEqual(int(metrics["masked_obs_tokens"].item()), int((obs_mask == 0).sum().item()))
        for k, v in metrics.items():
            self.assertTrue(torch.isfinite(v), msg=f"Metric '{k}' is not finite: {v}")

        loss.backward()
        self.assertIsNotNone(logits.grad)
        self.assertTrue(torch.isfinite(logits.grad).all(), msg="Found NaN/inf in logits.grad")

        # Strict Search-R1 invariant: exact 0.0 gradient at every obs_mask == 0 position
        masked_max_grad = logits.grad[obs_mask == 0].abs().max().item()
        self.assertEqual(masked_max_grad, 0.0)

        # Active tokens (obs_mask == 1) must receive finite, strictly non-zero gradients
        active_grads = logits.grad[obs_mask == 1]
        self.assertTrue(torch.isfinite(active_grads).all())
        self.assertGreater(active_grads.abs().max().item(), 0.0)
        # Every individual active token row should have non-zero norm
        per_active_norm = active_grads.norm(dim=-1)
        self.assertTrue((per_active_norm > 0.0).all())

    def test_direct_forward_response_mask_and_all_masked_safety(self):
        torch.manual_seed(2027)
        loss_fn = TreeGrpoLoss(clip_eps=0.2, kl_beta=0.04)

        log_probs = torch.tensor(
            [[-1.2, -0.8, float("nan"), -1.5], [-0.9, float("inf"), -1.1, -0.7]],
            dtype=torch.float32,
            requires_grad=True,
        )
        old_lp = torch.tensor([[-1.1, -0.9, -1.0, -1.4], [-1.0, -1.0, -1.0, -0.8]])
        ref_lp = torch.tensor([[-1.3, -1.0, -1.0, -1.2], [-1.1, -1.0, -1.3, -0.9]])
        adv_1d = torch.tensor([1.0, -1.0])
        obs_mask = torch.tensor([[1, 1, 0, 1], [1, 0, 1, 1]])
        response_mask = torch.tensor([[0, 1, 1, 1], [0, 1, 1, 0]])  # prompt/pad masked too

        loss, metrics = loss_fn(
            log_probs=log_probs,
            old_log_probs=old_lp,
            ref_log_probs=ref_lp,
            advantages=adv_1d,
            obs_token_mask=obs_mask,
            response_mask=response_mask,
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(int(metrics["active_tokens"].item()), 3)
        self.assertEqual(int(metrics["masked_obs_tokens"].item()), 2)
        loss.backward()

        effective = (obs_mask > 0) & (response_mask > 0)
        self.assertEqual(log_probs.grad[~effective].abs().max().item(), 0.0)
        self.assertTrue((log_probs.grad[effective].abs() > 0.0).all())

        # All-masked safety: loss == 0.0 and gradients == 0.0 with no NaN
        lp_zero = torch.tensor([[float("nan"), float("inf")]], requires_grad=True)
        loss_empty, metrics_empty = loss_fn(
            log_probs=lp_zero,
            old_log_probs=torch.zeros(1, 2),
            ref_log_probs=torch.zeros(1, 2),
            advantages=torch.ones(1, 2),
            obs_token_mask=torch.zeros(1, 2, dtype=torch.long),
        )
        self.assertEqual(loss_empty.item(), 0.0)
        self.assertEqual(int(metrics_empty["active_tokens"].item()), 0)
        loss_empty.backward()
        self.assertTrue(torch.isfinite(lp_zero.grad).all())
        self.assertEqual(lp_zero.grad.abs().max().item(), 0.0)


class TestGigpoTreeAdvantageAggregation(unittest.TestCase):
    def test_shared_tree_prefix_anchor_state_step_and_outcome_aggregation(self):
        # 4 branches under one prompt sharing prefix nodes:
        #   root -> s1_a -> leaf_a1 (reward 1.0)
        #   root -> s1_a -> leaf_a2 (reward 0.0)
        #   root -> s1_b -> leaf_b1 (reward 0.8)
        #   root -> s1_b -> leaf_b2 (reward 0.2)
        samples = [
            TreeBranchSample(
                prompt_id="prompt_1",
                branch_id="b0",
                outcome_reward=1.0,
                step_nodes=["root", "s1_a", "leaf_a1"],
                step_node_ids_per_token=["root", "root", "s1_a", "s1_a", "leaf_a1", "leaf_a1"],
            ),
            TreeBranchSample(
                prompt_id="prompt_1",
                branch_id="b1",
                outcome_reward=0.0,
                step_nodes=["root", "s1_a", "leaf_a2"],
                step_node_ids_per_token=["root", "root", "s1_a", "s1_a", "leaf_a2", "leaf_a2"],
            ),
            TreeBranchSample(
                prompt_id="prompt_1",
                branch_id="b2",
                outcome_reward=0.8,
                step_nodes=["root", "s1_b", "leaf_b1"],
                token_step_ids=[0, 0, 1, 1, 2, -1],
            ),
            TreeBranchSample(
                prompt_id="prompt_1",
                branch_id="b3",
                outcome_reward=0.2,
                step_nodes=["root", "s1_b", "leaf_b2"],
            ),
        ]
        eps = 1e-6
        res = compute_gigpo_advantages(samples, outcome_weight=0.5, step_weight=0.5, eps=eps)
        self.assertIsInstance(res, GigpoAdvantageResult)

        # Outcome group: [1.0, 0.0, 0.8, 0.2], mean = 0.5, var = (0.25 + 0.25 + 0.09 + 0.09) / 4 = 0.17
        mean_out = 0.5
        std_out = math.sqrt(0.17)
        expected_out = [(r - mean_out) / (std_out + eps) for r in (1.0, 0.0, 0.8, 0.2)]
        for got, exp in zip(res.outcome_advantages, expected_out):
            self.assertAlmostEqual(got, exp, places=6)

        # Shared anchor s1_a has sibling returns [1.0, 0.0] -> mean=0.5, std=0.5 -> +1, -1
        exp_s1a_pos = (1.0 - 0.5) / (0.5 + eps)
        exp_s1a_neg = (0.0 - 0.5) / (0.5 + eps)
        self.assertAlmostEqual(res.step_advantages_by_branch[0]["s1_a"], exp_s1a_pos, places=6)
        self.assertAlmostEqual(res.step_advantages_by_branch[1]["s1_a"], exp_s1a_neg, places=6)

        # Shared anchor s1_b has sibling returns [0.8, 0.2] -> mean=0.5, std=0.3 -> +1, -1
        exp_s1b_pos = (0.8 - 0.5) / (0.3 + eps)
        exp_s1b_neg = (0.2 - 0.5) / (0.3 + eps)
        self.assertAlmostEqual(res.step_advantages_by_branch[2]["s1_b"], exp_s1b_pos, places=6)
        self.assertAlmostEqual(res.step_advantages_by_branch[3]["s1_b"], exp_s1b_neg, places=6)

        # Singleton leaf nodes must have exact 0.0 step advantage
        self.assertEqual(res.step_advantages_by_branch[0]["leaf_a1"], 0.0)
        self.assertEqual(res.step_advantages_by_branch[1]["leaf_a2"], 0.0)
        self.assertEqual(res.step_advantages_by_branch[2]["leaf_b1"], 0.0)
        self.assertEqual(res.step_advantages_by_branch[3]["leaf_b2"], 0.0)

        # Combined advantage at s1_a for b0 = 0.5 * outcome_adv[0] + 0.5 * step_adv[0]["s1_a"]
        exp_comb_b0_s1a = 0.5 * expected_out[0] + 0.5 * exp_s1a_pos
        self.assertAlmostEqual(res.combined_advantages_by_branch[0]["s1_a"], exp_comb_b0_s1a, places=6)

        # Build [B, T] token advantage tensor with <obs> masking
        obs_mask = torch.tensor(
            [
                [1, 1, 0, 1, 1, 1],
                [1, 1, 1, 0, 1, 1],
                [1, 1, 1, 1, 1, 1],
                [1, 0, 1, 1, 1, 1],
            ],
            dtype=torch.long,
        )
        adv_tensor = build_token_advantage_tensor(samples, res, seq_len=6, obs_token_mask=obs_mask)
        self.assertEqual(tuple(adv_tensor.shape), (4, 6))
        # Masked <obs> tokens strictly zeroed
        self.assertEqual(adv_tensor[obs_mask == 0].abs().max().item(), 0.0)
        # Branch 0 token 3 maps to s1_a (active)
        self.assertAlmostEqual(adv_tensor[0, 3].item(), exp_comb_b0_s1a, places=5)
        # Branch 2 token 5 has token_step_ids == -1 -> 0.0
        self.assertEqual(adv_tensor[2, 5].item(), 0.0)
        # Branch 3 has no per-token mapping -> broadcasts outcome_advantages[3] on active tokens
        self.assertAlmostEqual(adv_tensor[3, 0].item(), expected_out[3], places=5)
        self.assertEqual(adv_tensor[3, 1].item(), 0.0)

    def test_cross_prompt_node_id_collision_isolation(self):
        # Two different prompts reuse identical node IDs ("root", "step_1") with distinct scales.
        p1_samples = [
            TreeBranchSample("prompt_A", "a0", outcome_reward=10.0, step_nodes=["root", "step_1"]),
            TreeBranchSample("prompt_A", "a1", outcome_reward=0.0, step_nodes=["root", "step_1"]),
        ]
        p2_samples = [
            TreeBranchSample("prompt_B", "b0", outcome_reward=-100.0, step_nodes=["root", "step_1"]),
            TreeBranchSample("prompt_B", "b1", outcome_reward=-102.0, step_nodes=["root", "step_1"]),
        ]

        res_joint = compute_gigpo_advantages(p1_samples + p2_samples)
        res_p1 = compute_gigpo_advantages(p1_samples)
        res_p2 = compute_gigpo_advantages(p2_samples)

        self.assertEqual(res_joint.outcome_advantages[:2], res_p1.outcome_advantages)
        self.assertEqual(res_joint.outcome_advantages[2:], res_p2.outcome_advantages)
        self.assertEqual(res_joint.step_advantages_by_branch[:2], res_p1.step_advantages_by_branch)
        self.assertEqual(res_joint.step_advantages_by_branch[2:], res_p2.step_advantages_by_branch)
        self.assertEqual(
            res_joint.combined_advantages_by_branch[:2], res_p1.combined_advantages_by_branch
        )
        self.assertEqual(
            res_joint.combined_advantages_by_branch[2:], res_p2.combined_advantages_by_branch
        )

    def test_zero_variance_singleton_and_step_rewards_safety(self):
        # Empty input
        empty = compute_gigpo_advantages([])
        self.assertEqual(empty.outcome_advantages, [])
        self.assertEqual(empty.step_advantages_by_branch, [])
        self.assertEqual(empty.combined_advantages_by_branch, [])

        # Singleton prompt + zero-variance group
        samples = [
            TreeBranchSample("solo", "s0", outcome_reward=1.0, step_nodes=["root", "leaf"]),
            TreeBranchSample("flat", "f0", outcome_reward=0.5, step_nodes=["root", "shared"]),
            TreeBranchSample("flat", "f1", outcome_reward=0.5, step_nodes=["root", "shared"]),
        ]
        res = compute_gigpo_advantages(samples)
        self.assertEqual(res.outcome_advantages, [0.0, 0.0, 0.0])
        for branch_map in res.step_advantages_by_branch:
            self.assertTrue(all(v == 0.0 for v in branch_map.values()))
        for branch_map in res.combined_advantages_by_branch:
            self.assertTrue(all(v == 0.0 for v in branch_map.values()))

        # Discounted step_rewards Monte-Carlo return verification
        step_samples = [
            TreeBranchSample(
                "p_mc",
                "m0",
                outcome_reward=1.0,
                step_nodes=["root", "s1"],
                step_rewards=[0.2, 1.0],
            ),
            TreeBranchSample(
                "p_mc",
                "m1",
                outcome_reward=0.0,
                step_nodes=["root", "s1"],
                step_rewards=[0.0, 0.0],
            ),
        ]
        res_mc = compute_gigpo_advantages(step_samples, gamma=0.5)
        self.assertGreater(res_mc.step_advantages_by_branch[0]["root"], 0.0)
        self.assertLess(res_mc.step_advantages_by_branch[1]["root"], 0.0)


class TestQwen35MoeSelectiveCheckpointing(unittest.TestCase):
    def test_real_miniature_qwen35_moe_mixer_only_checkpointing_and_backward(self):
        model = _make_tiny_qwen35_moe()
        model.train()

        # Simulate a trainer enabling full HF activation checkpointing first (which breaks 3D fused experts)
        if callable(getattr(model, "activation_checkpointing_enable", None)):
            model.activation_checkpointing_enable()
        else:
            model.gradient_checkpointing_enable()

        report1 = configure_qwen35_moe_checkpointing(model, use_reentrant=False)
        report2 = configure_qwen35_moe_checkpointing(model, use_reentrant=False)

        # Idempotent double-call safety: identical audit report and no double-wrapping
        self.assertEqual(report1, report2)
        self.assertFalse(report1["use_reentrant"])
        self.assertEqual(
            report1["wrapped_mixers"],
            [
                "model.layers.0.linear_attn",
                "model.layers.1.linear_attn",
                "model.layers.2.linear_attn",
                "model.layers.3.self_attn",
            ],
        )
        self.assertEqual(len(report1["disabled_moe_layers"]), 4)
        self.assertGreaterEqual(len(report1["skipped_experts"]), 4)
        self.assertTrue(any("experts" in name for name in report1["skipped_experts"]))

        # Verify every decoder layer has gradient_checkpointing=False and MoE experts are NOT wrapped
        for idx, layer in enumerate(model.model.layers):
            self.assertFalse(
                getattr(layer, "gradient_checkpointing", False),
                msg=f"Layer {idx} must have gradient_checkpointing is False",
            )
            self.assertFalse(
                getattr(layer.mlp, "_armstrong_mixer_ckpt_wrapped", False),
                msg=f"Layer {idx} MLP must never be checkpoint-wrapped (transformers#47467)",
            )
            self.assertFalse(
                getattr(layer.mlp.experts, "_armstrong_mixer_ckpt_wrapped", False),
                msg=f"Layer {idx} Qwen3_5MoeExperts must never be checkpoint-wrapped",
            )
            mixer = getattr(layer, "linear_attn", None) or getattr(layer, "self_attn", None)
            self.assertIsNotNone(mixer)
            self.assertTrue(getattr(mixer, "_armstrong_mixer_ckpt_wrapped", False))

        # Spy on torch.utils.checkpoint.checkpoint during real training forward + backward
        ckpt_calls = 0
        orig_ckpt = torch_checkpoint.checkpoint

        def _counting_ckpt(*args, **kwargs):
            nonlocal ckpt_calls
            ckpt_calls += 1
            return orig_ckpt(*args, **kwargs)

        torch.manual_seed(2027)
        input_ids = torch.randint(0, 128, (2, 8), dtype=torch.long)
        target_ids = torch.randint(0, 128, (2, 8), dtype=torch.long)
        obs_mask = torch.tensor(
            [[1, 1, 0, 0, 1, 1, 1, 1], [1, 0, 0, 1, 1, 1, 1, 1]], dtype=torch.long
        )

        model.zero_grad(set_to_none=True)
        with mock.patch.object(torch_checkpoint, "checkpoint", side_effect=_counting_ckpt):
            outputs = model(input_ids=input_ids, use_cache=False)
            logits = outputs.logits

            # Combine with TreeGrpoLoss to verify end-to-end Wave 4 training step
            old_lp = torch.full((2, 8), -4.5, dtype=torch.float32)
            ref_lp = torch.full((2, 8), -4.8, dtype=torch.float32)
            adv = torch.tensor([1.0, -1.0], dtype=torch.float32)
            loss, _metrics = TreeGrpoLoss(clip_eps=0.2, kl_beta=0.04).compute_from_logits(
                logits=logits,
                target_ids=target_ids,
                old_log_probs=old_lp,
                ref_log_probs=ref_lp,
                advantages=adv,
                obs_token_mask=obs_mask,
            )
            self.assertTrue(torch.isfinite(loss))
            loss.backward()

        # Exactly 4 token-mixer checkpoint calls (3 linear_attn + 1 self_attn), 0 expert checkpoint calls
        self.assertEqual(ckpt_calls, 4)

        # Verify finite, non-zero gradients on BOTH token-mixer AND Qwen3_5MoeExperts parameters
        mixer_nonzero = 0
        expert_nonzero = 0
        gate_nonzero = 0
        for name, param in model.named_parameters():
            if param.grad is None:
                continue
            self.assertTrue(
                torch.isfinite(param.grad).all(),
                msg=f"Non-finite gradient detected in parameter '{name}'",
            )
            grad_norm = param.grad.abs().max().item()
            if (".linear_attn." in name or ".self_attn." in name) and grad_norm > 0.0:
                mixer_nonzero += 1
            elif ".mlp.experts." in name and grad_norm > 0.0:
                expert_nonzero += 1
            elif ".mlp.gate." in name and grad_norm > 0.0:
                gate_nonzero += 1

        self.assertGreater(mixer_nonzero, 0, msg="Expected non-zero gradients on token-mixer params")
        self.assertGreater(expert_nonzero, 0, msg="Expected non-zero gradients on Qwen3_5MoeExperts params")
        self.assertGreater(gate_nonzero, 0, msg="Expected non-zero gradients on MoE router gate params")

        # Verify eval() mode bypasses checkpointing cleanly
        model.eval()
        eval_calls = 0

        def _counting_eval_ckpt(*args, **kwargs):
            nonlocal eval_calls
            eval_calls += 1
            return orig_ckpt(*args, **kwargs)

        with torch.no_grad(), mock.patch.object(
            torch_checkpoint, "checkpoint", side_effect=_counting_eval_ckpt
        ):
            eval_out = model(input_ids=input_ids, use_cache=False)
            self.assertTrue(torch.isfinite(eval_out.logits).all())
        self.assertEqual(eval_calls, 0)


if __name__ == "__main__":
    unittest.main()
