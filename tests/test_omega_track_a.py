from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest
from typing import Any, Dict, List, Sequence, Tuple

import torch
from safetensors.torch import save_file
from transformers.models.qwen3_5_moe import Qwen3_5MoeForCausalLM, Qwen3_5MoeTextConfig

from armstrong.cerebellum.mcp_hot_registry import McpHotToolRegistry
from armstrong.cerebellum.skill_compiler import CerebellarSkillCompiler, VerifiedToolStep
from armstrong.config import ChapSurgeryConfig, SubstrateConfig
from armstrong.cortex.case_dynamic_k import (
    CaseDynamicKConfig,
    CaseDynamicKRouter,
    CaseRoutingDecision,
)
from armstrong.cortex.chap_surgery import (
    BoundaryDistillationTrainer,
    BrodmannLaminarMask,
    ChapSaliencyProfiler,
    IterativeChapSvdSurgeon,
    SvdExpertCompressionSpec,
)
from armstrong.cortex.packer import CheckpointSurgicalPacker
from armstrong.cortex.substrate import CorticalSubstrate, SyntheticQwen36MoE
from armstrong.memory.hipporag_graph import HippoRagMemory, KnowledgeTriple
from armstrong.runtime.cognitive_grammar import (
    GrammarEventKind,
    StreamingCognitiveParser,
    build_obs_token_mask,
    extract_obs_char_spans,
    extract_verified_skill_traces,
    format_branch_close,
    format_branch_open,
    format_call,
    format_cortex_block,
    format_cortex_close,
    format_cortex_open,
    format_legacy_call,
    format_nocicept,
    format_obs,
    format_verify,
    parse_cognitive_grammar,
)
from armstrong.subcortical.mtp_free_energy import ComputeRegime
from armstrong.subcortical.thalamus_gate import ThalamusSensoryGate
from armstrong.training.distill_rewriter import DistillationTrajectoryRewriter


class _MockFastTokenizer:
    """Whitespace + tag-aware mock fast tokenizer returning exact offset_mapping."""

    def __init__(self) -> None:
        self._vocab: Dict[str, int] = {}
        self._inv: Dict[int, str] = {}

    def _intern(self, tok: str) -> int:
        if tok not in self._vocab:
            tid = len(self._vocab) + 1
            self._vocab[tok] = tid
            self._inv[tid] = tok
        return self._vocab[tok]

    def _split_with_offsets(self, text: str) -> Tuple[List[int], List[Tuple[int, int]]]:
        ids: List[int] = []
        offsets: List[Tuple[int, int]] = []
        i = 0
        n = len(text)
        while i < n:
            if text[i] == "<":
                gt = text.find(">", i)
                end = (gt + 1) if gt != -1 else n
            else:
                nxt = text.find("<", i)
                stop = nxt if nxt != -1 else n
                sp = text.find(" ", i, stop)
                end = (sp + 1) if sp != -1 else stop
            piece = text[i:end]
            ids.append(self._intern(piece))
            offsets.append((i, end))
            i = end
        return ids, offsets

    def __call__(
        self,
        text: str,
        return_offsets_mapping: bool = False,
        add_special_tokens: bool = False,
    ) -> Dict[str, Any]:
        ids, offsets = self._split_with_offsets(text)
        out: Dict[str, Any] = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offsets
        return out

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        ids, _ = self._split_with_offsets(text)
        return ids

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        return "".join(self._inv.get(int(t), "") for t in token_ids)


class _MockSlowUtf8ByteTokenizer:
    """Slow tokenizer without offset_mapping that splits into individual UTF-8 bytes."""

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        return list(text.encode("utf-8"))

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        return bytes(int(b) for b in token_ids).decode("utf-8", errors="replace")


def _make_seeded_registry() -> McpHotToolRegistry:
    hippo = HippoRagMemory()
    hippo.ingest_triple(
        KnowledgeTriple(
            subject="Project Armstrong",
            relation="launched in year",
            obj="2026",
            surprise=1.5,
            source="unit_test_fact",
        )
    )
    return McpHotToolRegistry(hipporag=hippo, sandbox_timeout_sec=2.0)


def _make_synthetic_substrate(
    num_layers: int = 4,
    num_experts: int = 16,
    hidden_size: int = 32,
    moe_inter: int = 16,
    top_k: int = 8,
    seed: int = 1969,
) -> CorticalSubstrate:
    cfg = SubstrateConfig(
        hf_repo_id="synthetic/qwen36-track-a",
        architecture="SyntheticQwen36MoE",
        model_type="synthetic_qwen36_moe",
        num_hidden_layers=num_layers,
        hidden_size=hidden_size,
        num_experts=num_experts,
        num_experts_per_tok=top_k,
        moe_intermediate_size=moe_inter,
        shared_expert_intermediate_size=moe_inter,
        full_attention_interval=4,
        mtp_num_hidden_layers=1,
        vocab_size=128,
    )
    gen = torch.Generator().manual_seed(seed)
    model = SyntheticQwen36MoE(cfg)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn(p.shape, generator=gen, dtype=p.dtype) * 0.08)
    return CorticalSubstrate(model=model, cfg=cfg)


def _make_hf_qwen35_substrate(
    num_layers: int = 4,
    num_experts: int = 16,
    hidden_size: int = 64,
    moe_inter: int = 32,
    top_k: int = 8,
    seed: int = 1969,
) -> CorticalSubstrate:
    hf_cfg = Qwen3_5MoeTextConfig(
        vocab_size=128,
        hidden_size=hidden_size,
        moe_intermediate_size=moe_inter,
        shared_expert_intermediate_size=moe_inter,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=num_experts,
        num_experts_per_tok=top_k,
        full_attention_interval=4,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        tie_word_embeddings=False,
    )
    model = Qwen3_5MoeForCausalLM(hf_cfg)
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            if p.is_floating_point():
                p.copy_(torch.randn(p.shape, generator=gen, dtype=p.dtype) * 0.05)
    sub_cfg = SubstrateConfig(
        hf_repo_id="hf/tiny-qwen3_5-moe",
        architecture="Qwen3_5MoeForCausalLM",
        model_type="qwen3_5_moe_text",
        num_hidden_layers=num_layers,
        hidden_size=hidden_size,
        num_experts=num_experts,
        num_experts_per_tok=top_k,
        moe_intermediate_size=moe_inter,
        shared_expert_intermediate_size=moe_inter,
        full_attention_interval=4,
        mtp_num_hidden_layers=1,
        vocab_size=128,
    )
    return CorticalSubstrate(model=model, cfg=sub_cfg)


def _make_calibration_batches(
    vocab_size: int = 128,
    num_batches: int = 3,
    seq_len: int = 8,
    seed: int = 1969,
) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
    gen = torch.Generator().manual_seed(seed)
    reason = [torch.randint(0, vocab_size, (1, seq_len), generator=gen) for _ in range(num_batches)]
    trivia = [torch.randint(0, vocab_size, (1, seq_len), generator=gen) for _ in range(num_batches)]
    arith = [torch.randint(0, vocab_size, (1, seq_len), generator=gen) for _ in range(num_batches)]
    return reason, trivia, arith


class TestCognitiveGrammarAndStreaming(unittest.TestCase):
    def test_deterministic_formatting_and_full_tag_roundtrip(self) -> None:
        inner = (
            "Checking claim. "
            + format_nocicept("CALC", 0.92)
            + format_call("sympy_calc", {"expression": "17*19"})
            + format_obs("sympy_calc", "323")
            + format_verify("PASS", "sympy_calc")
            + format_branch_open("b1", 0.875)
            + format_legacy_call("python_sandbox", {"code": "if 2 < 5: print((3 + 4) * 2)"})
            + format_obs("python_sandbox", "14")
            + format_verify("PASS", "python_sandbox")
            + format_branch_close()
        )
        doc = format_cortex_block(inner, mode="S2")
        events = parse_cognitive_grammar(doc)

        kinds = [e.kind for e in events]
        self.assertEqual(
            kinds,
            [
                GrammarEventKind.CORTEX_OPEN,
                GrammarEventKind.NOCICEPT,
                GrammarEventKind.CALL,
                GrammarEventKind.OBS,
                GrammarEventKind.VERIFY,
                GrammarEventKind.BRANCH_OPEN,
                GrammarEventKind.CALL,
                GrammarEventKind.OBS,
                GrammarEventKind.VERIFY,
                GrammarEventKind.BRANCH_CLOSE,
                GrammarEventKind.CORTEX_CLOSE,
            ],
        )
        self.assertEqual(events[0].mode, "S2")
        self.assertEqual(events[1].organ, "CALC")
        self.assertAlmostEqual(events[1].confidence or 0.0, 0.92, places=4)
        self.assertEqual(events[2].tool_name, "sympy_calc")
        self.assertEqual(events[2].kwargs, {"expression": "17*19"})
        self.assertFalse(events[2].is_legacy)
        self.assertEqual(events[3].body, "323")
        self.assertEqual(events[4].status, "PASS")
        self.assertEqual(events[4].source, "sympy_calc")
        self.assertEqual(events[5].branch_id, "b1")
        self.assertAlmostEqual(events[5].branch_score or 0.0, 0.875, places=4)
        self.assertTrue(events[6].is_legacy)
        self.assertEqual(events[6].tool_name, "python_sandbox")
        self.assertEqual(events[6].kwargs["code"], "if 2 < 5: print((3 + 4) * 2)")

    def test_streaming_parser_emits_midstream_char_by_char_and_chunked(self) -> None:
        doc = (
            '<cortex mode="S2">Need fact '
            '<nocicept organ="FACT" conf="0.91"/>'
            '<call tool="hipporag_query">{"query": "Armstrong launch"}</call>'
            '<obs tool="hipporag_query">2026</obs>'
            '<verify status="PASS" source="hipporag_query"/>'
            " Done.</cortex>"
        )
        batch_events = parse_cognitive_grammar(doc)

        # Feed 1 char at a time and check immediate mid-stream emission on closing `>`
        char_parser = StreamingCognitiveParser()
        streamed: List[Any] = []
        nocicept_emitted_at = -1
        call_emitted_at = -1
        for idx, ch in enumerate(doc):
            evs = char_parser.feed(ch)
            for ev in evs:
                streamed.append(ev)
                if ev.kind == GrammarEventKind.NOCICEPT:
                    nocicept_emitted_at = idx + 1
                elif ev.kind == GrammarEventKind.CALL:
                    call_emitted_at = idx + 1
        streamed.extend(char_parser.flush())

        self.assertEqual([(e.kind, e.start, e.end, e.kwargs) for e in streamed],
                         [(e.kind, e.start, e.end, e.kwargs) for e in batch_events])
        # Verify mid-stream immediacy: emitted on exact closing char, well before end of doc
        self.assertEqual(nocicept_emitted_at, batch_events[1].end)
        self.assertLess(nocicept_emitted_at, len(doc))
        self.assertEqual(call_emitted_at, batch_events[2].end)
        self.assertLess(call_emitted_at, len(doc))

    def test_obs_spans_and_token_mask_fast_slow_and_byte_fallback(self) -> None:
        text = (
            'Compute <call tool="sympy_calc">{"expression": "6*7"}</call>'
            '<obs tool="sympy_calc">42 ✓</obs>'
            '<verify status="PASS" source="sympy_calc"/> Answer is 42.'
        )
        spans = extract_obs_char_spans(text)
        self.assertEqual(len(spans), 1)
        s0, e0 = spans[0]
        self.assertEqual(text[s0:e0], '<obs tool="sympy_calc">42 ✓</obs>')

        # 1. Fast tokenizer (offset_mapping)
        fast_tok = _MockFastTokenizer()
        fast_ids = fast_tok.encode(text)
        fast_mask = build_obs_token_mask(text, token_ids=fast_ids, tokenizer=fast_tok)
        self.assertEqual(len(fast_mask), len(fast_ids))
        self.assertIn(0, fast_mask)
        self.assertIn(1, fast_mask)
        for tid, m_val in zip(fast_ids, fast_mask):
            piece = fast_tok.decode([tid])
            if piece in ('<obs tool="sympy_calc">', "42 ", "✓", "</obs>"):
                self.assertEqual(m_val, 0, msg=f"Expected 0 on obs token {piece!r}")
            elif "Compute" in piece or "Answer" in piece or "verify" in piece:
                self.assertEqual(m_val, 1, msg=f"Expected 1 on cortical token {piece!r}")

        # 2. Slow multi-byte UTF-8 tokenizer (decode-alignment)
        slow_tok = _MockSlowUtf8ByteTokenizer()
        slow_ids = slow_tok.encode(text)
        slow_mask = build_obs_token_mask(text, token_ids=slow_ids, tokenizer=slow_tok)
        self.assertEqual(len(slow_mask), len(slow_ids))
        obs_byte_len = len(text[s0:e0].encode("utf-8"))
        self.assertEqual(slow_mask.count(0), obs_byte_len)

        # 3. Byte fallback (tokenizer=None)
        byte_mask = build_obs_token_mask(text)
        self.assertEqual(byte_mask, slow_mask)

    def test_extract_verified_skill_traces_and_compiler_compatibility(self) -> None:
        steps_xml = []
        for idx, (expr, out) in enumerate([("2+3", "5"), ("5*4", "20"), ("20-6", "14"), ("14/2", "7")]):
            steps_xml.append(
                format_call("sympy_calc", {"expression": expr})
                + format_obs("sympy_calc", out)
                + format_verify("PASS", "sympy_calc")
            )
        # Add a failed chain (only 2 verified then FAIL) that must NOT be harvested
        failed_xml = (
            format_call("sympy_calc", {"expression": "1+1"})
            + format_obs("sympy_calc", "2")
            + format_verify("PASS", "sympy_calc")
            + format_call("sympy_calc", {"expression": "bad"})
            + format_obs("sympy_calc", "ERROR")
            + format_verify("FAIL", "sympy_calc")
        )
        doc = format_cortex_block("".join(steps_xml), mode="S2") + format_cortex_block(failed_xml, mode="S2")
        traces = extract_verified_skill_traces(doc, min_steps=4)
        self.assertEqual(len(traces), 1)
        self.assertEqual(len(traces[0]), 4)
        for step_dict in traces[0]:
            norm = CerebellarSkillCompiler._normalize_step(step_dict)
            self.assertIsInstance(norm, VerifiedToolStep)
            self.assertEqual(norm.tool_name, "sympy_calc")
            self.assertIsNotNone(norm.python_expr)


class TestThalamusObsPrefillSkip(unittest.TestCase):
    def test_obs_prefill_skip_mask_and_layer_range_gating(self) -> None:
        gate = ThalamusSensoryGate(max_chars=512, enable_prefill_skip=True, skip_layer_range=(24, 36))
        text = 'Reason <obs tool="web">dense payload</obs> Continue'
        fast_tok = _MockFastTokenizer()
        ids = fast_tok.encode(text)

        bool_mask = gate.compute_obs_prefill_skip_mask(text, token_ids=ids, tokenizer=fast_tok)
        int_mask = gate.compute_obs_prefill_skip_mask(text, token_ids=ids, tokenizer=fast_tok, as_int=True)
        self.assertEqual(len(bool_mask), len(ids))
        self.assertEqual([int(b) for b in bool_mask], int_mask)
        self.assertTrue(any(bool_mask))
        self.assertFalse(all(bool_mask))

        # Layer range gating: default layers 24..36 (24 <= l < 36)
        self.assertFalse(gate.should_skip_routed_moe_for_span(True, 23))
        self.assertTrue(gate.should_skip_routed_moe_for_span(True, 24))
        self.assertTrue(gate.should_skip_routed_moe_for_span(True, 35))
        self.assertFalse(gate.should_skip_routed_moe_for_span(True, 36))
        self.assertFalse(gate.should_skip_routed_moe_for_span(False, 28))

        # Disabled prefill skip never skips
        gate_off = ThalamusSensoryGate(enable_prefill_skip=False, skip_layer_range=(24, 36))
        self.assertFalse(gate_off.should_skip_routed_moe_for_span(True, 28))

        # Fuzz-hardened null/empty safety
        self.assertEqual(gate.compute_obs_prefill_skip_mask(""), [])


class TestDistillRewriterBrainV1(unittest.TestCase):
    def setUp(self) -> None:
        self.registry = _make_seeded_registry()
        self.thalamus = ThalamusSensoryGate(max_chars=512)

    def test_brain_v1_rewrites_all_four_tools_and_keeps_legacy_default(self) -> None:
        teacher_trace = (
            "Step 1: <<17*19=323>>.\n"
            "Step 2: [Z3: x + y == 10; x - y == 2 => x=6, y=4].\n"
            "Step 3: ```python\nprint(sum(range(1, 11)))\n``` => 55.\n"
            "Step 4: [FACT: Project Armstrong launch year => 2026]."
        )
        legacy_rewriter = DistillationTrajectoryRewriter(self.registry, thalamus=self.thalamus)
        self.assertEqual(legacy_rewriter.format_style, "legacy")
        traj_legacy = legacy_rewriter.rewrite(teacher_trace)
        self.assertTrue(traj_legacy.all_verified)
        self.assertIn("<CALL:sympy_calc(", traj_legacy.rewritten_text)
        self.assertNotIn("<cortex", traj_legacy.rewritten_text)

        v1_rewriter = DistillationTrajectoryRewriter(
            self.registry, thalamus=self.thalamus, format_style="brain_v1"
        )
        traj_v1 = v1_rewriter.rewrite(teacher_trace)
        self.assertTrue(traj_v1.all_verified)
        self.assertTrue(traj_v1.rewritten_text.startswith('<cortex mode="S2">'))
        self.assertTrue(traj_v1.rewritten_text.endswith("</cortex>"))
        self.assertIn('<nocicept organ="CALC"', traj_v1.rewritten_text)
        self.assertIn('<nocicept organ="FORMAL"', traj_v1.rewritten_text)
        self.assertIn('<nocicept organ="FACT"', traj_v1.rewritten_text)
        self.assertIn('<call tool="sympy_calc">', traj_v1.rewritten_text)
        self.assertIn('<verify status="PASS" source="sympy_calc"/>', traj_v1.rewritten_text)
        self.assertEqual(len(traj_v1.obs_char_spans), 4)
        for s, e in traj_v1.obs_char_spans:
            seg = traj_v1.rewritten_text[s:e]
            self.assertTrue(seg.startswith("<obs ") and seg.endswith("</obs>"))

        # Harvest directly into 4-step VerifiedToolStep trace!
        traces = extract_verified_skill_traces(traj_v1.rewritten_text, min_steps=4)
        self.assertEqual(len(traces), 1)
        self.assertEqual(len(traces[0]), 4)

        # Hallucinated claim emits FAIL and rejects trajectory
        bad = v1_rewriter.rewrite("Wrong math <<17*19=999>>.")
        self.assertFalse(bad.all_verified)
        self.assertIn('<verify status="FAIL" source="sympy_calc"/>', bad.rewritten_text)


class TestCaseDynamicKRouter(unittest.TestCase):
    def test_contribution_selection_floor_renorm_and_instant_escalation(self) -> None:
        cfg = CaseDynamicKConfig(k_min=4, k_max=8, eta_case=0.80, escalation_threshold=0.70)
        # Expert 5 has 5x higher norm proxy nu than others, so it must rank first in contribution
        nu = torch.ones(16, dtype=torch.float32)
        nu[5] = 5.0
        router = CaseDynamicKRouter(cfg=cfg, expert_norm_proxies={0: nu})

        # Token 0: peaked logits (should hit k_min=4 hard floor, never drop below 4!)
        # Token 1: flat logits across top-8 (should keep more experts, K > 4)
        logits = torch.full((2, 16), -5.0)
        logits[0, 5] = 6.0
        logits[0, 1] = 2.0
        logits[0, 2] = 1.0
        logits[0, 3] = 0.5
        logits[1, :8] = 1.0
        logits[1, 5] = -5.0  # remove high-norm expert from token 1's top-8 so flat contribs need K=7
        logits[1, 8] = 1.0

        dec = router.select_experts(0, logits)
        self.assertIsInstance(dec, CaseRoutingDecision)
        self.assertFalse(dec.escalated)
        self.assertEqual(int(dec.active_k_per_token[0].item()), 4)
        self.assertGreater(int(dec.active_k_per_token[1].item()), 4)
        self.assertEqual(int(dec.selected_experts[0, 0].item()), 5)

        # Zero-GEMM sentinel (num_experts=16) and weight=0.0 on skipped slots for token 0
        self.assertTrue(bool((dec.selected_experts[0, 4:] == 16).all().item()))
        self.assertTrue(bool((dec.routing_weights[0, 4:] == 0.0).all().item()))
        # Closed-form renormalization sums to 1.0 per token
        self.assertTrue(torch.allclose(dec.routing_weights.sum(dim=-1), torch.ones(2), atol=1e-5))
        # Masked logits softmax matches renormalized weights exactly
        masked_probs = torch.softmax(dec.masked_logits, dim=-1)
        for t_idx in range(2):
            k_t = int(dec.active_k_per_token[t_idx].item())
            kept_ids = dec.selected_experts[t_idx, :k_t]
            self.assertTrue(
                torch.allclose(masked_probs[t_idx, kept_ids], dec.routing_weights[t_idx, :k_t], atol=1e-5)
            )

        # Instant Escalation 1: SYSTEM2_DELIBERATE -> forces K=8 on all tokens
        dec_s2 = router.select_experts(0, logits, free_energy_regime=ComputeRegime.SYSTEM2_DELIBERATE)
        self.assertTrue(dec_s2.escalated)
        self.assertEqual(dec_s2.escalation_reason, "SYSTEM2_DELIBERATE")
        self.assertTrue(bool((dec_s2.active_k_per_token == 8).all().item()))
        self.assertEqual(dec_s2.flop_savings_ratio, 0.0)

        # Instant Escalation 2: ghost_alarm_active -> forces K=8
        dec_ghost = router.select_experts(0, logits, ghost_alarm_active=True)
        self.assertTrue(dec_ghost.escalated)
        self.assertEqual(dec_ghost.escalation_reason, "GHOST_ALARM_ACTIVE")
        self.assertTrue(bool((dec_ghost.active_k_per_token == 8).all().item()))

        # Instant Escalation 3: epistemic_hunger >= threshold -> forces K=8
        dec_hunger = router.select_experts(0, logits, epistemic_hunger=0.75)
        self.assertTrue(dec_hunger.escalated)
        self.assertEqual(dec_hunger.escalation_reason, "EPISTEMIC_HUNGER")
        self.assertTrue(bool((dec_hunger.active_k_per_token == 8).all().item()))

    def test_attach_to_synthetic_and_real_hf_qwen35_moe(self) -> None:
        # 1. SyntheticQwen36MoE (nn.ModuleList)
        syn_sub = _make_synthetic_substrate(num_layers=4, num_experts=16, hidden_size=32, moe_inter=16, top_k=8)
        # Sharpen router weights slightly so routine S1 tokens trigger dynamic-K savings
        with torch.no_grad():
            for _l, _mlp, gate in syn_sub.discover_moe_blocks():
                gate.weight.mul_(4.0)

        case_syn = CaseDynamicKRouter(CaseDynamicKConfig(k_min=4, k_max=8, eta_case=0.75, norm_proxy_mode="spectral"))
        proxies_syn = case_syn.estimate_expert_norm_proxies(syn_sub)
        self.assertEqual(len(proxies_syn), 4)
        self.assertTrue(all(tuple(v.shape) == (16,) and torch.isfinite(v).all() for v in proxies_syn.values()))

        # Online EMA update
        updated = case_syn.update_ema_norms(0, torch.tensor([0, 1, 0]), torch.tensor([2.0, 0.5, 4.0]))
        self.assertEqual(tuple(updated.shape), (16,))

        case_syn.attach_to_substrate(syn_sub)
        x = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)
        with torch.no_grad():
            out_s1 = syn_sub.model(x)
        self.assertTrue(torch.isfinite(out_s1["logits"]).all())
        rep_s1 = case_syn.telemetry_report()
        self.assertGreater(rep_s1["flop_savings_ratio"], 0.0)
        self.assertGreaterEqual(rep_s1["mean_active_k"], 4.0)
        self.assertLess(rep_s1["mean_active_k"], 8.0)

        # Escalate to SYSTEM2_DELIBERATE and verify K=8
        case_syn.reset_telemetry()
        case_syn.set_cognitive_state(free_energy_regime=ComputeRegime.SYSTEM2_DELIBERATE)
        with torch.no_grad():
            out_s2 = syn_sub.model(x)
        self.assertTrue(torch.isfinite(out_s2["logits"]).all())
        self.assertAlmostEqual(case_syn.telemetry_report()["mean_active_k"], 8.0, places=5)
        case_syn.detach()

        # 2. Real HF Qwen3_5MoeForCausalLM (3D fused gate_up_proj/down_proj + Zero-GEMM Sentinel)
        hf_sub = _make_hf_qwen35_substrate(num_layers=4, num_experts=16, hidden_size=64, moe_inter=32, top_k=8)
        with torch.no_grad():
            for _l, _mlp, gate in hf_sub.discover_moe_blocks():
                gate.weight.mul_(5.0)

        case_hf = CaseDynamicKRouter(CaseDynamicKConfig(k_min=4, k_max=8, eta_case=0.75, norm_proxy_mode="frobenius"))
        proxies_hf = case_hf.estimate_expert_norm_proxies(hf_sub)
        self.assertEqual(len(proxies_hf), 4)
        case_hf.attach_to_substrate(hf_sub)

        with torch.no_grad():
            hf_out_s1 = hf_sub.model(x, use_cache=False)
            # Also verify single-token decode (T=1, exercises batched_mm path with sentinel clamping!)
            hf_out_t1 = hf_sub.model(x[:, :1], use_cache=False)
        self.assertTrue(torch.isfinite(hf_out_s1.logits).all())
        self.assertTrue(torch.isfinite(hf_out_t1.logits).all())
        # Verify real sentinel expert_id == 16 was emitted to Qwen3_5MoeExperts without crashing or NaN!
        any_sentinel = any(
            bool((dec.selected_experts == 16).any().item()) for dec in case_hf.latest_decisions.values()
        )
        self.assertTrue(any_sentinel)
        self.assertGreater(case_hf.telemetry_report()["flop_savings_ratio"], 0.0)

        case_hf.reset_telemetry()
        case_hf.set_cognitive_state(ghost_alarm_active=True)
        with torch.no_grad():
            hf_out_s2 = hf_sub.model(x, use_cache=False)
        self.assertTrue(torch.isfinite(hf_out_s2.logits).all())
        self.assertAlmostEqual(case_hf.telemetry_report()["mean_active_k"], 8.0, places=5)
        case_hf.detach()
        # Verify clean detach restored _is_expert_parallel to False
        for _l, mlp, _gate in hf_sub.discover_moe_blocks():
            self.assertFalse(bool(getattr(mlp.experts, "_is_expert_parallel", False)))


class TestIterativeChapSvdBoundaryAndPacker(unittest.TestCase):
    def test_multi_gen_chap_svd_locks_boundary_distill_and_packer_synthetic(self) -> None:
        teacher = _make_synthetic_substrate(num_layers=4, num_experts=16, hidden_size=32, moe_inter=16, top_k=4)
        student = copy.deepcopy(teacher)
        reason_b, trivia_b, arith_b = _make_calibration_batches(vocab_size=128, num_batches=3, seq_len=8, seed=1969)

        chap_cfg = ChapSurgeryConfig(
            super_expert_top_quantile=0.0625,  # 1 super expert / layer
            outlier_expert_lock_ratio=0.0625,  # 1 outlier expert / layer
            min_active_experts_per_layer=4,
            sensory_retention=0.75,
            associative_retention=0.50,
            prefrontal_retention=0.75,
        )
        profiler = ChapSaliencyProfiler(teacher.cfg, chap_cfg)
        profiler.accumulate_split(teacher, reason_b, "reason")
        profiler.accumulate_split(teacher, trivia_b, "trivia")
        profiler.accumulate_split(teacher, arith_b, "arith")

        # Snapshot protected modules BEFORE SVD (shared experts & MTP head)
        mtp_proj_before = student.model.mtp_proj.weight.detach().clone()
        mtp_head_before = student.model.mtp_head.weight.detach().clone()
        shared_before = {
            l_idx: mlp.shared_expert.down_proj.weight.detach().clone()
            for l_idx, mlp, _ in student.discover_moe_blocks()
        }

        surgeon = IterativeChapSvdSurgeon(
            generation_retentions=(0.65, 0.45, 0.30),
            svd_layer_frac_range=(0.25, 0.75),  # associative layers 1..2 on 4-layer model
            svd_energy_threshold=0.90,
            svd_max_rank_ratio=0.50,
            svd_min_rank=2,
            cold_expert_bottom_fraction=0.50,
        )

        # First verify pure SVD lock invariants BEFORE distillation touches weights
        gen1_mask = surgeon.build_generation_mask(profiler, target_overall_retention=0.65, generation=1)
        locked_snapshots: Dict[Tuple[int, int], torch.Tensor] = {}
        for l_idx, mlp, _ in student.discover_moe_blocks():
            spec = gen1_mask.layers[l_idx]
            for e_id in set(spec.super_experts) | set(spec.outlier_experts):
                locked_snapshots[(l_idx, e_id)] = mlp.experts[e_id].down_proj.weight.detach().clone()

        svd_specs = surgeon.apply_intra_expert_svd(student, gen1_mask)
        self.assertGreater(len(svd_specs), 0)
        for sp_item in svd_specs:
            self.assertLessEqual(sp_item.retained_rank, max(2, sp_item.full_rank // 2))
            self.assertGreater(sp_item.energy_retained, 0.0)
            # Confirm locked experts were NEVER touched by SVD
            spec_l = gen1_mask.layers[sp_item.layer_idx]
            self.assertNotIn(sp_item.expert_id, spec_l.super_experts)
            self.assertNotIn(sp_item.expert_id, spec_l.outlier_experts)

        # Verify bitwise preservation of SUPER, outlier, shared, and MTP weights under SVD!
        for (l_idx, e_id), orig_w in locked_snapshots.items():
            cur_w = student.model.layers[l_idx]["mlp"].experts[e_id].down_proj.weight
            self.assertTrue(torch.equal(orig_w, cur_w))
        for l_idx, orig_sh in shared_before.items():
            cur_sh = student.model.layers[l_idx]["mlp"].shared_expert.down_proj.weight
            self.assertTrue(torch.equal(orig_sh, cur_sh))
        self.assertTrue(torch.equal(mtp_proj_before, student.model.mtp_proj.weight))
        self.assertTrue(torch.equal(mtp_head_before, student.model.mtp_head.weight))

        # Verify actual numerical rank of a compressed matrix matches retained_rank
        first_svd = svd_specs[0]
        comp_w = getattr(
            student.model.layers[first_svd.layer_idx]["mlp"].experts[first_svd.expert_id],
            first_svd.proj_name,
        ).weight
        self.assertLessEqual(int(torch.linalg.matrix_rank(comp_w.float()).item()), first_svd.retained_rank)

        # Now run full 3-generation schedule WITH #47467-safe BoundaryDistillationTrainer
        student_sched = copy.deepcopy(teacher)
        trainer = BoundaryDistillationTrainer(lr=2e-3, beta_hidden=0.5, seed=1969, enable_safe_checkpointing=True)
        reports = surgeon.run_schedule(
            student_substrate=student_sched,
            profiler=profiler,
            teacher_substrate=teacher,
            reason_batches=reason_b,
            trainer=trainer,
            heal_steps_per_gen=3,
        )
        self.assertEqual(len(reports), 3)
        # Monotonic nesting: Gen 3 active <= Gen 2 active <= Gen 1 active
        for l_idx in range(4):
            a1 = set(reports[0].mask.layers[l_idx].active_experts)
            a2 = set(reports[1].mask.layers[l_idx].active_experts)
            a3 = set(reports[2].mask.layers[l_idx].active_experts)
            self.assertTrue(a3.issubset(a2))
            self.assertTrue(a2.issubset(a1))

        # Boundary distillation verified #47467 safe + finite decreasing loss
        bd_res = reports[-1].boundary_distillation
        self.assertIsNotNone(bd_res)
        assert bd_res is not None
        self.assertEqual(bd_res.steps_run, 3)
        self.assertGreater(len(bd_res.checkpointing_audit.get("wrapped_mixers", [])), 0)
        self.assertLess(bd_res.final_loss, bd_res.initial_loss)

        # Pack Gen-3 SVD checkpoint & round-trip through CorticalSubstrate.from_pruned_checkpoint!
        gen3_mask = reports[-1].mask
        with tempfile.TemporaryDirectory() as tmpdir:
            src_dir = Path(tmpdir) / "src_ckpt"
            out_dir = Path(tmpdir) / "packed_gen3"
            src_dir.mkdir(parents=True, exist_ok=True)
            save_file(student_sched.model.state_dict(), str(src_dir / "model.safetensors"))
            raw_cfg = {
                "model_type": "synthetic_qwen36_moe",
                "architectures": ["SyntheticQwen36MoE"],
                "num_hidden_layers": teacher.cfg.num_hidden_layers,
                "hidden_size": teacher.cfg.hidden_size,
                "num_experts": teacher.cfg.num_experts,
                "num_experts_per_tok": teacher.cfg.num_experts_per_tok,
                "moe_intermediate_size": teacher.cfg.moe_intermediate_size,
                "shared_expert_intermediate_size": teacher.cfg.shared_expert_intermediate_size,
                "vocab_size": teacher.cfg.vocab_size,
            }
            (src_dir / "config.json").write_text(json.dumps(raw_cfg), encoding="utf-8")

            packer = CheckpointSurgicalPacker(gen3_mask)
            pack_stats = packer.pack_directory(src_dir, out_dir, num_workers=1)
            self.assertGreater(pack_stats["params_excised"], 0)

            patched_cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
            surgery_meta = patched_cfg["armstrong_surgery"]
            self.assertEqual(surgery_meta["surgery_generation"], 3)
            self.assertIsInstance(surgery_meta["svd_compressed_experts"], dict)
            self.assertGreater(len(surgery_meta["svd_compressed_experts"]), 0)

            reloaded = CorticalSubstrate.from_pruned_checkpoint(out_dir, device_map="cpu", dtype=torch.float32)
            self.assertIsNotNone(reloaded.laminar_mask)
            self.assertEqual(reloaded.laminar_mask.surgery_generation, 3)
            self.assertEqual(len(reloaded.ghost_router_weights), 4)
            with torch.no_grad():
                out_reload = reloaded.model(reason_b[0])
            self.assertTrue(torch.isfinite(out_reload["logits"]).all())

    def test_real_hf_qwen35_moe_3d_svd_boundary_distill_and_packer_roundtrip(self) -> None:
        teacher = _make_hf_qwen35_substrate(num_layers=4, num_experts=16, hidden_size=64, moe_inter=32, top_k=4)
        student = copy.deepcopy(teacher)
        reason_b, trivia_b, arith_b = _make_calibration_batches(vocab_size=128, num_batches=2, seq_len=6, seed=1969)

        chap_cfg = ChapSurgeryConfig(
            super_expert_top_quantile=0.0625,
            outlier_expert_lock_ratio=0.0625,
            min_active_experts_per_layer=4,
            sensory_retention=0.75,
            associative_retention=0.50,
            prefrontal_retention=0.75,
        )
        profiler = ChapSaliencyProfiler(teacher.cfg, chap_cfg)
        profiler.accumulate_split(teacher, reason_b, "reason")
        profiler.accumulate_split(teacher, trivia_b, "trivia")
        profiler.accumulate_split(teacher, arith_b, "arith")

        surgeon = IterativeChapSvdSurgeon(
            generation_retentions=(0.625, 0.375),
            svd_layer_frac_range=(0.25, 0.75),
            svd_energy_threshold=0.90,
            svd_max_rank_ratio=0.50,
            svd_min_rank=2,
        )
        trainer = BoundaryDistillationTrainer(lr=1e-3, beta_hidden=0.5, seed=1969, enable_safe_checkpointing=True)
        reports = surgeon.run_schedule(
            student_substrate=student,
            profiler=profiler,
            teacher_substrate=teacher,
            reason_batches=reason_b,
            trainer=trainer,
            heal_steps_per_gen=2,
        )
        self.assertEqual(len(reports), 2)
        self.assertGreater(len(reports[-1].svd_specs), 0)

        # Verify #47467 invariant: NO Qwen3_5MoeExperts module has gradient_checkpointing=True!
        bd = reports[-1].boundary_distillation
        self.assertIsNotNone(bd)
        assert bd is not None
        self.assertGreater(len(bd.checkpointing_audit["skipped_experts"]), 0)
        self.assertGreater(len(bd.checkpointing_audit["wrapped_mixers"]), 0)
        for name, mod in student.model.named_modules():
            if "experts" in name.lower():
                self.assertFalse(bool(getattr(mod, "gradient_checkpointing", False)))

        # Pack 3D fused HF checkpoint & round-trip through CorticalSubstrate.from_pruned_checkpoint!
        gen2_mask = reports[-1].mask
        with tempfile.TemporaryDirectory() as tmpdir:
            src_dir = Path(tmpdir) / "hf_src"
            out_dir = Path(tmpdir) / "hf_packed_gen2"
            src_dir.mkdir(parents=True, exist_ok=True)
            save_file(student.model.state_dict(), str(src_dir / "model.safetensors"))
            student.model.config.save_pretrained(str(src_dir))

            packer = CheckpointSurgicalPacker(gen2_mask)
            stats = packer.pack_directory(src_dir, out_dir, num_workers=1)
            self.assertGreater(stats["params_excised"], 0)

            cfg_json = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg_json["armstrong_surgery"]["surgery_generation"], 2)
            self.assertGreater(len(cfg_json["armstrong_surgery"]["svd_compressed_experts"]), 0)

            reloaded = CorticalSubstrate.from_pruned_checkpoint(out_dir, device_map="cpu", dtype=torch.float32)
            self.assertEqual(reloaded.laminar_mask.surgery_generation, 2)
            self.assertEqual(len(reloaded.ghost_router_weights), 4)
            with torch.no_grad():
                out_hf = reloaded.model(reason_b[0], use_cache=False)
            self.assertTrue(torch.isfinite(out_hf.logits).all())


if __name__ == "__main__":
    unittest.main()
