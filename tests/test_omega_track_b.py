"""
Project Armstrong — Phase-2 Track B Comprehensive Verification Suite.

Tests all 4 Track B modules with real PyTorch tensors, miniature Hugging Face
``Qwen3_5MoeForCausalLM`` (8L & 12L) hybrid caches, ``SyntheticQwen36MoE``,
mock ``transformers==5.2.x`` ``Qwen3_5MoeDynamicCache``, partially-observable
latent-state Moore environments, REX AST recombination, and Ring-0 AST firewall
plus ``seed=2027`` gauntlet integration.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Tuple
import unittest

import torch
import torch.nn as nn
from transformers.models.qwen3_5_moe import (
    Qwen3_5MoeForCausalLM,
    Qwen3_5MoeTextConfig,
)

from armstrong.config import SubstrateConfig
from armstrong.cortex.recurrent_depth import (
    MacroBlockRecurrentDepthEngine,
    assert_no_moe_expert_checkpointing,
    clamp_swiglu_rms_spikes,
    configure_safe_gradient_checkpointing,
    resolve_macro_block_range,
    snapshot_hybrid_cache,
)
from armstrong.cortex.substrate import SyntheticQwen36MoE
from armstrong.memory.ephemeral_ttt import (
    D8_GROUP,
    EphemeralTaskLoRA,
    GridRuleSymmetrySolver,
    InPlaceTTTAdapter,
    UnifiedFastWeightCoordinator,
    apply_color_bijection,
    apply_d8,
    ast_alpha_rename,
    inverse_perspective_consensus_vote,
    invert_color_bijection,
    invert_d8,
    permute_commutative_clauses,
    score_rule_leave_one_out,
)
from armstrong.memory.titans_adapter import TitansSurpriseMemory
from armstrong.rsi import (
    OPEN_DEV_SEED,
    ArmstrongGauntletSolver,
    SolverResponse,
    audit_ring1_tree,
    evaluate_gauntlet,
)
from armstrong.runtime.frontier_graph import (
    BLOCKED_NOOP,
    UNKNOWN,
    FrontierGraph,
    canonical_obs_hash,
    solve_interactive_env,
)
from armstrong.runtime.tree_search import (
    EvolutionaryCandidate,
    InformationGainTreeVerifier,
    PooledEvolutionarySynthesizer,
    clone_past_key_values,
    recombine_ast_guard_branch,
    recombine_ast_pipeline,
    rex_union_coverage,
    select_complementary_parent_pairs,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_mini_hf_qwen35_moe(num_layers: int = 8) -> Qwen3_5MoeForCausalLM:
    cfg = Qwen3_5MoeTextConfig(
        vocab_size=128,
        hidden_size=32,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_experts=6,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        full_attention_interval=4,
    )
    gen = torch.Generator().manual_seed(101 + num_layers)
    model = Qwen3_5MoeForCausalLM(cfg).eval()
    with torch.no_grad():
        for p in model.parameters():
            if p.is_floating_point():
                p.copy_(torch.randn(p.shape, generator=gen, dtype=p.dtype) * 0.04)
    return model


def _make_mini_synthetic_moe(num_layers: int = 8) -> SyntheticQwen36MoE:
    cfg = SubstrateConfig(
        num_hidden_layers=num_layers,
        hidden_size=32,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        full_attention_interval=4,
        vocab_size=96,
    )
    gen = torch.Generator().manual_seed(202 + num_layers)
    model = SyntheticQwen36MoE(cfg).eval()
    with torch.no_grad():
        for p in model.parameters():
            if p.is_floating_point():
                p.copy_(torch.randn(p.shape, generator=gen, dtype=p.dtype) * 0.04)
    return model


@dataclass
class _MockQwen35MoeDynamicCache52:
    """Mimics ``transformers==5.2.x`` ``Qwen3_5MoeDynamicCache`` schema."""

    key_cache: List[torch.Tensor] = field(default_factory=list)
    value_cache: List[torch.Tensor] = field(default_factory=list)
    conv_states: List[torch.Tensor] = field(default_factory=list)
    recurrent_states: List[torch.Tensor] = field(default_factory=list)
    ssm_states: List[torch.Tensor] = field(default_factory=list)
    _seen_tokens: int = 0


class _MockDualSchemaLayer(nn.Module):
    def __init__(self, layer_idx: int, hidden_size: int, is_full_attn: bool) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.block_type = "full_attention" if is_full_attn else "linear_attention"
        self.proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor, past_key_values: Any = None) -> torch.Tensor:
        out = hidden_states + 0.05 * torch.tanh(self.proj(hidden_states))
        if isinstance(past_key_values, _MockQwen35MoeDynamicCache52):
            step_kv = out[:, -1:, :].detach().clone()
            if self.block_type == "full_attention":
                past_key_values.key_cache[self.layer_idx] = torch.cat(
                    [past_key_values.key_cache[self.layer_idx], step_kv], dim=1
                )
                past_key_values.value_cache[self.layer_idx] = torch.cat(
                    [past_key_values.value_cache[self.layer_idx], step_kv], dim=1
                )
            else:
                past_key_values.conv_states[self.layer_idx] = past_key_values.conv_states[self.layer_idx] + 1.0
                past_key_values.recurrent_states[self.layer_idx] = (
                    past_key_values.recurrent_states[self.layer_idx] + 1.0
                )
                past_key_values.ssm_states[self.layer_idx] = past_key_values.ssm_states[self.layer_idx] + 1.0
        elif isinstance(past_key_values, list):
            # Tuple/list cache schema
            step_kv = out[:, -1:, :].detach().clone()
            k_old, v_old = past_key_values[self.layer_idx]
            past_key_values[self.layer_idx] = (
                torch.cat([k_old, step_kv], dim=1),
                torch.cat([v_old, step_kv], dim=1),
            )
        return out


class _MockDualSchemaModel(nn.Module):
    def __init__(self, num_layers: int = 8, hidden_size: int = 16, vocab_size: int = 32) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList(
            [_MockDualSchemaLayer(i, hidden_size, ((i + 1) % 4 == 0)) for i in range(num_layers)]
        )
        self.norm = nn.LayerNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)


class _PartiallyObservableKeyEnv:
    """
    Deterministic black-box env where room A looks IDENTICAL before and after pulling
    a hidden switch via action 2:
      - Before switch: action 1 -> room B (dead end), action 2 -> stays in room A (sets hidden_key=True!)
      - Wait: to trigger transition divergence cleanly, let action 1 at room A go to room B when key=False,
        and go to GOAL when key=True; action 2 moves A -> switch_room (sets key=True), action 0 returns to A!
    """

    def __init__(self, step_budget: int = 30) -> None:
        self.num_actions = 4
        self.step_budget = step_budget
        self.room = "A"
        self.has_key = False
        self.goal_reached = False
        self.total_steps_used = 0
        self.action_history: List[int] = []

    def _obs(self, effect: str) -> Dict[str, Any]:
        # Intentionally OMITS has_key so visible observation in room A is aliased!
        return {
            "room": self.room,
            "goal_reached": self.goal_reached,
            "done": self.goal_reached or self.total_steps_used >= self.step_budget,
            "steps_remaining": max(0, self.step_budget - self.total_steps_used),
            "last_effect": effect,
        }

    def reset(self) -> Dict[str, Any]:
        self.room = "A"
        self.has_key = False
        self.goal_reached = False
        self.action_history = []
        return self._obs("reset")

    def step(self, action_id: int) -> Dict[str, Any]:
        self.total_steps_used += 1
        self.action_history.append(int(action_id))
        if self.room == "A":
            if action_id == 0:
                self.room = "B"
                return self._obs("moved_B")
            if action_id == 1:
                if self.has_key:
                    self.room = "GOAL"
                    self.goal_reached = True
                    return self._obs("goal")
                self.room = "C"
                return self._obs("locked_detour_C")
            if action_id == 2:
                self.room = "SWITCH"
                self.has_key = True
                return self._obs("flipped_switch")
            return self._obs("noop")
        if self.room in {"B", "C", "SWITCH"}:
            if action_id == 0:
                self.room = "A"
                return self._obs("returned_A")
            return self._obs("noop")
        return self._obs("already_goal")


class TestMacroBlockRecurrentDepthEngine(unittest.TestCase):
    def test_macro_block_range_auto_adaptation(self) -> None:
        self.assertEqual(resolve_macro_block_range(40, (24, 36)), (24, 36))
        self.assertEqual(resolve_macro_block_range(12, (24, 36)), (4, 12))
        self.assertEqual(resolve_macro_block_range(8, (24, 36)), (4, 8))
        self.assertEqual(resolve_macro_block_range(4, (24, 36)), (0, 4))

        m12 = _make_mini_hf_qwen35_moe(12)
        eng12 = MacroBlockRecurrentDepthEngine(m12)
        self.assertEqual(eng12.layer_range, (4, 12))
        self.assertEqual(eng12.macro_blocks, [(4, 8), (8, 12)])
        self.assertEqual(eng12.full_attention_layers, [7, 11])

    def test_hf_qwen35_moe_exact_plus_one_cache_commit_and_deltanet_isolation(self) -> None:
        model = _make_mini_hf_qwen35_moe(8)
        engine = MacroBlockRecurrentDepthEngine(model, max_unrolls=4, lambda_v=0.3)
        self.assertEqual(engine.layer_range, (4, 8))
        self.assertEqual(engine.full_attention_layers, [7])

        # Prefill 5 tokens with native HF forward to populate DynamicCache (Linear + Full Attn)
        prefill_ids = torch.tensor([[3, 7, 11, 19, 23]], dtype=torch.long)
        with torch.no_grad():
            pre_out = model(prefill_ids, use_cache=True)
        cache = pre_out.past_key_values
        self.assertEqual(int(cache.get_seq_length()), 5)
        self.assertEqual(int(cache.layers[3].keys.shape[2]), 5)
        self.assertEqual(int(cache.layers[7].keys.shape[2]), 5)
        self.assertEqual(int(cache.layers[4].cumulative_length_linear.item()), 5)

        # Single-token decode with 3 forced recurrent unrolls!
        next_tok = torch.tensor([[42]], dtype=torch.long)
        with torch.no_grad():
            rec_out = engine(
                next_tok,
                past_key_values=cache,
                use_cache=True,
                force_unrolls=3,
            )

        self.assertEqual(rec_out.unrolls_executed, 3)
        self.assertTrue(torch.isfinite(rec_out.logits).all())
        self.assertTrue(torch.isfinite(rec_out.hidden_states).all())

        # CRITICAL: KV cache length must increase by EXACT +1 (5 -> 6), NOT +3 (5 -> 8)!
        self.assertEqual(int(cache.layers[3].keys.shape[2]), 6)
        self.assertEqual(int(cache.layers[7].keys.shape[2]), 6)
        self.assertEqual(int(cache.layers[7].values.shape[2]), 6)
        # CRITICAL: Gated-DeltaNet linear layers inside recurrent range must advance EXACT +1 (5 -> 6), never double-updated!
        for lin_idx in (0, 1, 2, 4, 5, 6):
            self.assertEqual(
                int(cache.layers[lin_idx].cumulative_length_linear.item()),
                6,
                msg=f"Linear layer {lin_idx} was double-updated!",
            )

        # Zero lingering hooks on v_proj after forward completes
        for layer in model.model.layers:
            if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "v_proj"):
                self.assertEqual(len(layer.self_attn.v_proj._forward_hooks), 0)

    def test_dual_schema_52x_cache_and_tuple_cache_isolation(self) -> None:
        mock_model = _MockDualSchemaModel(num_layers=8, hidden_size=16, vocab_size=32).eval()
        engine = MacroBlockRecurrentDepthEngine(mock_model, max_unrolls=4)

        # Schema A: transformers==5.2.x Qwen3_5MoeDynamicCache
        cache52 = _MockQwen35MoeDynamicCache52(
            key_cache=[torch.zeros(1, 5, 16) for _ in range(8)],
            value_cache=[torch.zeros(1, 5, 16) for _ in range(8)],
            conv_states=[torch.zeros(1, 16, 4) for _ in range(8)],
            recurrent_states=[torch.zeros(1, 4, 4) for _ in range(8)],
            ssm_states=[torch.zeros(1, 4, 4) for _ in range(8)],
            _seen_tokens=5,
        )
        tok = torch.tensor([[5]], dtype=torch.long)
        with torch.no_grad():
            out52 = engine(tok, past_key_values=cache52, use_cache=True, force_unrolls=4)
        self.assertEqual(out52.unrolls_executed, 4)
        # Full-attn layers (3 and 7) advanced exact +1 (5 -> 6), NOT 5 + 4 = 9!
        self.assertEqual(int(cache52.key_cache[3].shape[1]), 6)
        self.assertEqual(int(cache52.key_cache[7].shape[1]), 6)
        # Linear layers (4, 5, 6) inside recurrent loop incremented by exact 1.0 (NOT 4.0!)
        for lin_idx in (4, 5, 6):
            self.assertAlmostEqual(float(cache52.conv_states[lin_idx][0, 0, 0].item()), 1.0, places=5)
            self.assertAlmostEqual(float(cache52.recurrent_states[lin_idx][0, 0, 0].item()), 1.0, places=5)
            self.assertAlmostEqual(float(cache52.ssm_states[lin_idx][0, 0, 0].item()), 1.0, places=5)

        # Schema C: list/tuple KV cache
        tuple_cache = [(torch.zeros(1, 5, 16), torch.zeros(1, 5, 16)) for _ in range(8)]
        with torch.no_grad():
            out_t = engine(tok, past_key_values=tuple_cache, use_cache=True, force_unrolls=3)
        self.assertEqual(int(out_t.past_key_values[7][0].shape[1]), 6)

    def test_value_residuals_spike_clamping_mtp_fast_exit_and_truncated_bptt_47467(self) -> None:
        # 1. Spike clamping bounds extreme activations while preserving normal tensors
        normal = torch.ones(1, 4, 32) * 0.5
        self.assertTrue(torch.allclose(clamp_swiglu_rms_spikes(normal, max_rms=12.0), normal))
        spiky = torch.ones(1, 4, 32) * 1e5
        clamped = clamp_swiglu_rms_spikes(spiky, max_rms=10.0)
        self.assertTrue(torch.isfinite(clamped).all())
        rms_after = float(torch.sqrt(clamped.pow(2).mean(dim=-1)).max().item())
        self.assertLessEqual(rms_after, 10.01)

        # 2. Dynamic NEXTN MTP KL halting: r=1 fast exit when mtp_head aligns with lm_head
        syn = _make_mini_synthetic_moe(8)
        with torch.no_grad():
            # Align mtp_head with lm_head by making mtp output near-identical logits
            syn.mtp_head.weight.copy_(syn.lm_head.weight)
            syn.mtp_proj.weight.copy_(torch.eye(32) * 10.0)

        eng_fast = MacroBlockRecurrentDepthEngine(syn, max_unrolls=4, tau_halt=5.0, lambda_v=0.35)
        inp = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
        with torch.no_grad():
            out_fast = eng_fast(inp, use_cache=False)
        self.assertEqual(out_fast.unrolls_executed, 1)
        self.assertTrue(out_fast.halted_early)
        self.assertIsNotNone(out_fast.mtp_logits)

        # Tight threshold forces multi-step unroll, and tau_halt=0.0 runs all max_unrolls
        with torch.no_grad():
            out_mid = eng_fast(inp, use_cache=False, tau_halt=1e-9)
            out_deep = eng_fast(inp, use_cache=False, tau_halt=0.0)
        self.assertGreater(out_mid.unrolls_executed, 1)
        self.assertEqual(out_deep.unrolls_executed, 4)
        self.assertFalse(out_deep.halted_early)
        self.assertEqual(len(out_deep.kl_trace), 4)

        # 3. Truncated BPTT (k_trunc <= 3) validation & gradient flow
        with self.assertRaises(ValueError):
            MacroBlockRecurrentDepthEngine(syn, k_trunc=4)

        eng_train = MacroBlockRecurrentDepthEngine(syn, max_unrolls=4, k_trunc=2, lambda_v=0.3).train()
        out_tr = eng_train(inp, use_cache=False)
        self.assertEqual(out_tr.detached_unrolls, [1, 2])
        loss = out_tr.logits.pow(2).mean()
        loss.backward()
        self.assertIsNotNone(eng_train.lambda_v_logit.grad)
        self.assertTrue(torch.isfinite(eng_train.lambda_v_logit.grad).all())

        # 4. transformers#47467 guard: MUST reject gradient checkpointing on Qwen3_5MoeExperts
        hf_m = _make_mini_hf_qwen35_moe(8)
        assert_no_moe_expert_checkpointing(hf_m)
        hf_m.model.layers[0].mlp.experts.gradient_checkpointing = True
        with self.assertRaises(RuntimeError):
            assert_no_moe_expert_checkpointing(hf_m)
        # Safe helper explicitly clears experts checkpointing
        configure_safe_gradient_checkpointing(hf_m, enable=True)
        self.assertFalse(getattr(hf_m.model.layers[0].mlp.experts, "gradient_checkpointing", False))


class TestEphemeralTTTAndSymmetryConsensus(unittest.TestCase):
    def test_inplace_ttt_zero_degradation_and_unified_orthogonality(self) -> None:
        h_dim = 32
        gen = torch.Generator().manual_seed(77)
        h = torch.randn(2, 4, h_dim, generator=gen)
        target = h + torch.randn(2, 4, h_dim, generator=gen) * 0.5

        ttt = InPlaceTTTAdapter(hidden_size=h_dim, rank=8, alpha_init=0.0)
        # Zero-degradation warm-start: bitwise-identical output before adaptation!
        self.assertTrue(torch.equal(ttt(h), h))

        titans = TitansSurpriseMemory(hidden_size=h_dim, rank=8, surprise_threshold=0.5)
        coord = UnifiedFastWeightCoordinator(titans=titans, ttt=ttt)

        info = coord.adapt(h, target, surprise_score=1.5, ttt_steps=5, ttt_lr=0.4)
        self.assertTrue(info["titans_written"])

        titans_delta, orth_ttt_delta = coord.read_components(h)
        # Strict zero double-counting orthogonality: <titans_delta, orth_ttt_delta> == 0!
        dot_products = (titans_delta.float() * orth_ttt_delta.float()).sum(dim=-1).abs().max().item()
        self.assertLess(dot_products, 1e-4)

        # Reset restores exact zero-degradation warm-start on InPlaceTTTAdapter
        coord.reset_ephemeral()
        self.assertTrue(torch.equal(ttt(h), h))

    def test_ephemeral_task_lora_zero_residue_even_on_exception(self) -> None:
        model = _make_mini_synthetic_moe(4)
        # Snapshot every parameter bitwise before EphemeralTaskLoRA session
        before_weights = {name: p.detach().clone() for name, p in model.named_parameters()}
        before_rg = {name: bool(p.requires_grad) for name, p in model.named_parameters()}
        inp = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)

        lora = EphemeralTaskLoRA(model, rank=16, seed=99)
        with self.assertRaises(RuntimeError):
            with lora.session() as active:
                losses = active.adapt(
                    lambda: model(inp)["logits"].pow(2).mean(),
                    steps=3,
                    lr=1e-2,
                )
                self.assertEqual(len(losses), 3)
                raise RuntimeError("simulated mid-task crash")

        self.assertFalse(lora.is_attached)
        # Bitwise-identical substrate weights & zero lingering hooks!
        for name, p in model.named_parameters():
            self.assertTrue(torch.equal(p.detach(), before_weights[name]), msg=f"Weight mutated: {name}")
            self.assertEqual(bool(p.requires_grad), before_rg[name])
        for mod in model.modules():
            self.assertEqual(len(mod._forward_hooks), 0)

    def test_d8_group_color_bijection_loo_and_inverse_consensus(self) -> None:
        grid = [
            [0, 1, 2, 0, 3],
            [4, 0, 5, 6, 0],
            [0, 7, 0, 8, 9],
        ]
        # Exact D8 inverse identity for all 8 group elements on non-square grid
        self.assertEqual(len(D8_GROUP), 8)
        for op_name in D8_GROUP:
            rt = invert_d8(apply_d8(grid, op_name), op_name)
            self.assertEqual(rt, grid, msg=f"D8 inverse failed for {op_name}")

        # Color bijection preserves background 0 -> 0 and exact inverse
        cmap = {1: 9, 2: 8, 3: 7, 4: 6, 5: 5, 6: 4, 7: 3, 8: 2, 9: 1}
        mapped = apply_color_bijection(grid, cmap)
        self.assertEqual(mapped[0][0], 0)
        self.assertEqual(apply_color_bijection(mapped, invert_color_bijection(cmap)), grid)

        # Leave-one-out & inverse perspective consensus voting
        train = [
            ([[1, 0], [2, 3]], [[2, 1], [3, 0]]),
            ([[4, 5], [0, 6]], [[0, 4], [6, 5]]),
            ([[7, 8], [9, 0]], [[9, 7], [0, 8]]),
        ]
        tests = [[[1, 2], [3, 4]]]
        exact, acc = score_rule_leave_one_out(lambda g: apply_d8(g, "rot90"), train)
        self.assertEqual(exact, 3)
        self.assertAlmostEqual(acc, 1.0, places=6)

        cons = inverse_perspective_consensus_vote(
            train,
            tests,
            lambda tr, ts: ([apply_d8(t, "rot90") for t in ts], 1.0),
            use_d8=True,
            num_color_bijections=2,
        )
        self.assertEqual(cons.predictions[0], apply_d8(tests[0], "rot90"))
        self.assertGreater(cons.perspectives_used, 8)

    def test_code_ast_alpha_rename_and_commutative_symmetries(self) -> None:
        src = (
            "def compute(alpha, beta):\n"
            "    total = (alpha + beta) * (alpha ^ beta)\n"
            "    flag = (alpha == beta) or (total > 10)\n"
            "    return total if flag else total + 1\n"
        )
        renamed, rmap = ast_alpha_rename(src, seed=7)
        self.assertTrue(len(rmap) >= 3)
        commuted = permute_commutative_clauses(src, seed=11)

        ns_orig: Dict[str, Any] = {}
        ns_ren: Dict[str, Any] = {}
        ns_com: Dict[str, Any] = {}
        exec(compile(src, "<orig>", "exec"), ns_orig, ns_orig)
        exec(compile(renamed, "<ren>", "exec"), ns_ren, ns_ren)
        exec(compile(commuted, "<com>", "exec"), ns_com, ns_com)
        for a, b in ((2, 5), (7, 7), (0, 12), (9, 3)):
            self.assertEqual(ns_orig["compute"](a, b), ns_ren["compute"](a, b))
            self.assertEqual(ns_orig["compute"](a, b), ns_com["compute"](a, b))


class TestFrontierGraphMooreWorldModel(unittest.TestCase):
    def test_canonical_hash_unknown_blocking_and_latent_state_splitting(self) -> None:
        h1 = canonical_obs_hash({"room": "A", "step": 1, "steps_remaining": 10})
        h2 = canonical_obs_hash({"room": "A", "step": 99, "steps_remaining": 1})
        self.assertEqual(h1, h2)

        # Partially observable latent key puzzle triggers first_divergence latent split!
        env = _PartiallyObservableKeyEnv(step_budget=30)
        graph = FrontierGraph(num_actions=env.num_actions)
        obs0 = env.reset()
        k0 = graph.reset_episode(obs0)
        self.assertEqual(graph.nodes[k0].transitions[0], UNKNOWN)

        # 1. Try action 3 (noop) -> blocked as BLOCKED_NOOP
        o_noop = env.step(3)
        k_noop, kind_noop = graph.record_transition(k0, 3, o_noop)
        self.assertEqual(kind_noop, "noop")
        self.assertEqual(graph.nodes[k0].blocked_actions[3], BLOCKED_NOOP)

        # 2. Try action 1 at room A WITHOUT key -> goes to C
        o_c = env.step(1)
        k_c, _ = graph.record_transition(k_noop, 1, o_c)
        # Return to A
        o_a = env.step(0)
        k_a, _ = graph.record_transition(k_c, 0, o_a)
        # Flip hidden switch via action 2 -> SWITCH, then return to A via action 0
        o_sw = env.step(2)
        k_sw, _ = graph.record_transition(k_a, 2, o_sw)
        o_a2 = env.step(0)
        k_a2, _ = graph.record_transition(k_sw, 0, o_a2)
        # Now take action 1 from room A WITH hidden key -> diverges to GOAL!
        o_goal = env.step(1)
        k_goal, _ = graph.record_transition(k_a2, 1, o_goal)

        self.assertTrue(env.goal_reached)
        self.assertGreaterEqual(graph.latent_splits, 1)
        self.assertNotEqual(k_goal, k_c)

    def test_solve_interactive_env_hook_standalone_and_gauntlet_compatible(self) -> None:
        env = _PartiallyObservableKeyEnv(step_budget=30)
        res = solve_interactive_env(env)
        self.assertIsInstance(res.action_history, list)
        self.assertGreater(res.states_discovered, 1)


class TestPooledEvolutionarySynthesizerAndGauntletLift(unittest.TestCase):
    def test_preserved_information_gain_tree_verifier_and_clone_cache(self) -> None:
        # Verify clone_past_key_values & InformationGainTreeVerifier remain intact
        t = torch.tensor([[1.0, 2.0]])
        cloned = clone_past_key_values((t,))
        cloned[0].fill_(99.0)
        self.assertEqual(float(t[0, 0].item()), 1.0)
        self.assertTrue(hasattr(InformationGainTreeVerifier, "search"))

    def test_two_tier_lexicographic_fitness_and_rex_ast_recombination(self) -> None:
        # Anti-reward-hacking lexicographic fitness: exact_cases ALWAYS beats higher partial credit
        c_exact = EvolutionaryCandidate("a", "def solve(x): return x", 2, 4, 0.50, 20, (True, True, False, False))
        c_partial = EvolutionaryCandidate("b", "def solve(x): return x", 1, 4, 0.99, 5, (True, False, False, False))
        self.assertGreater(c_exact.fitness, c_partial.fitness)

        # Complementary union coverage (REX)
        self.assertAlmostEqual(
            rex_union_coverage((True, True, False, False), (False, False, True, True)),
            1.0,
            places=6,
        )

        # 1. Guard-branched REX AST recombination solves piecewise function!
        cases_pw = [(-4, 4), (-1, 1), (0, 0), (3, 6), (5, 10)]

        def _eval_pw(src: str) -> Tuple[int, Tuple[bool, ...], float]:
            ns: Dict[str, Any] = {}
            exec(compile(src, "<pw>", "exec"), ns, ns)
            fn = ns["solve"]
            passes = []
            scores = []
            for x, y in cases_pw:
                got = fn(x)
                ok = got == y
                passes.append(ok)
                scores.append(1.0 if ok else 1.0 / (1.0 + abs(got - y)))
            return sum(passes), tuple(passes), sum(scores) / len(scores)

        synth = PooledEvolutionarySynthesizer(max_ast_complexity=200)
        res_pw = synth.evolve(
            seed_sources=[
                "def solve(x):\n    return -x\n",
                "def solve(x):\n    return 2 * x\n",
            ],
            evaluator=_eval_pw,
            predicates=["x < 0"],
            allow_pipeline=False,
            allow_guard_branch=True,
        )
        self.assertEqual(res_pw.best.exact_cases_passed, len(cases_pw))
        self.assertEqual(res_pw.best.origin, "rex_guard_branch")
        self.assertIn("if x < 0:", res_pw.best.source)

        # 2. Pipeline composition REX AST recombination P_B(P_A(x))!
        cases_pipe = [(1, 4), (2, 6), (5, 12), (10, 22)]

        def _eval_pipe(src: str) -> Tuple[int, Tuple[bool, ...], float]:
            ns: Dict[str, Any] = {}
            exec(compile(src, "<pipe>", "exec"), ns, ns)
            fn = ns["solve"]
            passes = [fn(x) == y for x, y in cases_pipe]
            return sum(passes), tuple(passes), sum(passes) / len(passes)

        res_pipe = synth.evolve(
            seed_sources=[
                "def solve(x):\n    return x + 1\n",
                "def solve(x):\n    return x * 2\n",
            ],
            evaluator=_eval_pipe,
            allow_pipeline=True,
            allow_guard_branch=False,
        )
        self.assertEqual(res_pipe.best.exact_cases_passed, len(cases_pipe))
        self.assertEqual(res_pipe.best.origin, "rex_pipeline")

        # Verify AST complexity cap rejects oversized programs
        tight = PooledEvolutionarySynthesizer(max_ast_complexity=5)
        with self.assertRaises(ValueError):
            tight.evolve(["def solve(x):\n    return x + 1 + 2 + 3 + 4\n"], _eval_pipe)

    def test_track_b_hooks_lift_seed2027_gauntlet_and_pass_ring0_firewall(self) -> None:
        # 1. Zero Ring-0 AST firewall violations across entire src/armstrong tree
        fw = audit_ring1_tree(REPO_ROOT / "src" / "armstrong")
        self.assertTrue(fw.passed, msg=fw.summary())
        self.assertEqual(len(fw.violations), 0)

        # 2. Compare v0.4.5_control vs Track B solver hooks on open-dev seed=2027
        ctrl = ArmstrongGauntletSolver(mode="v0.4.5_control")
        rep_ctrl = evaluate_gauntlet(ctrl, seed=OPEN_DEV_SEED, per_track=8)

        synth = PooledEvolutionarySynthesizer()
        arc_sym = GridRuleSymmetrySolver(use_perspective_consensus=True)
        track_b = ArmstrongGauntletSolver(
            mode="v0.4.5_control",
            arc_solver=arc_sym.as_arc_solver(response_cls=SolverResponse),
            env_solver=FrontierGraph.as_env_solver(response_cls=SolverResponse),
            abductive_solver=synth.make_abductive_solver(response_cls=SolverResponse),
            repair_solver=synth.make_repair_solver(response_cls=SolverResponse),
        )
        rep_b = evaluate_gauntlet(track_b, seed=OPEN_DEV_SEED, per_track=8)

        # Massive lift on Track B's 4 target tracks + overall composite & ECE improvement
        self.assertGreater(rep_b.composite_score, rep_ctrl.composite_score + 0.30)
        self.assertLess(rep_b.ece, rep_ctrl.ece)
        self.assertGreaterEqual(rep_b.track_scores["arc_fluid_grid"], 0.875)
        self.assertGreaterEqual(rep_b.track_scores["interactive_frontier_env"], rep_ctrl.track_scores["interactive_frontier_env"])
        self.assertAlmostEqual(rep_b.track_scores["abductive_program_inversion"], 1.0, places=6)
        self.assertAlmostEqual(rep_b.track_scores["multi_func_code_repair"], 1.0, places=6)

        # Also verify direct (no response_cls) duck-typed hook compatibility on env_solver & arc_solver!
        direct_solver = ArmstrongGauntletSolver(
            mode="v0.4.5_control",
            arc_solver=arc_sym.as_arc_solver(),
            env_solver=FrontierGraph.as_env_solver(),
            abductive_solver=synth.make_abductive_solver(),
            repair_solver=synth.make_repair_solver(),
        )
        rep_direct = evaluate_gauntlet(direct_solver, seed=OPEN_DEV_SEED, per_track=2)
        self.assertGreaterEqual(rep_direct.composite_score, 0.75)


if __name__ == "__main__":
    unittest.main()
