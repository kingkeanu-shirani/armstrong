from __future__ import annotations

import copy
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

import torch
import torch.nn as nn
import torch.nn.functional as F

from armstrong.cerebellum.mcp_hot_registry import McpHotToolRegistry
from armstrong.cerebellum.skill_compiler import CerebellarSkillCompiler, VerifiedToolStep
from armstrong.config import SubstrateConfig
from armstrong.cortex.chap_surgery import BrodmannLaminarMask, LayerMaskSpec
from armstrong.cortex.substrate import SyntheticQwen36MoE
from armstrong.memory.hipporag_graph import HippoRagMemory, KnowledgeTriple
from armstrong.rsi import audit_ring1_tree
from armstrong.sleep.consolidation_loop import EpisodeRecord, SleepConsolidationDaemon
from armstrong.sleep.cortical_plasticity import (
    HebbianRouterEligibility,
    HomeostaticSvdMitosis,
    MemoryRoutingController,
    MemoryTimescale,
    NascentStemCellLoRAPool,
    NullSpaceSleepConsolidator,
    SleepReplayTrace,
)
from armstrong.subcortical.acc_ghost_monitor import AccGhostMonitor, AlarmKind, NociceptiveAlarm
from armstrong.training.azr_self_play import (
    AbsoluteZeroSelfPlayEngine,
    AzrRole,
    AzrRollout,
    AzrTaskType,
    audit_azr_program_ast,
    encode_brain_v1_with_obs_mask,
    format_brain_v1_episode,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_mini_moe_and_mask() -> tuple[SyntheticQwen36MoE, BrodmannLaminarMask]:
    cfg = SubstrateConfig(
        num_hidden_layers=2,
        hidden_size=16,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=12,
        shared_expert_intermediate_size=12,
        full_attention_interval=2,
        vocab_size=128,
    )
    model = SyntheticQwen36MoE(cfg)
    mask = BrodmannLaminarMask(
        model_id="synthetic-track-c",
        num_layers=2,
        num_experts_per_layer=8,
        layers={
            0: LayerMaskSpec(
                layer_idx=0,
                active_experts=[0, 1, 2, 3],
                super_experts=[0],
                outlier_experts=[1],
                ghost_fact_experts=[4],
                ghost_calc_experts=[5],
                ghost_dormant_experts=[6, 7],
                chap_scores=[10.0, 9.5, 0.25, 3.0, -2.0, -1.5, -0.5, -0.8],
            ),
            1: LayerMaskSpec(
                layer_idx=1,
                active_experts=[0, 1, 2, 3],
                super_experts=[0],
                outlier_experts=[2],
                ghost_fact_experts=[4],
                ghost_calc_experts=[5],
                ghost_dormant_experts=[6, 7],
                chap_scores=[8.0, 0.4, 7.5, 2.0, -1.0, -2.0, -0.3, -0.6],
            ),
        },
    )
    return model, mask


class TestFormalSpecVerifyOrgan(unittest.TestCase):
    def setUp(self) -> None:
        self.reg = McpHotToolRegistry(sandbox_timeout_sec=3.0)

    def test_five_builtin_tools_registered_and_existing_four_preserved(self) -> None:
        tools = set(self.reg.list_tools())
        self.assertEqual(
            tools,
            {"sympy_calc", "python_sandbox", "z3_solve", "hipporag_query", "formal_spec_verify"},
        )
        # Verify existing organs still work identically
        self.assertEqual(self.reg.call("sympy_calc", expression="7 * 6"), "42")
        self.assertEqual(self.reg.call("python_sandbox", code="print(2 + 3)"), "5")
        self.assertEqual(
            self.reg.call("z3_solve", smt2_or_equations="x + y == 10; x - y == 2", variables=["x", "y"]),
            "SAT: x=6, y=4",
        )

    def test_z3_universal_equivalence_across_int_real_bool_bv32_bv64(self) -> None:
        # 1. Integer algebraic equivalence
        res_int = self.reg.call(
            "formal_spec_verify",
            spec_expr="(x + 1) * (x - 1)",
            candidate_expr="x * x - 1",
            variables={"x": "int"},
            domain="int",
        )
        self.assertIn("FORMAL_PASS (UNSAT_EQUIVALENT)", res_int)

        # 2. Integer counterexample with minimal witness
        res_int_fail = self.reg.call(
            "formal_spec_verify",
            spec_expr="x * x",
            candidate_expr="2 * x",
            variables={"x": "int"},
            precondition="x >= 0",
            domain="int",
        )
        self.assertIn("FORMAL_FAIL (COUNTEREXAMPLE:", res_int_fail)
        self.assertIn("x=1", res_int_fail)
        self.assertIn("spec=1", res_int_fail)
        self.assertIn("candidate=2", res_int_fail)

        # 3. Real domain equivalence
        res_real = self.reg.call(
            "formal_spec_verify",
            spec_expr="(a + b) * (a + b)",
            candidate_expr="a * a + 2 * a * b + b * b",
            variables={"a": "real", "b": "real"},
            domain="real",
        )
        self.assertIn("FORMAL_PASS (UNSAT_EQUIVALENT)", res_real)

        # 4. Bool domain De Morgan equivalence
        res_bool = self.reg.call(
            "formal_spec_verify",
            spec_expr="Not(And(p, q))",
            candidate_expr="Or(Not(p), Not(q))",
            variables={"p": "bool", "q": "bool"},
            domain="bool",
        )
        self.assertIn("FORMAL_PASS (UNSAT_EQUIVALENT)", res_bool)

        # 5. bv32 BitVec equivalence: (x ^ y) ^ y == x
        res_bv32 = self.reg.call(
            "formal_spec_verify",
            spec_expr="(x ^ y) ^ y",
            candidate_expr="x",
            variables={"x": "bv32", "y": "bv32"},
            domain="bv32",
        )
        self.assertIn("FORMAL_PASS (UNSAT_EQUIVALENT)", res_bv32)

        # 6. bv32 BitVec counterexample (overflow / shift mismatch)
        res_bv32_fail = self.reg.call(
            "formal_spec_verify",
            spec_expr="x + x",
            candidate_expr="x << 2",
            variables={"x": "bv32"},
            domain="bv32",
        )
        self.assertIn("FORMAL_FAIL (COUNTEREXAMPLE:", res_bv32_fail)

        # 7. bv64 BitVec identity: ((x & y) + (x | y)) == (x + y)
        res_bv64 = self.reg.call(
            "formal_spec_verify",
            spec_expr="(x & y) + (x | y)",
            candidate_expr="x + y",
            variables={"x": "bv64", "y": "bv64"},
            domain="bv64",
        )
        self.assertIn("FORMAL_PASS (UNSAT_EQUIVALENT)", res_bv64)

    def test_vacuous_precondition_and_anti_constant_stub_gates(self) -> None:
        # Gate 1: Vacuous precondition must FAIL even with tautological spec == candidate!
        res_vac = self.reg.call(
            "formal_spec_verify",
            spec_expr="x + 1",
            candidate_expr="x + 1",
            variables={"x": "int"},
            precondition="x > 10; x < 5",
            domain="int",
        )
        self.assertIn("FORMAL_FAIL (VACUOUS_PRECONDITION)", res_vac)

        # Gate 2: Constant stub candidate when Spec varies over Precondition
        res_stub = self.reg.call(
            "formal_spec_verify",
            spec_expr="x + 1",
            candidate_expr="5",
            variables={"x": "int"},
            precondition="x >= 0",
            domain="int",
        )
        self.assertIn("FORMAL_FAIL", res_stub)
        self.assertIn("CONSTANT_STUB", res_stub)
        self.assertIn("COUNTEREXAMPLE:", res_stub)

    def test_ast_hardening_blocks_eval_dunder_escapes(self) -> None:
        payloads = [
            "__import__('os').system('echo pwn')",
            "(1).__class__.__bases__[0].__subclasses__()",
            "eval('x + 1')",
            "[x for x in range(10)]",
            "x ** 9999",
        ]
        for payload in payloads:
            res = self.reg.call(
                "formal_spec_verify",
                spec_expr="x + 1",
                candidate_expr=payload,
                variables={"x": "int"},
            )
            self.assertIn("FORMAL_FAIL", res, msg=f"Payload was not rejected: {payload}")

    def test_lean4_safeverify_static_rejections_fallback_and_mocked_compiler(self) -> None:
        # Static rejections must fire for all 7 forbidden constructs regardless of lean availability
        bad_snippets = [
            ("sorry", "theorem t : 1 = 1 := by sorry"),
            ("admit", "theorem t : 1 = 1 := by admit"),
            ("unsafeCast", "def f (x : Nat) : Nat := unsafeCast x"),
            ("implemented_by", "@[implemented_by foo] def bar : Nat := 1"),
            ("extern", "@[extern \"c_fn\"] def bar : Nat := 1"),
            ("partial def", "partial def loop (n : Nat) : Nat := loop (n + 1)"),
            ("custom axiom", "axiom cheat : False\ntheorem t : False := cheat"),
        ]
        for label, code in bad_snippets:
            res = self.reg.call("formal_spec_verify", lean4_code=code)
            self.assertIn("FORMAL_FAIL (LEAN4_SAFEVERIFY_REJECTED:", res, msg=f"Failed to reject {label}")

        clean_lean = "-- comment mentioning sorry safely ignored\ntheorem add_zero_id (n : Nat) : n + 0 = n := rfl"

        # When lean binary is absent -> explicit fallback notice or clean Z3 fallback
        with patch("armstrong.cerebellum.mcp_hot_registry.shutil.which", return_value=None):
            res_no_z3 = self.reg.call("formal_spec_verify", lean4_code=clean_lean)
            self.assertIn("LEAN4_UNAVAILABLE_FALLBACK_Z3", res_no_z3)

            res_with_z3 = self.reg.call(
                "formal_spec_verify",
                spec_expr="n + 0",
                candidate_expr="n",
                variables={"n": "int"},
                lean4_code=clean_lean,
            )
            self.assertIn("FORMAL_PASS (UNSAT_EQUIVALENT)", res_with_z3)
            self.assertIn("LEAN4_UNAVAILABLE_FALLBACK_Z3", res_with_z3)

        # When lean binary IS present -> verifies #print axioms subset of {propext, Quot.sound, Classical.choice}
        with patch("armstrong.cerebellum.mcp_hot_registry.shutil.which", return_value="/usr/bin/lean"):
            ok_proc = subprocess.CompletedProcess(
                args=["/usr/bin/lean"],
                returncode=0,
                stdout="'add_zero_id' depends on axioms: [propext, Quot.sound]\n",
                stderr="",
            )
            with patch("armstrong.cerebellum.mcp_hot_registry.subprocess.run", return_value=ok_proc):
                res_ok = self.reg.call("formal_spec_verify", lean4_code=clean_lean)
                self.assertEqual(res_ok, "FORMAL_PASS (LEAN4_SAFEVERIFY_VERIFIED)")

            bad_ax_proc = subprocess.CompletedProcess(
                args=["/usr/bin/lean"],
                returncode=0,
                stdout="'add_zero_id' depends on axioms: [propext, sorryAx, EvilAxiom]\n",
                stderr="",
            )
            with patch("armstrong.cerebellum.mcp_hot_registry.subprocess.run", return_value=bad_ax_proc):
                res_bad_ax = self.reg.call("formal_spec_verify", lean4_code=clean_lean)
                self.assertIn("FORMAL_FAIL (LEAN4_FORBIDDEN_AXIOMS:", res_bad_ax)
                self.assertIn("sorryAx", res_bad_ax)


class TestAbsoluteZeroSelfPlayEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = AbsoluteZeroSelfPlayEngine(seed=1969, beta_inv=1.0, beta_nov=0.25)

    def test_sandbox_hardening_closes_all_three_azr_gaps(self) -> None:
        # Gap 3: import-only blocklist bypassed by dunder/attribute/builtin RCE
        malicious_programs = [
            "import os\ndef f(x):\n    return os.system('id')\n",
            "def f(x):\n    return eval('x + 1')\n",
            "def f(x):\n    return exec('x = 1')\n",
            "def f(x):\n    return ().__class__.__bases__[0].__subclasses__()\n",
            "def f(x):\n    return open('/etc/passwd').read()\n",
            "def f(x):\n    return getattr(x, '__class__')\n",
            "def f(x):\n    return 2 ** 100000\n",
        ]
        for prog in malicious_programs:
            ok, reason, _ = audit_azr_program_ast(prog)
            self.assertFalse(ok, msg=f"Malicious AZR program slipped past AST allowlist: {prog}")
            task, status = self.engine.propose_and_validate_task(AzrTaskType.DEDUCTION, prog)
            self.assertIsNone(task)
            self.assertIn("INVALID_AST", status)

    def test_proposer_learnability_reward_peaks_at_half(self) -> None:
        r_00 = self.engine.compute_proposer_reward(0.0, invalid=False, ast_novelty=0.0)
        r_25 = self.engine.compute_proposer_reward(0.25, invalid=False, ast_novelty=0.0)
        r_50 = self.engine.compute_proposer_reward(0.50, invalid=False, ast_novelty=0.0)
        r_75 = self.engine.compute_proposer_reward(0.75, invalid=False, ast_novelty=0.0)
        r_100 = self.engine.compute_proposer_reward(1.0, invalid=False, ast_novelty=0.0)
        r_inv = self.engine.compute_proposer_reward(0.50, invalid=True, ast_novelty=1.0)

        self.assertAlmostEqual(r_00, 0.0, places=6)
        self.assertAlmostEqual(r_25, 0.75, places=6)
        self.assertAlmostEqual(r_50, 1.0, places=6)
        self.assertAlmostEqual(r_75, 0.75, places=6)
        self.assertAlmostEqual(r_100, 0.0, places=6)
        self.assertAlmostEqual(r_inv, -1.0, places=6)
        self.assertGreater(r_50, r_25)
        self.assertGreater(r_50, r_75)

        # Novelty bonus increases proposer reward for structurally new programs
        nov_same = self.engine.compute_ast_novelty("def f(x):\n    return x\n", self.engine.B_ded)
        nov_new = self.engine.compute_ast_novelty(
            "def g(x):\n    if x > 0:\n        return x * x + 3\n    return -x\n",
            self.engine.B_ded,
        )
        self.assertAlmostEqual(nov_same, 0.0, places=6)
        self.assertGreater(nov_new, 0.3)

    def test_trr_plus_per_task_role_whitening_before_concat(self) -> None:
        # Deliberately give Deduction:Solver huge reward scale [10, 20] and Abduction:Proposer small scale [0.1, 0.3]
        rollouts = [
            AzrRollout("r1", "t1", AzrTaskType.DEDUCTION, AzrRole.SOLVER, 10.0, "<answer>1</answer>", True),
            AzrRollout("r2", "t2", AzrTaskType.DEDUCTION, AzrRole.SOLVER, 20.0, "<answer>2</answer>", True),
            AzrRollout("r3", "t3", AzrTaskType.ABDUCTION, AzrRole.PROPOSER, 0.1, "<answer>3</answer>", True),
            AzrRollout("r4", "t4", AzrTaskType.ABDUCTION, AzrRole.PROPOSER, 0.3, "<answer>4</answer>", True),
            AzrRollout("r5", "t5", AzrTaskType.INDUCTION, AzrRole.SOLVER, 0.0, "<answer>5</answer>", False),
            AzrRollout("r6", "t6", AzrTaskType.INDUCTION, AzrRole.SOLVER, 1.0, "<answer>6</answer>", True),
        ]
        trr = self.engine.compute_trr_plus_advantages(rollouts, eps=1e-6)
        # Every 2-element (task_type, role) sub-batch must independently normalize to approx [-1, +1]
        self.assertAlmostEqual(trr.advantages[0], -1.0, places=4)
        self.assertAlmostEqual(trr.advantages[1], 1.0, places=4)
        self.assertAlmostEqual(trr.advantages[2], -1.0, places=4)
        self.assertAlmostEqual(trr.advantages[3], 1.0, places=4)
        self.assertAlmostEqual(trr.advantages[4], -1.0, places=4)
        self.assertAlmostEqual(trr.advantages[5], 1.0, places=4)

    def test_end_to_end_co_evolution_and_47467_safe_pytorch_step_with_obs_mask(self) -> None:
        proposals = [
            (AzrTaskType.DEDUCTION, "def f(x):\n    return x * x + 2\n", (4,)),
            (AzrTaskType.ABDUCTION, "def f(x):\n    return 3 * x + 1\n", (5,)),
            (AzrTaskType.INDUCTION, "def f(x):\n    return 2 * x + 1\n", None),
        ]

        def _solver_fn(task, attempt_idx: int):
            if task.task_type == AzrTaskType.DEDUCTION:
                return task.expected_output if attempt_idx % 2 == 0 else -999
            if task.task_type == AzrTaskType.ABDUCTION:
                return task.inputs[0] if attempt_idx % 2 == 0 else -999
            return task.program_source if attempt_idx % 2 == 0 else "def f(x):\n    return 0\n"

        rollouts, prop_rewards = self.engine.build_self_play_rollouts(
            proposals, _solver_fn, solves_per_task=4
        )
        # All 3 buffers grew from 1 -> 2
        self.assertEqual(len(self.engine.B_ded), 2)
        self.assertEqual(len(self.engine.B_abd), 2)
        self.assertEqual(len(self.engine.B_ind), 2)
        # Since solver passed 2/4 = 0.5 on each task, proposer learnability peaked!
        for r_val in prop_rewards.values():
            self.assertGreaterEqual(r_val, 1.0)

        # Verify exact 0.0 loss & gradient on <obs>...</obs> tokens
        sample_text = format_brain_v1_episode(
            thought="check",
            tool_name="python_sandbox",
            action_payload="f(4)",
            observation="18",
            verified=True,
            verify_detail="ok",
            answer="18",
        )
        ids, omask, spans = encode_brain_v1_with_obs_mask(sample_text, vocab_size=128)
        self.assertEqual(len(spans), 1)
        s0, e0 = spans[0]
        self.assertTrue(all(m == 0 for m in omask[s0:e0]))
        self.assertTrue(any(m == 1 for m in omask[:s0]))
        self.assertTrue(any(m == 1 for m in omask[e0:]))

        # Verify TreeGrpoLoss produces EXACT 0.0 gradient on <obs> logits even with NaN/inf!
        logits = torch.randn((1, len(ids), 128), requires_grad=True)
        obs_t = torch.tensor([omask], dtype=torch.long)
        targets_t = torch.tensor([ids], dtype=torch.long)
        zeros_2d = torch.zeros((1, len(ids)))
        adv_2d = torch.ones((1, len(ids)))
        loss_obs, _ = self.engine.loss_fn.compute_from_logits(
            logits=logits,
            target_ids=targets_t,
            old_log_probs=zeros_2d,
            ref_log_probs=zeros_2d,
            advantages=adv_2d,
            obs_token_mask=obs_t,
        )
        loss_obs.backward()
        assert logits.grad is not None
        self.assertEqual(float(logits.grad[0, s0:e0].abs().max().item()), 0.0)
        self.assertGreater(float(logits.grad[0, :s0].abs().max().item()), 0.0)

        # Real PyTorch gradient step on SyntheticQwen36MoE enforcing #47467!
        model, _ = _make_mini_moe_and_mask()
        before_params = [p.detach().clone() for p in model.parameters()]
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
        report = self.engine.train_step(
            model=model,
            optimizer=optimizer,
            rollouts=rollouts,
            max_seq_len=384,
            proposer_rewards=prop_rewards,
        )
        self.assertTrue(report.params_updated)
        self.assertGreater(report.obs_tokens_masked, 0)
        self.assertGreater(report.grad_norm, 0.0)
        # Verify #47467 invariant: NO MoE expert module has gradient_checkpointing=True
        for name, mod in model.named_modules():
            if "experts" in name or "mlp" in name:
                self.assertFalse(getattr(mod, "gradient_checkpointing", False))
        self.assertGreater(len(report.checkpoint_audit["wrapped_mixers"]), 0)
        # Confirm weights actually moved
        max_diff = max(
            float((p.detach() - b).abs().max().item()) for p, b in zip(model.parameters(), before_params)
        )
        self.assertGreater(max_diff, 0.0)


class TestCorticalPlasticityAndSleepConsolidation(unittest.TestCase):
    def test_hipporag_contradiction_pruning_and_two_hop_ppr_shortcuts(self) -> None:
        mem = HippoRagMemory(top_k=8)
        # Contradicting functional facts: older/lower-surprise CEO should be pruned
        mem.ingest_triple(KnowledgeTriple("AcmeCorp", "ceo_of", "Alice Old", surprise=0.8))
        mem.ingest_triple(KnowledgeTriple("AcmeCorp", "ceo_of", "Bob New", surprise=1.9))
        # 2-hop chain: Armstrong -> uses -> Qwen3.6 -> features -> Gated DeltaNet
        mem.ingest_triple(KnowledgeTriple("Armstrong", "uses", "Qwen3.6", surprise=1.5))
        mem.ingest_triple(KnowledgeTriple("Qwen3.6", "features", "Gated DeltaNet", surprise=1.5))

        rep = mem.consolidate_and_prune_contradictions(
            verified_queries=["Armstrong Qwen3.6 Gated DeltaNet"],
            min_ppr_co_score=0.05,
        )
        self.assertEqual(rep.contradictions_pruned, 1)
        self.assertEqual(rep.pruned_triples[0].obj, "Alice Old")
        # Only Bob New remains for (AcmeCorp, ceo_of)
        remaining_ceos = [t.obj for t in mem.triples if t.subject == "AcmeCorp" and t.relation == "ceo_of"]
        self.assertEqual(remaining_ceos, ["Bob New"])
        # 2-hop shortcut edge armstrong -> gated deltanet created
        self.assertGreaterEqual(rep.shortcuts_added, 1)
        self.assertTrue(mem.graph.has_edge("armstrong", "gated deltanet"))

    def test_four_timescale_memory_routing_and_strict_acc_suppression(self) -> None:
        model, mask = _make_mini_moe_and_mask()
        hippo = HippoRagMemory()
        reg = McpHotToolRegistry(hipporag=hippo)
        compiler = CerebellarSkillCompiler(reg, fuzz_trials=12)
        acc = AccGhostMonitor(mask)
        hebbian = HebbianRouterEligibility(num_layers=2, num_experts=8, gamma=0.9, bias_scale=0.3, delta_max=0.25)
        pool = NascentStemCellLoRAPool(in_features=16, out_features=16, pool_size=3, rank=8, surprise_threshold=0.75)
        router = MemoryRoutingController(
            hipporag=hippo,
            hebbian=hebbian,
            stem_cell_pool=pool,
            skill_compiler=compiler,
            acc_monitor=acc,
        )

        gen = torch.Generator().manual_seed(77)
        x = torch.randn((4, 16), generator=gen)
        y = torch.randn((4, 16), generator=gen)

        # 1. Declarative Fact (GHOST_FACT) -> strictly HippoRAG, ZERO cortical FFN updates!
        fact_alarm = NociceptiveAlarm(AlarmKind.RETRIEVE_FACT, 0.55, 0.02, [0], 0.55)
        dec_fact = router.route_episode(
            surprise=2.5,
            acc_alarm=fact_alarm,
            is_declarative_fact=True,
            verified_triples=[KnowledgeTriple("Mercury", "has_value", "80")],
            novel_x=x,
            novel_target_delta=y,
        )
        self.assertEqual(dec_fact.primary_timescale, MemoryTimescale.HIPPORAG_DECLARATIVE)
        self.assertFalse(dec_fact.cortical_ffn_updated)
        self.assertEqual(dec_fact.triples_ingested, 1)
        self.assertIsNotNone(dec_fact.stem_cell_result)
        self.assertFalse(dec_fact.stem_cell_result.woke)

        # 2. Strict ACC suppression for RETRIEVE_FACT, EXECUTE_CALC, and DUAL_GROUNDING
        for kind in (AlarmKind.RETRIEVE_FACT, AlarmKind.EXECUTE_CALC, AlarmKind.DUAL_GROUNDING):
            alarm = NociceptiveAlarm(kind, 0.4, 0.4, [0], 0.4)
            res = pool.wake_and_adapt(x, y, surprise=3.0, acc_alarm=alarm)
            self.assertFalse(res.woke, msg=f"Stem cell woke despite ACC alarm {kind}!")
            self.assertTrue(res.suppressed_by_acc)
        self.assertEqual(pool.wake_events, 0)

        # 3. Within-session Hebbian eligibility trace stays strictly bounded in [-delta_max, +delta_max]
        probs = F.softmax(torch.tensor([[5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]), dim=-1)
        for _ in range(30):
            bias = hebbian.update(0, probs, verified=True)
            self.assertLessEqual(float(bias.max().item()), 0.25 + 1e-6)
            self.assertGreaterEqual(float(bias.min().item()), -0.25 - 1e-6)
        self.assertGreater(float(hebbian.get_logit_bias(0)[0].item()), 0.0)

        # 4. High-surprise novel reasoning with AlarmKind.NONE -> wakes rank-8 stem cell!
        dec_novel = router.route_episode(
            surprise=1.8,
            acc_alarm=NociceptiveAlarm(AlarmKind.NONE, 0.01, 0.01, [], 0.01),
            router_layer_idx=0,
            novel_x=x,
            novel_target_delta=y,
            domain_tag="novel_graph_reasoning",
        )
        self.assertEqual(dec_novel.primary_timescale, MemoryTimescale.STEM_CELL_LORA)
        self.assertTrue(dec_novel.cortical_ffn_updated)
        self.assertEqual(pool.wake_events, 1)

        # 5. Verified 4+ step workflow -> routed to CerebellarSkillCompiler!
        steps = [
            VerifiedToolStep("sympy_calc", {"expression": "2 * 3 + 1"}, "7"),
            VerifiedToolStep("sympy_calc", {"expression": "2 * 4 + 1"}, "9"),
            VerifiedToolStep("sympy_calc", {"expression": "2 * 5 + 1"}, "11"),
            VerifiedToolStep("sympy_calc", {"expression": "2 * 6 + 1"}, "13"),
        ]
        dec_wf = router.route_episode(
            verified=True,
            verified_workflow_steps=steps,
            workflow_skill_name="linear_twice_plus_one",
            workflow_python_source="def linear_twice_plus_one(x):\n    return 2 * x + 1\n",
            workflow_golden_io=[({"x": 3}, 7), ({"x": 4}, 9), ({"x": 5}, 11), ({"x": 6}, 13)],
        )
        self.assertEqual(dec_wf.primary_timescale, MemoryTimescale.CEREBELLAR_SKILL)
        self.assertIsNotNone(dec_wf.skill_receipt)
        self.assertTrue(dec_wf.skill_receipt.accepted)
        self.assertIn("linear_twice_plus_one", reg.list_tools())

    def test_dualgpm_null_space_sleep_ltp_near_zero_forgetting_vs_naive_sgd(self) -> None:
        gen = torch.Generator().manual_seed(1234)
        d_in, d_out = 16, 12

        # D_reason lies in an 8-dim subspace of R^16
        reason_basis = torch.linalg.qr(torch.randn((d_in, 8), generator=gen))[0]  # [16, 8]
        x_reason = torch.randn((32, 8), generator=gen) @ reason_basis.T  # [32, 16]

        # New task inputs contain both overlapping and orthogonal components
        x_new = torch.randn((24, d_in), generator=gen)
        y_new = torch.randn((24, d_out), generator=gen)

        w_null = nn.Linear(d_in, d_out, bias=False)
        with torch.no_grad():
            w_null.weight.copy_(torch.randn((d_out, d_in), generator=gen) * 0.2)
        w_naive = copy.deepcopy(w_null)

        logits_reason_before = w_null(x_reason).detach().clone()

        consolidator = NullSpaceSleepConsolidator(energy_threshold=0.999)
        u_l = consolidator.fit_calibration_subspace("layer_0.down", x_reason, energy_threshold=0.999)
        self.assertEqual(u_l.shape, (d_in, 8))

        traces = [
            # Verified PASS trace -> replayed
            SleepReplayTrace(
                layer_key="layer_0.down",
                inputs=x_new,
                targets=y_new,
                verify_status="PASS",
                brain_v1_text='<thought>ok</thought><verify status="PASS">verified</verify>',
            ),
            # Unverified FAIL trace -> MUST BE REJECTED!
            SleepReplayTrace(
                layer_key="layer_0.down",
                inputs=x_new * 10.0,
                targets=-y_new * 10.0,
                verify_status="FAIL",
                brain_v1_text='<thought>bad</thought><verify status="FAIL">mismatch</verify>',
            ),
            # Status PASS but brain_v1_text carries FAIL -> MUST BE REJECTED!
            SleepReplayTrace(
                layer_key="layer_0.down",
                inputs=x_new,
                targets=-y_new,
                verify_status="PASS",
                brain_v1_text='<thought>sneaky</thought><verify status="FAIL">nope</verify>',
            ),
        ]

        rep_null = consolidator.consolidate_sleep_traces(
            {"layer_0.down": w_null},
            traces,
            lr=0.25,
            steps_per_trace=3,
            use_null_space_projection=True,
        )
        rep_naive = consolidator.consolidate_sleep_traces(
            {"layer_0.down": w_naive},
            traces,
            lr=0.25,
            steps_per_trace=3,
            use_null_space_projection=False,
        )

        self.assertEqual(rep_null.traces_replayed, 1)
        self.assertEqual(rep_null.traces_rejected_unverified, 2)
        self.assertLess(rep_null.max_orthogonality_residual, 1e-5)
        self.assertGreater(rep_null.delta_norms["layer_0.down"], 1e-3)

        # Forgetting KL on D_reason: DualGPM null-space LTP is ~0, naive continual SGD degrades!
        kl_null = consolidator.compute_forgetting_kl(logits_reason_before, w_null(x_reason))
        kl_naive = consolidator.compute_forgetting_kl(logits_reason_before, w_naive(x_reason))
        self.assertLess(kl_null, 1e-6)
        self.assertGreater(kl_naive, 1e-2)
        self.assertGreater(kl_naive, kl_null * 1000.0)

    def test_homeostatic_svd_mitosis_and_full_sleep_daemon_integration(self) -> None:
        model, mask = _make_mini_moe_and_mask()
        hippo = HippoRagMemory()
        reg = McpHotToolRegistry(hipporag=hippo)
        acc = AccGhostMonitor(mask)
        hebbian = HebbianRouterEligibility(num_layers=2, num_experts=8)
        pool = NascentStemCellLoRAPool(
            in_features=16,
            out_features=16,
            pool_size=2,
            rank=8,
            surprise_threshold=0.7,
            saturation_norm_threshold=0.05,
            min_usage_for_promotion=2,
        )
        router = MemoryRoutingController(hippo, hebbian, pool, acc_monitor=acc)
        consolidator = NullSpaceSleepConsolidator(energy_threshold=0.99)
        mitosis = HomeostaticSvdMitosis()

        daemon = SleepConsolidationDaemon(
            acc,
            hippo,
            reg,
            memory_router=router,
            null_space_consolidator=consolidator,
            svd_mitosis=mitosis,
        )

        # Saturate stem-cell slot 0 targeting layer 0
        gen = torch.Generator().manual_seed(42)
        x_novel = torch.randn((8, 16), generator=gen)
        y_novel = torch.randn((8, 16), generator=gen) * 2.0
        for _ in range(3):
            res = pool.wake_and_adapt(
                x_novel, y_novel, surprise=1.9, target_layer=0, domain_tag="algebra_sym", lr=0.1, steps=5
            )
            self.assertTrue(res.woke)
        self.assertIn(0, pool.get_saturated_slots())

        # Record pre-sleep state
        active_before = list(mask.layers[0].active_experts)
        super_before = set(mask.layers[0].super_experts)
        outlier_before = set(mask.layers[0].outlier_experts)
        hebbian.update(0, F.softmax(torch.ones((1, 8)), dim=-1), verified=True)
        trace_before_sleep = hebbian.traces[0].clone()

        # Fit calibration subspace and prepare Sleep traces + episodes with contradiction
        x_cal = torch.randn((12, 16), generator=gen)
        consolidator.fit_calibration_subspace("layer0_mixer", x_cal, max_rank=6)
        hippo.ingest_triple(KnowledgeTriple("OrbitalCore", "current_status", "standby", surprise=0.9))

        episodes = [
            EpisodeRecord(
                prompt="Updated status",
                surprise=2.1,
                ghost_alarm_fired=False,
                triggered_layers=[],
                ungrounded_error_detected=True,
                false_alarm_tool_call=False,
                verified_triples=[
                    KnowledgeTriple("OrbitalCore", "current_status", "active", surprise=2.1),
                    KnowledgeTriple("OrbitalCore", "routes_to", "DeltaNet", surprise=1.6),
                    KnowledgeTriple("DeltaNet", "accelerates", "LongContext", surprise=1.6),
                ],
            )
        ]
        sleep_traces = [
            SleepReplayTrace(
                layer_key="layer0_mixer",
                inputs=x_novel,
                targets=y_novel,
                verify_status="PASS",
                brain_v1_text='<verify status="PASS">ok</verify>',
            )
        ]

        plasticity_rep = daemon.run_plasticity_sleep_cycle(
            episodes,
            verified_queries=["OrbitalCore DeltaNet LongContext"],
            replay_traces=sleep_traces,
            target_modules={"layer0_mixer": model.layers[0]["mixer_proj"]},
            moe_blocks_by_layer={0: model.layers[0]["mlp"]},
        )

        # Verify all 5 Sleep stages fired cleanly
        self.assertEqual(plasticity_rep.base_report.thresholds_tightened, 1)
        self.assertEqual(plasticity_rep.base_report.contradictions_pruned, 1)
        self.assertGreaterEqual(plasticity_rep.base_report.shortcuts_added, 1)
        self.assertTrue(plasticity_rep.hebbian_decayed)
        self.assertLess(float(hebbian.traces[0].norm().item()), float(trace_before_sleep.norm().item()))
        self.assertEqual(plasticity_rep.base_report.ltp_traces_replayed, 1)
        self.assertEqual(plasticity_rep.base_report.mitosis_promotions, 1)

        # Verify Homeostatic SVD Neurogenesis invariants:
        # 1. Active routed expert count is STRICTLY CONSTANT (zero VRAM growth)
        self.assertEqual(len(mask.layers[0].active_experts), len(active_before))
        # 2. SUPER (0) and outlier (1) experts NEVER evicted; lowest-saliency non-protected (2, score=0.25) WAS evicted!
        self.assertTrue(super_before.issubset(mask.layers[0].active_experts))
        self.assertTrue(outlier_before.issubset(mask.layers[0].active_experts))
        m_rep = plasticity_rep.mitosis_reports[0]
        self.assertTrue(m_rep.promoted)
        self.assertEqual(m_rep.evicted_expert_id, 2)
        self.assertEqual(m_rep.born_expert_id, 6)
        self.assertIn(6, mask.layers[0].active_experts)
        self.assertIn(2, mask.layers[0].ghost_dormant_experts)
        # 3. Stem-cell slot reset after promotion
        self.assertFalse(pool.slots[0].active)


class TestRing0ComplianceAudit(unittest.TestCase):
    def test_ring1_ast_firewall_zero_violations_on_track_c_src(self) -> None:
        report = audit_ring1_tree(REPO_ROOT / "src" / "armstrong")
        self.assertTrue(report.passed, msg=report.summary())
        self.assertEqual(len(report.violations), 0)


if __name__ == "__main__":
    unittest.main()
