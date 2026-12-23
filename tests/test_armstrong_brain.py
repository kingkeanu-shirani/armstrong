from __future__ import annotations

from pathlib import Path
import unittest
import torch

from armstrong.config import ArmstrongConfig, SubstrateConfig
from armstrong.cortex.cale_mask_runtime import CaleMoEMaskRuntime
from armstrong.cortex.chap_surgery import ChapSaliencyProfiler
from armstrong.cortex.packer import CheckpointSurgicalPacker
from armstrong.cortex.substrate import CorticalSubstrate, SyntheticQwen36MoE
from armstrong.memory.hipporag_graph import HippoRagMemory, KnowledgeTriple
from armstrong.memory.titans_adapter import TitansSurpriseMemory
from armstrong.probes import generate_contrastive_probes
from armstrong.runtime.orchestrator import ArmstrongBrainOrchestrator
from armstrong.sleep.consolidation_loop import EpisodeRecord, SleepConsolidationDaemon
from armstrong.subcortical.acc_ghost_monitor import AccGhostMonitor, AlarmKind
from armstrong.subcortical.basal_router import ActionMode
from armstrong.subcortical.thalamus_gate import ThalamusSensoryGate


def _make_specialized_synthetic_substrate():
    torch.manual_seed(1969)
    cfg = ArmstrongConfig()
    cfg.substrate = SubstrateConfig(
        num_hidden_layers=10,
        hidden_size=64,
        num_experts=32,
        num_experts_per_tok=4,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        vocab_size=300,
    )
    cfg.chap.min_active_experts_per_layer = 8
    model = SyntheticQwen36MoE(cfg.substrate)

    with torch.no_grad():
        model.embed_tokens.weight.zero_()
        model.embed_tokens.weight[10:100, 0:20] = 2.0
        model.embed_tokens.weight[100:200, 20:42] = 2.0
        model.embed_tokens.weight[200:290, 42:64] = 2.0
        for layer in model.layers:
            g = layer["mlp"].gate
            g.weight.zero_()
            g.weight[0:12, 0:20] = 2.5
            g.weight[12:22, 20:42] = 2.5
            g.weight[22:32, 42:64] = 2.5

    return cfg, CorticalSubstrate(model, cfg.substrate)


class TestArmstrongBrain(unittest.TestCase):
    def test_config_loads_5090_yaml(self):
        repo_root = Path(__file__).resolve().parents[1]
        cfg = ArmstrongConfig.from_yaml(repo_root / "configs" / "armstrong_5090.yaml")
        self.assertEqual(cfg.substrate.num_hidden_layers, 40)
        self.assertEqual(cfg.substrate.num_experts, 256)
        self.assertTrue(cfg.substrate.is_full_attention_layer(3))
        self.assertFalse(cfg.substrate.is_full_attention_layer(2))

    def test_brodmann_laminar_chap_cuts_middle_layers_deepest(self):
        cfg, substrate = _make_specialized_synthetic_substrate()
        profiler = ChapSaliencyProfiler(cfg.substrate, cfg.chap)

        profiler.accumulate_split(substrate, [torch.arange(10, 42).reshape(2, 16)], "reason")
        profiler.accumulate_split(substrate, [torch.arange(100, 132).reshape(2, 16)], "trivia")
        profiler.accumulate_split(substrate, [torch.arange(200, 232).reshape(2, 16)], "arith")

        mask = profiler.build_brodmann_mask()
        self.assertGreater(mask.layers[0].retention_ratio, mask.layers[5].retention_ratio)
        self.assertGreater(mask.layers[9].retention_ratio, mask.layers[5].retention_ratio)
        self.assertGreater(len(mask.layers[5].ghost_fact_experts), 0)
        self.assertGreater(len(mask.layers[5].ghost_calc_experts), 0)

    def test_acc_ghost_nociception_and_cale_renormalization(self):
        cfg, substrate = _make_specialized_synthetic_substrate()
        profiler = ChapSaliencyProfiler(cfg.substrate, cfg.chap)
        profiler.accumulate_split(substrate, [torch.arange(10, 42).reshape(2, 16)], "reason")
        profiler.accumulate_split(substrate, [torch.arange(100, 132).reshape(2, 16)], "trivia")
        profiler.accumulate_split(substrate, [torch.arange(200, 232).reshape(2, 16)], "arith")
        mask = profiler.build_brodmann_mask()

        acc = AccGhostMonitor(mask, tau_fact=0.20, tau_calc=0.20)
        runtime = CaleMoEMaskRuntime(mask, acc_monitor=acc)
        substrate.attach_router_hooks(interceptor=runtime.make_router_interceptor())

        acc.reset_step()
        _ = substrate.model(torch.arange(10, 22).unsqueeze(0))
        self.assertEqual(acc.evaluate_alarm().kind, AlarmKind.NONE)

        acc.reset_step()
        out_calc = substrate.model(torch.arange(205, 217).unsqueeze(0))
        alarm_calc = acc.evaluate_alarm()
        self.assertEqual(alarm_calc.kind, AlarmKind.EXECUTE_CALC)
        l5_probs = torch.softmax(out_calc["router_logits"][5].float(), dim=-1)
        self.assertTrue(torch.allclose(l5_probs.sum(dim=-1), torch.ones(l5_probs.shape[0]), atol=1e-5))

        acc.reset_step()
        _ = substrate.model(torch.arange(105, 117).unsqueeze(0))
        self.assertEqual(acc.evaluate_alarm().kind, AlarmKind.RETRIEVE_FACT)

    def test_surgical_packer_strips_weights_and_saves_ghost_bank(self):
        cfg, substrate = _make_specialized_synthetic_substrate()
        profiler = ChapSaliencyProfiler(cfg.substrate, cfg.chap)
        profiler.accumulate_split(substrate, [torch.arange(10, 42).reshape(2, 16)], "reason")
        profiler.accumulate_split(substrate, [torch.arange(100, 132).reshape(2, 16)], "trivia")
        profiler.accumulate_split(substrate, [torch.arange(200, 232).reshape(2, 16)], "arith")
        mask = profiler.build_brodmann_mask()

        packer = CheckpointSurgicalPacker(mask)
        sd = substrate.model.state_dict()
        packed_sd, ghost_bank, stats = packer.pack_state_dict(sd)

        self.assertGreater(stats["params_excised"], 0)
        self.assertLess(stats["params_after"], stats["params_before"])
        self.assertEqual(len(ghost_bank), cfg.substrate.num_hidden_layers)
        self.assertEqual(tuple(ghost_bank["layer_5.full_router_weight"].shape), (32, 64))
        self.assertEqual(
            tuple(packed_sd["layers.5.mlp.gate.weight"].shape),
            (len(mask.layers[5].active_experts), 64),
        )

    def test_full_orchestrator_hipporag_sympy_cerebellum_and_sleep(self):
        cfg, substrate = _make_specialized_synthetic_substrate()
        profiler = ChapSaliencyProfiler(cfg.substrate, cfg.chap)
        profiler.accumulate_split(substrate, [torch.arange(10, 42).reshape(2, 16)], "reason")
        profiler.accumulate_split(substrate, [torch.arange(100, 132).reshape(2, 16)], "trivia")
        profiler.accumulate_split(substrate, [torch.arange(200, 232).reshape(2, 16)], "arith")
        mask = profiler.build_brodmann_mask()

        brain = ArmstrongBrainOrchestrator(cfg, substrate, mask)
        brain.hipporag.ingest_triple(KnowledgeTriple("Neil Armstrong", "commanded", "Apollo 11"))

        trace = brain.step(
            torch.arange(210, 222).unsqueeze(0),
            query_text="Neil Armstrong",
            calc_expression="4819 * 9372",
        )
        self.assertEqual(trace.routing_action.mode, ActionMode.CALL_CALC_MCP)
        self.assertTrue(any("45163668" in obs for obs in trace.tool_observations))

        bad = brain.compiler.compile_and_mount(
            "evil_tool", "unsafe", "def evil_tool(x):\n    import os\n    return x\n", []
        )
        self.assertFalse(bad.accepted)

        good = brain.compiler.compile_and_mount(
            "kinetic_energy",
            "Computes 0.5 * m * v^2",
            "def kinetic_energy(m: float, v: float) -> float:\n    return 0.5 * float(m) * (float(v) ** 2)\n",
            golden_io_cases=[({"m": 4.0, "v": 3.0}, 18.0)],
            numeric_fuzz_arg_ranges={"m": (0.1, 100.0), "v": (0.0, 500.0)},
            invariant_checker=lambda _kw, out: out >= 0.0,
        )
        self.assertTrue(good.accepted)
        self.assertEqual(brain.registry.call("kinetic_energy", m=10.0, v=5.0), 125.0)

        t_mem = TitansSurpriseMemory(hidden_size=64, rank=8, surprise_threshold=0.5)
        q = torch.randn(1, 1, 64)
        v = torch.randn(1, 1, 64)
        self.assertFalse(t_mem.surprise_gated_write(q, v, surprise_score=0.2))
        self.assertTrue(t_mem.surprise_gated_write(q, v, surprise_score=1.2))
        self.assertEqual(tuple(t_mem.read(q).shape), (1, 1, 64))

        gate = ThalamusSensoryGate(max_chars=120)
        filtered = gate.filter_tool_observation("web", "<html><script>alert(1)</script><body>Clean signal</body></html>")
        self.assertNotIn("alert(1)", filtered)
        self.assertIn("Clean signal", filtered)

        daemon = SleepConsolidationDaemon(brain.acc, brain.hipporag, brain.registry)
        old_tau = brain.acc.tau_fact[5]
        rep = daemon.run_sleep_cycle([
            EpisodeRecord(
                prompt="Missed tail fact",
                surprise=1.5,
                ghost_alarm_fired=False,
                triggered_layers=[],
                ungrounded_error_detected=True,
                false_alarm_tool_call=False,
                verified_triples=[KnowledgeTriple("Qwen3.6-35B-A3B", "uses", "3:1 Gated DeltaNet")],
            )
        ])
        self.assertEqual(rep.thresholds_tightened, 1)
        self.assertLess(brain.acc.tau_fact[5], old_tau)
        self.assertEqual(len(generate_contrastive_probes(count_per_split=10)["reason"]), 10)



    def test_hipporag_jsonl_persistence_roundtrip(self):
        import tempfile
        mem1 = HippoRagMemory()
        self.assertTrue(mem1.ingest_triple(KnowledgeTriple("Armstrong", "prunes", "associative layers 12-31", surprise=1.8)))
        self.assertFalse(mem1.ingest_triple(KnowledgeTriple("Armstrong", "prunes", "associative layers 12-31", surprise=1.8)))
        self.assertFalse(mem1.ingest_triple(KnowledgeTriple("  armstrong ", "PRUNES", "associative   layers 12-31")))
        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "hippo.jsonl"
            self.assertEqual(mem1.save_jsonl(fp), 1)
            self.assertEqual(list(Path(td).glob("*.tmp")), [])
            mem2 = HippoRagMemory()
            self.assertEqual(mem2.load_jsonl(fp), 1)
            # Reloading the same file must deduplicate to 0 new triples
            self.assertEqual(mem2.load_jsonl(fp), 0)
            hits = mem2.retrieve("associative layers")
            self.assertTrue(any("12-31" in h[0] for h in hits))

    def test_python_sandbox_and_z3_solver_organs(self):
        from armstrong.cerebellum.mcp_hot_registry import McpHotToolRegistry
        reg = McpHotToolRegistry(sandbox_timeout_sec=1.5)
        out_ok = reg.call("python_sandbox", code="print(sum(i*i for i in range(1, 11)))")
        self.assertEqual(out_ok, "385")

        out_future = reg.call(
            "python_sandbox",
            code="from __future__ import annotations\nx: int = 21 * 2\nprint(x)",
        )
        self.assertEqual(out_future, "42")

        out_timeout = reg.call("python_sandbox", code="while True:\n    pass")
        self.assertIn("SANDBOX_TIMEOUT", out_timeout)

        # Ensure default 4.0s timeout also returns SANDBOX_TIMEOUT (not RLIMIT_CPU SIGKILL)
        default_reg = McpHotToolRegistry()
        out_default_timeout = default_reg.call("python_sandbox", code="while True:\n    pass")
        self.assertIn("SANDBOX_TIMEOUT", out_default_timeout)

        out_oom = reg.call("python_sandbox", code="buf = bytearray(600 * 1024 * 1024)\nprint(len(buf))")
        self.assertIn("MemoryError", out_oom)

        out_logic = reg.call("z3_solve", smt2_or_equations="x + y == 42; x - y == 10", variables=["x", "y"])
        self.assertEqual(out_logic, "SAT: x=26, y=16")

        out_unsat = reg.call("z3_solve", smt2_or_equations="x > 10\nx < 5")
        self.assertEqual(out_unsat, "UNSAT")

        smt2_sat = "(declare-const a Int)\n(declare-const b Int)\n(assert (= (+ a b) 20))\n(assert (= (- a b) 4))"
        self.assertEqual(reg.call("z3_solve", smt2_or_equations=smt2_sat), "SAT: a=12, b=8")

        smt2_unsat = "(declare-const a Int)\n(assert (> a 5))\n(assert (< a 2))"
        self.assertEqual(reg.call("z3_solve", smt2_or_equations=smt2_unsat), "UNSAT")

    def test_fastmcp_cerebellum_server_and_config(self):
        import asyncio
        import json
        import tempfile
        from armstrong.cerebellum.mcp_server import create_armstrong_mcp_server

        repo_root = Path(__file__).resolve().parents[1]
        mcp_cfg_path = repo_root / ".agents" / "mcp_config.json"
        self.assertTrue(mcp_cfg_path.exists())
        mcp_cfg = json.loads(mcp_cfg_path.read_text(encoding="utf-8"))
        srv_cfg = mcp_cfg["mcpServers"]["armstrong-cerebellum"]
        self.assertEqual(srv_cfg["command"], "/home/keanu/projects/armstrong/.venv/bin/python")
        self.assertEqual(srv_cfg["args"], ["-m", "armstrong.cerebellum.mcp_server"])

        async def _verify_server():
            with tempfile.TemporaryDirectory() as td:
                mem_file = Path(td) / "cerebellum_hippo.jsonl"
                server = create_armstrong_mcp_server(memory_jsonl=mem_file)
                tools = await server.list_tools()
                tool_names = {t.name for t in tools}
                self.assertEqual(
                    tool_names,
                    {"sympy_calc", "python_sandbox", "z3_solve", "hipporag_query", "hipporag_store"},
                )

                calc_res = await server.call_tool("sympy_calc", {"expression": "19 * 23"})
                self.assertIn("437", str(calc_res))

                sbx_res = await server.call_tool("python_sandbox", {"code": "print(7 ** 3)"})
                self.assertIn("343", str(sbx_res))

                z3_res = await server.call_tool(
                    "z3_solve", {"smt2_or_equations": "p + q == 15; p - q == 3", "variables": ["p", "q"]}
                )
                self.assertIn("p=9, q=6", str(z3_res))

                store_res = await server.call_tool(
                    "hipporag_store",
                    {"subject": "Armstrong MCP", "relation": "exposes", "obj": "five cerebellar organs"},
                )
                self.assertIn("stored=True", str(store_res))
                self.assertTrue(mem_file.exists())

                # Reload a brand-new server against the persisted JSONL and query it
                server2 = create_armstrong_mcp_server(memory_jsonl=mem_file)
                query_res = await server2.call_tool("hipporag_query", {"query": "Armstrong MCP cerebellar organs"})
                self.assertIn("five cerebellar organs", str(query_res))

        asyncio.run(_verify_server())

    def test_packer_config_patching_uniform_vs_laminar(self):
        cfg, substrate = _make_specialized_synthetic_substrate()
        profiler = ChapSaliencyProfiler(cfg.substrate, cfg.chap)
        profiler.accumulate_split(substrate, [torch.arange(10, 42).reshape(2, 16)], "reason")
        profiler.accumulate_split(substrate, [torch.arange(100, 132).reshape(2, 16)], "trivia")
        profiler.accumulate_split(substrate, [torch.arange(200, 232).reshape(2, 16)], "arith")
        laminar_mask = profiler.build_brodmann_mask()

        packer = CheckpointSurgicalPacker(laminar_mask)
        patched_laminar = packer.patch_hf_config({"text_config": {"num_experts": 32, "num_experts_per_tok": 4}})
        self.assertFalse(patched_laminar["armstrong_surgery"]["is_uniform_expert_count"])
        self.assertEqual(patched_laminar["text_config"]["num_experts"], 32)

        cfg.chap.sensory_retention = 0.50
        cfg.chap.associative_retention = 0.50
        cfg.chap.prefrontal_retention = 0.50
        uniform_mask = profiler.build_brodmann_mask()
        uniform_packer = CheckpointSurgicalPacker(uniform_mask)
        patched_uniform = uniform_packer.patch_hf_config({"text_config": {"num_experts": 32, "num_experts_per_tok": 4}})
        self.assertTrue(patched_uniform["armstrong_surgery"]["is_uniform_expert_count"])
        self.assertEqual(patched_uniform["text_config"]["num_experts"], 16)

    def test_packer_directory_multishard_index_assets_and_mtp_invariants(self):
        import json
        import tempfile
        from safetensors.torch import load_file, save_file

        cfg, substrate = _make_specialized_synthetic_substrate()
        profiler = ChapSaliencyProfiler(cfg.substrate, cfg.chap)
        profiler.accumulate_split(substrate, [torch.arange(10, 42).reshape(2, 16)], "reason")
        profiler.accumulate_split(substrate, [torch.arange(100, 132).reshape(2, 16)], "trivia")
        profiler.accumulate_split(substrate, [torch.arange(200, 232).reshape(2, 16)], "arith")
        cfg.chap.sensory_retention = 0.50
        cfg.chap.associative_retention = 0.50
        cfg.chap.prefrontal_retention = 0.50
        mask = profiler.build_brodmann_mask()
        packer = CheckpointSurgicalPacker(mask)

        full_sd = substrate.model.state_dict()
        # Add NEXTN MTP head & ViT weights to verify cortical surgery invariants
        full_sd["mtp.layers.0.mlp.gate.weight"] = torch.randn(32, 64)
        full_sd["mtp.layers.0.mlp.experts.0.gate_proj.weight"] = torch.randn(32, 64)
        full_sd["visual.blocks.0.attn.qkv.weight"] = torch.randn(64, 64)

        keys = sorted(full_sd.keys())
        mid = len(keys) // 2
        shard1_sd = {k: full_sd[k] for k in keys[:mid]}
        shard2_sd = {k: full_sd[k] for k in keys[mid:]}

        with tempfile.TemporaryDirectory() as td:
            src_dir = Path(td) / "src_model"
            out_dir = Path(td) / "packed_model"
            src_dir.mkdir()

            s1_name = "model-00001-of-00002.safetensors"
            s2_name = "model-00002-of-00002.safetensors"
            save_file(shard1_sd, str(src_dir / s1_name))
            save_file(shard2_sd, str(src_dir / s2_name))

            orig_weight_map = {k: s1_name for k in shard1_sd}
            orig_weight_map.update({k: s2_name for k in shard2_sd})
            (src_dir / "model.safetensors.index.json").write_text(
                json.dumps({"metadata": {"total_size": 0}, "weight_map": orig_weight_map}),
                encoding="utf-8",
            )
            (src_dir / "config.json").write_text(
                json.dumps({"text_config": {"num_experts": 32, "num_experts_per_tok": 4}}),
                encoding="utf-8",
            )
            (src_dir / "tokenizer.json").write_text('{"version": "1.0"}', encoding="utf-8")
            (src_dir / "processor_config.json").write_text('{"processor_class": "Qwen3VLProcessor"}', encoding="utf-8")

            report = packer.pack_directory(src_dir, out_dir)
            self.assertGreater(report["params_excised"], 0)
            self.assertGreater(report["total_bytes_after"], 0)

            # Verify index rebuilt with zero deleted expert keys
            idx_path = out_dir / "model.safetensors.index.json"
            self.assertTrue(idx_path.exists())
            idx = json.loads(idx_path.read_text(encoding="utf-8"))
            self.assertEqual(idx["metadata"]["total_size"], report["total_bytes_after"])
            for k in idx["weight_map"]:
                if ".mlp.experts." in k and not k.startswith("mtp."):
                    exp_id = int(k.split(".mlp.experts.")[1].split(".")[0])
                    self.assertLess(exp_id, 16)

            # Verify Ghost Receptors preserved intact for all 10 layers
            ghosts = load_file(str(out_dir / "ghost_receptors.safetensors"))
            self.assertEqual(len(ghosts), 10)
            self.assertEqual(tuple(ghosts["layer_0.full_router_weight"].shape), (32, 64))
            self.assertTrue(torch.equal(ghosts["layer_0.full_router_weight"], full_sd["layers.0.mlp.gate.weight"]))

            # Verify NEXTN MTP head & ViT preserved untouched across packed shards
            reloaded = {}
            for sname in (s1_name, s2_name):
                reloaded.update(load_file(str(out_dir / sname)))
            self.assertEqual(set(reloaded.keys()), set(idx["weight_map"].keys()))
            self.assertTrue(torch.equal(reloaded["mtp.layers.0.mlp.gate.weight"], full_sd["mtp.layers.0.mlp.gate.weight"]))
            self.assertTrue(
                torch.equal(
                    reloaded["mtp.layers.0.mlp.experts.0.gate_proj.weight"],
                    full_sd["mtp.layers.0.mlp.experts.0.gate_proj.weight"],
                )
            )
            self.assertTrue(torch.equal(reloaded["visual.blocks.0.attn.qkv.weight"], full_sd["visual.blocks.0.attn.qkv.weight"]))

            # Verify patched config and copied tokenizer/processor assets
            patched_cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(patched_cfg["text_config"]["num_experts"], 16)
            self.assertTrue(patched_cfg["armstrong_surgery"]["is_uniform_expert_count"])
            self.assertEqual(patched_cfg["armstrong_surgery"]["layer_num_experts"]["5"], 16)
            self.assertTrue((out_dir / "tokenizer.json").exists())
            self.assertTrue((out_dir / "processor_config.json").exists())
            self.assertTrue((out_dir / "armstrong_laminar_mask.json").exists())

    def test_disjoint_subcortical_eval_gauntlet(self):
        from armstrong.eval_harness import build_disjoint_eval_gauntlet, run_subcortical_gauntlet
        with self.assertRaises(ValueError):
            build_disjoint_eval_gauntlet(per_track=2, seed=1969)
        rep = run_subcortical_gauntlet(per_track=4, seed=2027)
        self.assertEqual(rep.total_items, 12)
        self.assertEqual(rep.tool_augmented_passed, 12)
        self.assertEqual(rep.track_scores, {"calc": 1.0, "fact": 1.0, "logic_code": 1.0})


if __name__ == "__main__":
    unittest.main()
