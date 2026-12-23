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
        with self.assertRaises(ValueError):
            build_disjoint_eval_gauntlet(per_track=0, seed=2027)
        rep = run_subcortical_gauntlet(per_track=4, seed=2027)
        self.assertEqual(rep.total_items, 12)
        self.assertEqual(rep.tool_augmented_passed, 12)
        self.assertEqual(rep.track_scores, {"calc": 1.0, "fact": 1.0, "logic_code": 1.0})

    def test_hipporag2_passages_contains_edges_multihop_ppr_and_jsonl_roundtrip(self):
        import tempfile

        mem = HippoRagMemory(top_k=6)
        passage_text = (
            "During Apollo 11 lunar descent, Guidance Officer Steve Bales authorized "
            "continuing through program alarms 1202 and 1201 on the Luminary 099 software."
        )
        pid, added_count = mem.ingest_passage(
            passage=passage_text,
            triples=[
                KnowledgeTriple("Steve Bales", "authorized", "Apollo 11 descent"),
                KnowledgeTriple("Apollo 11 descent", "ran_software", "Luminary 099"),
            ],
            passage_id="apollo_descent_log",
        )
        self.assertEqual(pid, "passage:apollo_descent_log")
        self.assertEqual(added_count, 2)
        self.assertEqual(mem.get_passage("apollo_descent_log"), passage_text)
        self.assertEqual(mem.graph.nodes[pid]["node_type"], "passage")
        self.assertEqual(mem.graph.nodes["steve bales"]["node_type"], "phrase")

        # Verify bidirectional `contains` / `inv:contains` edges linking passage to phrase nodes
        contains_targets = {
            v
            for _, v, data in mem.graph.out_edges(pid, data=True)
            if data.get("relation") == "contains"
        }
        self.assertTrue({"steve bales", "apollo 11 descent", "luminary 099"}.issubset(contains_targets))
        inv_edges = [
            data.get("relation")
            for _, v, data in mem.graph.out_edges("steve bales", data=True)
            if v == pid
        ]
        self.assertIn("inv:contains", inv_edges)

        # Add a 2-hop fact linked through "Luminary 099" without mentioning program alarms
        self.assertTrue(
            mem.ingest_triple(KnowledgeTriple("Luminary 099", "written_by", "Margaret Hamilton team"))
        )
        # Deduplicated ingestion returns False even with case/whitespace variants
        self.assertFalse(
            mem.ingest_triple(KnowledgeTriple("  steve  bales ", "AUTHORIZED", "apollo 11 descent"))
        )

        # Query using passage-only keywords ("program alarms 1202") -> PPR bridges via passage -> 2-hop fact
        hits = mem.retrieve("program alarms 1202")
        query_hits = mem.query("program alarms 1202")
        self.assertEqual(hits, query_hits)
        self.assertTrue(any("Luminary 099" in text for text, _ in hits))
        self.assertTrue(any("passage=" in text for text, _ in hits))
        self.assertTrue(any("Margaret Hamilton team" in text for text, _ in hits))

        passage_hits = mem.retrieve_passages("program alarms 1202")
        self.assertGreaterEqual(len(passage_hits), 1)
        self.assertEqual(passage_hits[0][0], pid)
        self.assertIn("Luminary 099", passage_hits[0][1])

        # Standalone passage without triples + custom dense embed_fn check
        standalone_pid, standalone_added = mem.ingest_passage(
            "Blackwell RTX 5090 supplies 32 GB GDDR7 memory bandwidth for cortical profiling.",
            passage_id="rtx5090_note",
        )
        self.assertEqual(standalone_added, 0)

        # Atomic JSONL round-trip preserves triples, passages, and standalone passage records
        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "hippo2.jsonl"
            written = mem.save_jsonl(fp)
            self.assertEqual(written, 4)  # 3 triples + 1 standalone passage
            self.assertEqual(list(Path(td).glob("*.tmp")), [])

            mem2 = HippoRagMemory(top_k=6)
            loaded = mem2.load_jsonl(fp)
            self.assertEqual(loaded, 4)
            # Second load deduplicates completely
            self.assertEqual(mem2.load_jsonl(fp), 0)
            self.assertEqual(mem2.get_passage("apollo_descent_log"), passage_text)
            self.assertIsNotNone(mem2.get_passage(standalone_pid))
            self.assertEqual(mem2.graph.nodes[pid]["node_type"], "passage")
            reloaded_hits = mem2.query("program alarms 1202")
            self.assertTrue(any("Margaret Hamilton team" in text for text, _ in reloaded_hits))

            # Verify custom dense embed_fn cosine retrieval
            def _toy_embed(text: str):
                t = text.lower()
                return [
                    1.0 if ("quantum" in t or "blackwell" in t or "gddr7" in t) else 0.0,
                    1.0 if ("apollo" in t or "lunar" in t) else 0.0,
                ]

            dense_mem = HippoRagMemory(embed_fn=_toy_embed, dense_weight=0.8)
            dense_mem.load_jsonl(fp)
            dense_passages = dense_mem.retrieve_passages("quantum")
            self.assertTrue(any(p_id == standalone_pid for p_id, _, _ in dense_passages))

            # Verify MCP hipporag_store accepts HippoRAG 2 passage + passage_id and persists across reload
            import asyncio
            from armstrong.cerebellum.mcp_server import create_armstrong_mcp_server

            async def _verify_mcp_passage_store():
                mcp_mem_file = Path(td) / "mcp_hippo2.jsonl"
                srv1 = create_armstrong_mcp_server(memory_jsonl=mcp_mem_file)
                store_out = await srv1.call_tool(
                    "hipporag_store",
                    {
                        "subject": "HippoRAG 2",
                        "relation": "connects",
                        "obj": "passage context nodes",
                        "passage": "HippoRAG 2 links dense-sparse passage context nodes via contains edges.",
                        "passage_id": "hippo2_doc",
                    },
                )
                self.assertIn("stored=True", str(store_out))
                srv2 = create_armstrong_mcp_server(memory_jsonl=mcp_mem_file)
                q_out = await srv2.call_tool("hipporag_query", {"query": "contains edges dense-sparse"})
                self.assertIn("passage context nodes", str(q_out))

            asyncio.run(_verify_mcp_passage_store())

    def test_python_sandbox_isolation_and_z3_combinators(self):
        import os
        from armstrong.cerebellum.mcp_hot_registry import McpHotToolRegistry

        reg = McpHotToolRegistry(sandbox_timeout_sec=2.0)
        os.environ["ARMSTRONG_TEST_SECRET_ENV"] = "should_not_leak"
        try:
            iso_out = reg.call(
                "python_sandbox",
                code=(
                    "import os, resource, sys\n"
                    "as_soft, as_hard = resource.getrlimit(resource.RLIMIT_AS)\n"
                    "cpu_soft, cpu_hard = resource.getrlimit(resource.RLIMIT_CPU)\n"
                    "print(sys.flags.isolated, sys.flags.dont_write_bytecode, "
                    "'ARMSTRONG_TEST_SECRET_ENV' in os.environ, as_soft, cpu_soft > 0)\n"
                ),
            )
        finally:
            os.environ.pop("ARMSTRONG_TEST_SECRET_ENV", None)

        self.assertEqual(iso_out, f"1 1 False {512 * 1024 * 1024} True")

        # Verify Z3 boolean combinators & newline-separated constraints
        comb_out = reg.call(
            "z3_solve",
            smt2_or_equations="Distinct(a, b)\na >= 1\na <= 2\nb >= 1\nb <= 2\na < b",
            variables=["a", "b"],
        )
        self.assertEqual(comb_out, "SAT: a=1, b=2")

    def test_packer_laminar_multishard_fused_experts_and_inplace_guard(self):
        import json
        import tempfile
        from safetensors.torch import load_file, save_file

        cfg, substrate = _make_specialized_synthetic_substrate()
        profiler = ChapSaliencyProfiler(cfg.substrate, cfg.chap)
        profiler.accumulate_split(substrate, [torch.arange(10, 42).reshape(2, 16)], "reason")
        profiler.accumulate_split(substrate, [torch.arange(100, 132).reshape(2, 16)], "trivia")
        profiler.accumulate_split(substrate, [torch.arange(200, 232).reshape(2, 16)], "arith")
        laminar_mask = profiler.build_brodmann_mask()
        packer = CheckpointSurgicalPacker(laminar_mask)

        full_sd = substrate.model.state_dict()
        # Add fused expert tensors + scale + ViT + MTP to verify all invariants under laminar mask
        full_sd["layers.5.mlp.experts.gate_up_proj.weight"] = torch.randn(32, 64, 64)
        full_sd["layers.5.mlp.experts.down_proj.weight_scale_inv"] = torch.randn(32, 1)
        full_sd["vision_tower.blocks.0.weight"] = torch.randn(16, 16)
        full_sd["mtp.layers.0.mlp.gate.weight"] = torch.randn(32, 64)

        with tempfile.TemporaryDirectory() as td:
            src_dir = Path(td) / "src_laminar"
            out_dir = Path(td) / "dst_laminar"
            src_dir.mkdir()

            save_file(full_sd, str(src_dir / "model-00001-of-00001.safetensors"))
            (src_dir / "model.safetensors.index.json").write_text(
                json.dumps({"metadata": {"total_size": 0}, "weight_map": {k: "model-00001-of-00001.safetensors" for k in full_sd}}),
                encoding="utf-8",
            )
            (src_dir / "config.json").write_text(
                json.dumps({"text_config": {"num_experts": 32, "num_experts_per_tok": 4}}),
                encoding="utf-8",
            )
            (src_dir / "added_tokens.json").write_text("{}", encoding="utf-8")
            (src_dir / "tokenizer.model").write_text("stub", encoding="utf-8")

            # In-place overwrite must raise ValueError
            with self.assertRaises(ValueError):
                packer.pack_directory(src_dir, src_dir)

            report = packer.pack_directory(src_dir, out_dir)
            self.assertGreater(report["params_excised"], 0)

            patched_cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
            self.assertFalse(patched_cfg["armstrong_surgery"]["is_uniform_expert_count"])
            # Non-uniform laminar mask must NOT overwrite text_config.num_experts
            self.assertEqual(patched_cfg["text_config"]["num_experts"], 32)
            l5_expected = len(laminar_mask.layers[5].active_experts)
            self.assertEqual(patched_cfg["armstrong_surgery"]["layer_num_experts"]["5"], l5_expected)

            packed_sd = load_file(str(out_dir / "model-00001-of-00001.safetensors"))
            idx = json.loads((out_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
            self.assertEqual(set(packed_sd.keys()), set(idx["weight_map"].keys()))
            self.assertEqual(tuple(packed_sd["layers.5.mlp.experts.gate_up_proj.weight"].shape), (l5_expected, 64, 64))
            self.assertEqual(tuple(packed_sd["layers.5.mlp.experts.down_proj.weight_scale_inv"].shape), (l5_expected, 1))
            self.assertTrue(torch.equal(packed_sd["vision_tower.blocks.0.weight"], full_sd["vision_tower.blocks.0.weight"]))
            self.assertTrue(torch.equal(packed_sd["layers.5.mlp.shared_expert.gate_proj.weight"], full_sd["layers.5.mlp.shared_expert.gate_proj.weight"]))
            self.assertTrue(torch.equal(packed_sd["mtp.layers.0.mlp.gate.weight"], full_sd["mtp.layers.0.mlp.gate.weight"]))
            self.assertTrue((out_dir / "added_tokens.json").exists())
            self.assertTrue((out_dir / "tokenizer.model").exists())

            ghosts = load_file(str(out_dir / "ghost_receptors.safetensors"))
            self.assertEqual(len(ghosts), 10)
            self.assertTrue(torch.equal(ghosts["layer_5.full_router_weight"], full_sd["layers.5.mlp.gate.weight"]))

    def test_live_decoder_mid_generation_interrupt_prefill_skip_titans_and_cooldown(self):
        from armstrong.runtime.live_decoder import ArmstrongLiveDecoder

        cfg, substrate = _make_specialized_synthetic_substrate()
        profiler = ChapSaliencyProfiler(cfg.substrate, cfg.chap)
        profiler.accumulate_split(substrate, [torch.arange(10, 42).reshape(2, 16)], "reason")
        profiler.accumulate_split(substrate, [torch.arange(100, 132).reshape(2, 16)], "trivia")
        profiler.accumulate_split(substrate, [torch.arange(200, 232).reshape(2, 16)], "arith")
        mask = profiler.build_brodmann_mask()

        # Configure 10-layer thalamus prefill skip range within synthetic layers [0..9]
        cfg.subcortical.prefill_skip_layer_range = (6, 9)
        cfg.subcortical.tau_fact_default = 0.20
        cfg.subcortical.tau_calc_default = 0.20
        cfg.memory.surprise_write_threshold = 0.40

        brain = ArmstrongBrainOrchestrator(cfg, substrate, mask)
        brain.hipporag.ingest_passage(
            "Apollo 11 Guidance Computer operated at 2.048 MHz during lunar landing.",
            triples=[KnowledgeTriple("Apollo 11 Guidance Computer", "clock_frequency", "2.048 MHz")],
            passage_id="agc_clock",
        )

        # Force a genuine mid-generation EXECUTE_CALC spike:
        # Step 0 starts on a `reason` prompt (AlarmKind.NONE) and emits token 215 (arith -> GHOST_CALC).
        reason_prompt = torch.tensor([[12, 13, 14, 15]], dtype=torch.long)
        substrate.clear_hooks()
        with torch.no_grad():
            probe_out = substrate.model(reason_prompt)
            h_reason = probe_out["hidden_states"][0, -1].clone()
            substrate.model.lm_head.weight.zero_()
            substrate.model.lm_head.weight[215] = h_reason

        # Spy on model.forward AND routed expert calls in skipped layer 7 to verify prefill-skip truly ran
        orig_forward = substrate.model.forward
        forward_skip_args = []
        skipped_layer_routed_calls = {"during_skip": 0}
        in_skip_flag = {"active": False}

        def _spy_forward(input_ids, skip_routed_moe_layers=None):
            forward_skip_args.append(skip_routed_moe_layers)
            if skip_routed_moe_layers and 7 in skip_routed_moe_layers:
                in_skip_flag["active"] = True
            try:
                return orig_forward(input_ids, skip_routed_moe_layers=skip_routed_moe_layers)
            finally:
                in_skip_flag["active"] = False

        expert_handles = []
        for exp_mod in substrate.model.layers[7]["mlp"].experts:
            def _exp_hook(_mod, _inp, _out):
                if in_skip_flag["active"]:
                    skipped_layer_routed_calls["during_skip"] += 1
            expert_handles.append(exp_mod.register_forward_hook(_exp_hook))

        substrate.model.forward = _spy_forward  # type: ignore[method-assign]
        try:
            decoder = ArmstrongLiveDecoder.from_orchestrator(
                brain,
                interrupt_cooldown_steps=4,
            )

            def _calc_extractor(_ctx_ids, alarm_kind):
                if alarm_kind == AlarmKind.EXECUTE_CALC:
                    return {"expression": "1337 * 42"}
                return None

            res = decoder.decode(
                reason_prompt,
                max_new_tokens=5,
                tool_arg_extractor=_calc_extractor,
            )
        finally:
            substrate.model.forward = orig_forward  # type: ignore[method-assign]
            for h in expert_handles:
                h.remove()

        # Zero leaked router hooks after decode completes
        self.assertEqual(len(substrate._hook_handles), 0)
        # First step emitted token 215 (no alarm on reason prompt), then mid-generation EXECUTE_CALC fired
        self.assertEqual(res.generated_ids[0], 215)
        self.assertIn(AlarmKind.EXECUTE_CALC, res.interrupts_triggered)
        self.assertTrue(any("<obs tool='sympy_calc'>" in obs and "56154" in obs for obs in res.observations_injected))
        self.assertGreaterEqual(decoder.prefill_skip_invocations, 1)
        self.assertEqual(decoder.last_prefill_skip_layers, {6, 7, 8})
        self.assertIn({6, 7, 8}, forward_skip_args)
        self.assertEqual(skipped_layer_routed_calls["during_skip"], 0)
        self.assertGreaterEqual(res.titans_writes, 1)
        self.assertGreaterEqual(len(res.step_regimes), 5)

        # Verify RETRIEVE_FACT and DUAL_GROUNDING interrupts end-to-end
        fact_prompt = torch.tensor([[105, 106, 107]], dtype=torch.long)
        res_fact = decoder.decode(
            fact_prompt,
            max_new_tokens=3,
            tool_arg_extractor=lambda _ctx, kind: {"query": "Apollo 11 Guidance Computer clock_frequency"}
            if kind == AlarmKind.RETRIEVE_FACT
            else None,
        )
        self.assertEqual(len(substrate._hook_handles), 0)
        self.assertIn(AlarmKind.RETRIEVE_FACT, res_fact.interrupts_triggered)
        self.assertTrue(any("<obs tool='hipporag_query'>" in obs and "2.048 MHz" in obs for obs in res_fact.observations_injected))

        # Craft token 295 to trigger cross-layer DUAL_GROUNDING (layer 3 -> GHOST_FACT, layer 4 -> GHOST_CALC)
        with torch.no_grad():
            substrate.model.embed_tokens.weight[295].zero_()
            substrate.model.embed_tokens.weight[295, 20:42] = 2.0
            substrate.model.embed_tokens.weight[295, 42:64] = 2.0
            substrate.model.layers[3]["mlp"].gate.weight[22:32] = 0.0
            substrate.model.layers[4]["mlp"].gate.weight[12:22] = 0.0

        dual_prompt = torch.tensor([[12, 295]], dtype=torch.long)
        res_dual = decoder.decode(
            dual_prompt,
            max_new_tokens=3,
            tool_arg_extractor=lambda _ctx, kind: {
                "query": "Apollo 11 Guidance Computer",
                "expression": "2048 * 2",
            }
            if kind == AlarmKind.DUAL_GROUNDING
            else None,
        )
        self.assertEqual(len(substrate._hook_handles), 0)
        self.assertIn(AlarmKind.DUAL_GROUNDING, res_dual.interrupts_triggered)
        self.assertTrue(any("hipporag_query" in obs and "2.048 MHz" in obs for obs in res_dual.observations_injected))
        self.assertTrue(any("sympy_calc" in obs and "4096" in obs for obs in res_dual.observations_injected))

        # Verify cooldown prevents infinite interrupt loops when every emitted token keeps triggering alarms
        with torch.no_grad():
            # Force lm_head to always emit token 220 (arith) regardless of hidden state sign by making token 220
            # align with actual hidden state of arith & obs tokens via constant-like positive projection
            substrate.model.lm_head.weight.zero_()
            substrate.model.lm_head.weight[220].fill_(1.0)
            # Ensure hidden states have positive sum by shifting norm weight positive
            substrate.model.norm.weight.fill_(1.0)

        # Even if every single step triggers EXECUTE_CALC, cooldown=3 with max_new_tokens=6 caps interrupts <= 2
        res_cool = decoder.decode(
            torch.tensor([[220, 221]], dtype=torch.long),
            max_new_tokens=6,
            interrupt_cooldown_steps=3,
            tool_arg_extractor=lambda _ctx, _kind: {"expression": "6 * 7"},
        )
        self.assertEqual(len(substrate._hook_handles), 0)
        self.assertGreaterEqual(len(res_cool.interrupts_triggered), 1)
        self.assertLessEqual(len(res_cool.interrupts_triggered), 2)
        self.assertTrue(any("42" in obs for obs in res_cool.observations_injected))

    def test_mission_control_telemetry_server_and_custom_subagents(self):
        import importlib.util
        import json
        import tempfile
        import threading
        import urllib.error
        import urllib.request
        import yaml

        repo_root = Path(__file__).resolve().parents[1]

        # 1. Verify no duplicate GEMINI.md and valid YAML frontmatter on custom subagents
        self.assertFalse((repo_root / "GEMINI.md").exists())
        self.assertFalse((repo_root / ".agents" / "GEMINI.md").exists())

        for agent_name in ("cortex-surgeon", "subcortical-verifier"):
            agent_path = repo_root / ".agents" / "agents" / f"{agent_name}.md"
            self.assertTrue(agent_path.exists(), f"Missing {agent_path}")
            content = agent_path.read_text(encoding="utf-8")
            self.assertTrue(content.startswith("---\n"))
            parts = content.split("---\n", 2)
            self.assertEqual(len(parts), 3)
            meta = yaml.safe_load(parts[1])
            self.assertEqual(meta["name"], agent_name)
            self.assertTrue(meta["subagent"] is True)
            self.assertTrue(isinstance(meta["description"], str) and len(meta["description"]) > 10)

        # 2. Smoke-test scripts/05_serve_progress.py on an ephemeral port
        script_path = repo_root / "scripts" / "05_serve_progress.py"
        spec = importlib.util.spec_from_file_location("armstrong_serve_progress", script_path)
        self.assertIsNotNone(spec)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        with tempfile.TemporaryDirectory() as td:
            art_dir = Path(td)
            (art_dir / "progress.json").write_text(
                json.dumps({
                    "project": "Project Armstrong",
                    "version": "v0.2.5",
                    "status": "passed",
                    "branch": "main",
                    "commit": "abcdef1234567890",
                    "pytest": {"passed": 16, "failed": 0},
                    "gauntlet": {"total_items": 30, "overall_accuracy": 1.0},
                    "workers": [{"name": "verifier", "status": "done", "summary": "All green"}],
                    "milestones": [{"name": "v0.2.5", "status": "completed", "progress_pct": 100}],
                }),
                encoding="utf-8",
            )
            (art_dir / "carbon_sync.md").write_text(
                "# Carbon Sync Digest\n\n- **Branch:** `main`\n- **Commit:** `abcdef1234567890`\n<script>alert(1)</script>\n",
                encoding="utf-8",
            )

            server = mod.create_server(host="127.0.0.1", port=0, artifacts_dir=art_dir, quiet=True)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                base = f"http://127.0.0.1:{port}"
                with urllib.request.urlopen(f"{base}/") as resp:
                    self.assertEqual(resp.status, 200)
                    html_body = resp.read().decode("utf-8")
                    self.assertIn("Project Armstrong", html_body)
                    self.assertIn("v0.2.5", html_body)
                    self.assertIn("abcdef123456", html_body)
                    # XSS tag must be escaped
                    self.assertNotIn("<script>alert(1)</script>", html_body)
                    self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", html_body)

                with urllib.request.urlopen(f"{base}/api/progress") as resp:
                    self.assertEqual(resp.status, 200)
                    payload = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(payload["ok"])
                    self.assertEqual(payload["progress"]["version"], "v0.2.5")
                    self.assertEqual(payload["progress_meta"]["status"], "ok")
                    self.assertEqual(payload["carbon_sync"]["status"], "ok")

                with urllib.request.urlopen(f"{base}/health") as resp:
                    self.assertEqual(resp.status, 200)
                    health = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(health["status"], "ok")

                # Malformed progress.json must degrade gracefully (still HTTP 200)
                (art_dir / "progress.json").write_text("{broken json", encoding="utf-8")
                with urllib.request.urlopen(f"{base}/api/progress") as resp:
                    self.assertEqual(resp.status, 200)
                    bad_payload = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(bad_payload["progress_meta"]["status"], "invalid_json")

                with self.assertRaises(urllib.error.HTTPError) as ctx_err:
                    urllib.request.urlopen(f"{base}/does-not-exist")
                self.assertEqual(ctx_err.exception.code, 404)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2.0)


if __name__ == "__main__":
    unittest.main()
