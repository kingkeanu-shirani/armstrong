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

    def test_v030_3d_fused_norms_fp8_scales_mtp_exclusion_and_vision_pinning(self):
        import torch.nn as nn

        # 1. 3D fused [E, H, I] and [E, I, H] down_proj norm scoring
        class _FusedExperts3D(nn.Module):
            def __init__(self, weight: torch.Tensor, scale: torch.Tensor | None = None, scale_attr: str = "down_proj_scale_inv"):
                super().__init__()
                self.down_proj = nn.Parameter(weight)
                if scale is not None:
                    self.register_buffer(scale_attr, scale)

        class _MockMoeBlock(nn.Module):
            def __init__(self, experts: nn.Module):
                super().__init__()
                self.experts = experts

        # [E=4, H=8, I=16] with exact 1x, 2x, 3x, 4x Frobenius norms
        base_ehi = torch.ones(4, 8, 16, dtype=torch.float32)
        for e_idx, mult in enumerate((1.0, 2.0, 3.0, 4.0)):
            base_ehi[e_idx] *= mult
        norms_ehi = ChapSaliencyProfiler._estimate_expert_weight_norms(
            _MockMoeBlock(_FusedExperts3D(base_ehi)), num_experts=4
        )
        expected_ratios = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float64) / 2.5
        self.assertTrue(torch.allclose(norms_ehi, expected_ratios, atol=1e-6))
        self.assertAlmostEqual(float(norms_ehi.mean().item()), 1.0, places=6)

        # [E=4, I=16, H=8] transposed layout + per-expert weight_scale_inv
        base_eih = torch.ones(4, 16, 8, dtype=torch.float32)
        per_expert_scale = torch.tensor([1.0, 3.0, 5.0, 7.0], dtype=torch.float32)
        norms_eih = ChapSaliencyProfiler._estimate_expert_weight_norms(
            _MockMoeBlock(_FusedExperts3D(base_eih, scale=per_expert_scale, scale_attr="weight_scale_inv")),
            num_experts=4,
        )
        expected_scaled = torch.tensor([1.0, 3.0, 5.0, 7.0], dtype=torch.float64) / 4.0
        self.assertTrue(torch.allclose(norms_eih, expected_scaled, atol=1e-6))

        # Blockwise FP8 down_proj_scale_inv [E, B1, B2]
        fp8_w = torch.ones(4, 8, 16, dtype=torch.float8_e4m3fn)
        block_scale = torch.ones(4, 2, 4, dtype=torch.float32)
        for e_idx, mult in enumerate((0.5, 1.0, 2.0, 4.5)):
            block_scale[e_idx] *= mult
        norms_fp8 = ChapSaliencyProfiler._estimate_expert_weight_norms(
            _MockMoeBlock(_FusedExperts3D(fp8_w, scale=block_scale, scale_attr="down_proj_scale_inv")),
            num_experts=4,
        )
        expected_fp8 = torch.tensor([0.5, 1.0, 2.0, 4.5], dtype=torch.float64) / 2.0
        self.assertTrue(torch.allclose(norms_fp8, expected_fp8, atol=1e-5))

        # 2. discover_moe_blocks() strictly excludes mtp. / nextn / vision modules
        class _DummyMoeLayer(nn.Module):
            def __init__(self, hidden: int = 16, num_experts: int = 4):
                super().__init__()
                self.mlp = nn.Module()
                self.mlp.gate = nn.Linear(hidden, num_experts, bias=False)

        class _DummyMtpLayer(_DummyMoeLayer):
            pass

        class _DummyMultimodalModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.model = nn.Module()
                self.model.language_model = nn.Module()
                # 3 main layers + 1 trailing MTP layer inside same list + separate mtp & visual towers
                self.model.language_model.layers = nn.ModuleList([
                    _DummyMoeLayer(),
                    _DummyMoeLayer(),
                    _DummyMoeLayer(),
                    _DummyMtpLayer(),
                ])
                self.mtp = nn.Module()
                self.mtp.layers = nn.ModuleList([_DummyMoeLayer()])
                self.visual = nn.Module()
                self.visual.blocks = nn.ModuleList([nn.Linear(16, 16)])
                self.hf_device_map = {
                    "visual": 0,
                    "visual.blocks.0": 0,
                    "model.language_model.layers.0": 0,
                }

        dummy_model = _DummyMultimodalModel()
        sub_cfg = SubstrateConfig(num_hidden_layers=3, hidden_size=16, num_experts=4, num_experts_per_tok=2)
        sub = CorticalSubstrate(dummy_model, sub_cfg)
        blocks = sub.discover_moe_blocks()
        self.assertEqual([idx for idx, _, _ in blocks], [0, 1, 2])
        for _, mlp, gate in blocks:
            self.assertNotIsInstance(mlp, _DummyMtpLayer)
            self.assertIsNot(gate, dummy_model.mtp.layers[0].mlp.gate)

        # 3. Vision CPU pinning helper updates vision submodules & hf_device_map
        pinned = CorticalSubstrate._pin_vision_modules_to_cpu(dummy_model)
        self.assertIn("visual", pinned)
        self.assertEqual(dummy_model.hf_device_map["visual"], "cpu")
        self.assertEqual(dummy_model.hf_device_map["visual.blocks.0"], "cpu")
        self.assertEqual(dummy_model.hf_device_map["model.language_model.layers.0"], 0)
        for p in dummy_model.visual.parameters():
            self.assertEqual(p.device.type, "cpu")

        # 4. Verify cortex_surgery.md documents upstream transformers #47467 gradient checkpointing invariant
        repo_root = Path(__file__).resolve().parents[1]
        rules_text = (repo_root / ".agents" / "rules" / "cortex_surgery.md").read_text(encoding="utf-8")
        self.assertIn("#47467", rules_text)
        self.assertIn("Qwen3_5MoeExperts", rules_text)
        self.assertIn("gradient_checkpointing_enable", rules_text)





    def test_v032_exact_swiglu_activation_norms_synthetic_and_hf_fp8(self):
        import torch.nn as nn
        import torch.nn.functional as F
        from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
        from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM
        from armstrong import __version__
        from armstrong.config import ChapSurgeryConfig

        import re as _re
        self.assertGreaterEqual(tuple(int(_re.match(r"\d+", p).group()) for p in __version__.split(".")[:3]), (0, 3, 2))

        # --- Part A: SyntheticQwen36MoE exact SwiGLU norms, zero unselected calls, vs weight_frobenius ---
        torch.manual_seed(2027)
        sub_cfg = SubstrateConfig(
            num_hidden_layers=2,
            hidden_size=16,
            num_experts=8,
            num_experts_per_tok=2,
            moe_intermediate_size=12,
            shared_expert_intermediate_size=12,
            vocab_size=64,
        )
        model = SyntheticQwen36MoE(sub_cfg).eval()
        mlp0 = model.layers[0]["mlp"]

        # Direct _compute_active_expert_swiglu_norms check: only experts {0, 1} selected
        hidden_flat = torch.randn(6, 16, dtype=torch.float32)
        topk_idx = torch.tensor([[0, 1], [1, 0], [0, 1], [1, 0], [0, 1], [1, 0]], dtype=torch.long)

        call_counts = [0] * sub_cfg.num_experts
        handles = []
        for e_id, exp_mod in enumerate(mlp0.experts):
            def _make_counter(idx: int):
                def _hook(_m, _i, _o):
                    call_counts[idx] += 1
                return _hook
            handles.append(exp_mod.register_forward_hook(_make_counter(e_id)))
        try:
            computed_norms = ChapSaliencyProfiler._compute_active_expert_swiglu_norms(
                mlp0, hidden_flat, topk_idx
            )
        finally:
            for h in handles:
                h.remove()

        # Unselected experts {2..7} must NEVER be called
        self.assertEqual(call_counts[0], 1)
        self.assertEqual(call_counts[1], 1)
        self.assertEqual(call_counts[2:], [0, 0, 0, 0, 0, 0])

        # Exact numerical match against manual SwiGLU L2 norm
        expected_norms = torch.zeros_like(computed_norms)
        with torch.no_grad():
            for t in range(hidden_flat.shape[0]):
                for k in range(topk_idx.shape[1]):
                    e = int(topk_idx[t, k].item())
                    exp = mlp0.experts[e]
                    x_t = hidden_flat[t : t + 1]
                    y_t = exp.down_proj(F.silu(exp.gate_proj(x_t)) * exp.up_proj(x_t))
                    expected_norms[t, k] = y_t.float().norm(dim=-1).squeeze(0)
        self.assertTrue(torch.allclose(computed_norms, expected_norms, atol=1e-5))

        # Contrast exact_swiglu vs weight_frobenius on SyntheticQwen36MoE:
        # Expert 0 has small down_proj Frobenius norm (0.5x) but huge gate/up activation (20x).
        # Expert 1 has huge down_proj Frobenius norm (4.0x) but near-zero gate_proj activation (0.01x).
        with torch.no_grad():
            model.embed_tokens.weight.zero_()
            model.embed_tokens.weight[5:15, :] = 1.0
            for layer in model.layers:
                g = layer["mlp"].gate
                g.weight.zero_()
                g.weight[0, :] = 2.0
                g.weight[1, :] = 2.0  # Equal router logits for experts 0 and 1
                for e_id, exp in enumerate(layer["mlp"].experts):
                    exp.gate_proj.weight.fill_(0.25)
                    exp.up_proj.weight.fill_(0.25)
                    exp.down_proj.weight.fill_(0.25)
                layer["mlp"].experts[0].gate_proj.weight.fill_(4.0)
                layer["mlp"].experts[0].up_proj.weight.fill_(4.0)
                layer["mlp"].experts[0].down_proj.weight.fill_(0.1)
                layer["mlp"].experts[1].gate_proj.weight.fill_(0.01)
                layer["mlp"].experts[1].up_proj.weight.fill_(0.01)
                layer["mlp"].experts[1].down_proj.weight.fill_(2.0)

        substrate = CorticalSubstrate(model, sub_cfg)
        batch = [torch.arange(5, 13, dtype=torch.long).reshape(2, 4)]

        prof_exact = ChapSaliencyProfiler(sub_cfg, ChapSurgeryConfig(activation_norm_mode="exact_swiglu"))
        prof_exact.accumulate_split(substrate, batch, "reason")
        self.assertEqual(len(substrate._hook_handles), 0)
        self.assertIn(0, substrate.latest_router_logits)

        prof_frob = ChapSaliencyProfiler(sub_cfg, ChapSurgeryConfig(activation_norm_mode="weight_frobenius"))
        prof_frob.accumulate_split(substrate, batch, "reason")
        self.assertEqual(len(substrate._hook_handles), 0)

        # exact_swiglu ranks expert 0 >> expert 1 (input-conditioned SwiGLU output energy)
        self.assertGreater(float(prof_exact.sal_reason[0, 0].item()), float(prof_exact.sal_reason[0, 1].item()) * 10.0)
        # weight_frobenius ranks expert 1 >> expert 0 (static down_proj Frobenius norm only)
        self.assertGreater(float(prof_frob.sal_reason[0, 1].item()), float(prof_frob.sal_reason[0, 0].item()) * 10.0)
        # Unselected experts {2..7} must accumulate exactly 0 saliency and 0 hits
        self.assertTrue(torch.equal(prof_exact.sal_reason[0, 2:], torch.zeros(6, dtype=torch.float64)))
        self.assertTrue(torch.equal(prof_exact.hit_counts["reason"][0, 2:], torch.zeros(6, dtype=torch.float64)))

        # --- Part B: Real HF Qwen3_5MoeForCausalLM (3D fused Qwen3_5MoeExperts) exact SwiGLU norms ---
        torch.manual_seed(2027)
        hf_cfg = Qwen3_5MoeTextConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=48,
            moe_intermediate_size=12,
            shared_expert_intermediate_size=12,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            linear_num_key_heads=2,
            linear_num_value_heads=2,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            num_experts=6,
            num_experts_per_tok=2,
            full_attention_interval=2,
            layer_types=["linear_attention", "full_attention"],
            tie_word_embeddings=False,
        )
        hf_model = Qwen3_5MoeForCausalLM(hf_cfg).eval()
        hf_sub_cfg = SubstrateConfig(
            hf_repo_id="local/tiny-qwen35-swiglu",
            num_hidden_layers=2,
            hidden_size=32,
            num_experts=6,
            num_experts_per_tok=2,
            moe_intermediate_size=12,
            shared_expert_intermediate_size=12,
            vocab_size=64,
        )
        hf_mlp0 = hf_model.model.layers[0].mlp
        hf_hidden = torch.randn(5, 32, dtype=torch.float32)
        hf_topk = torch.tensor([[0, 3], [2, 5], [0, 2], [3, 5], [2, 3]], dtype=torch.long)

        hf_norms = ChapSaliencyProfiler._compute_active_expert_swiglu_norms(hf_mlp0, hf_hidden, hf_topk)
        hf_expected = torch.zeros_like(hf_norms)
        with torch.no_grad():
            for t in range(hf_hidden.shape[0]):
                for k in range(hf_topk.shape[1]):
                    e = int(hf_topk[t, k].item())
                    gu = F.linear(hf_hidden[t : t + 1], hf_mlp0.experts.gate_up_proj[e])
                    gate_v, up_v = gu.chunk(2, dim=-1)
                    mid = hf_mlp0.experts.act_fn(gate_v) * up_v
                    y_t = F.linear(mid, hf_mlp0.experts.down_proj[e])
                    hf_expected[t, k] = y_t.float().norm(dim=-1).squeeze(0)
        self.assertTrue(torch.allclose(hf_norms, hf_expected, atol=1e-5))

        hf_sub = CorticalSubstrate(hf_model, hf_sub_cfg)
        hf_batch = [torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.long)]
        hf_prof_exact = ChapSaliencyProfiler(hf_sub_cfg, ChapSurgeryConfig(activation_norm_mode="exact_swiglu"))
        hf_prof_exact.accumulate_split(hf_sub, hf_batch, "reason")
        self.assertEqual(len(hf_sub._hook_handles), 0)
        self.assertGreater(float(hf_prof_exact.sal_reason.sum().item()), 0.0)
        self.assertEqual(float(hf_prof_exact.hit_counts["reason"][0].sum().item()), 8.0 * 2.0)

        hf_prof_frob = ChapSaliencyProfiler(hf_sub_cfg, ChapSurgeryConfig(activation_norm_mode="weight_frobenius"))
        hf_prof_frob.accumulate_split(hf_sub, hf_batch, "reason")
        self.assertGreater(float(hf_prof_frob.sal_reason.sum().item()), 0.0)
        self.assertFalse(torch.allclose(hf_prof_exact.sal_reason, hf_prof_frob.sal_reason))

        # --- Part C: FP8 3D fused experts with blockwise scale_inv dequantization ---
        class _Fp8FusedExperts(nn.Module):
            def __init__(self, gu_fp8: torch.Tensor, gu_scale: torch.Tensor, d_fp8: torch.Tensor, d_scale: torch.Tensor):
                super().__init__()
                self.act_fn = F.silu
                self.register_buffer("gate_up_proj", gu_fp8)
                self.register_buffer("gate_up_proj_scale_inv", gu_scale)
                self.register_buffer("down_proj", d_fp8)
                self.register_buffer("down_proj_scale_inv", d_scale)

        class _MockFp8MoeBlock(nn.Module):
            def __init__(self, experts: nn.Module):
                super().__init__()
                self.experts = experts

        torch.manual_seed(2027)
        # Non-square dims: E=4, H=16, I=8 -> gate_up_proj [4, 16, 16], down_proj [4, 16, 8]
        gu_fp8 = torch.randn(4, 16, 16).clamp(-2.0, 2.0).to(torch.float8_e4m3fn)
        gu_scale = torch.tensor([0.5, 1.25, 2.0, 0.75], dtype=torch.float32).view(4, 1, 1).expand(4, 2, 2).clone()
        gu_scale[:, 0, 1] *= 1.5
        d_fp8 = torch.randn(4, 16, 8).clamp(-2.0, 2.0).to(torch.float8_e4m3fn)
        d_scale = torch.tensor([1.0, 0.5, 1.5, 2.5], dtype=torch.float32).view(4, 1, 1).expand(4, 2, 2).clone()
        d_scale[:, 1, 0] *= 0.8

        fp8_block = _MockFp8MoeBlock(_Fp8FusedExperts(gu_fp8, gu_scale, d_fp8, d_scale))
        x_fp8 = torch.randn(4, 16, dtype=torch.float32)
        idx_fp8 = torch.tensor([[0, 2], [1, 3], [2, 0], [3, 1]], dtype=torch.long)

        fp8_norms = ChapSaliencyProfiler._compute_active_expert_swiglu_norms(fp8_block, x_fp8, idx_fp8)
        fp8_expected = torch.zeros_like(fp8_norms)
        with torch.no_grad():
            for t in range(x_fp8.shape[0]):
                for k in range(idx_fp8.shape[1]):
                    e = int(idx_fp8[t, k].item())
                    gu_deq = gu_fp8[e].float() * gu_scale[e].repeat_interleave(8, dim=0).repeat_interleave(8, dim=1)
                    d_deq = d_fp8[e].float() * d_scale[e].repeat_interleave(8, dim=0).repeat_interleave(4, dim=1)
                    g_v, u_v = F.linear(x_fp8[t : t + 1], gu_deq).chunk(2, dim=-1)
                    y_v = F.linear(F.silu(g_v) * u_v, d_deq)
                    fp8_expected[t, k] = y_v.float().norm(dim=-1).squeeze(0)
        self.assertTrue(torch.allclose(fp8_norms, fp8_expected, atol=1e-4))

    def test_v032_reap_active_token_averaging_topk_renorm_and_dead_experts(self):
        from armstrong.config import ChapSurgeryConfig

        torch.manual_seed(2027)
        sub_cfg = SubstrateConfig(
            num_hidden_layers=1,
            hidden_size=16,
            num_experts=8,
            num_experts_per_tok=2,
            moe_intermediate_size=8,
            shared_expert_intermediate_size=8,
            vocab_size=64,
        )
        model = SyntheticQwen36MoE(sub_cfg).eval()

        with torch.no_grad():
            model.embed_tokens.weight.zero_()
            # Tokens 1..10 -> frequent group routing to experts (0, 1)
            model.embed_tokens.weight[1:11, 0:8] = 1.0
            # Token 11 -> rare single token routing to experts (2, 3)
            model.embed_tokens.weight[11, 8:16] = 1.0
            # Experts {4, 5, 6, 7} remain 0-hit dead experts

            # Make every expert identical so SwiGLU activation norm is identical for frequent vs rare tokens
            mlp = model.layers[0]["mlp"]
            for exp in mlp.experts:
                exp.gate_proj.weight.fill_(0.2)
                exp.up_proj.weight.fill_(0.2)
                exp.down_proj.weight.fill_(0.2)

            # Set unequal top-2 logits so raw top-2 softmax mass is strictly < 1.0
            # With input [1..1, 0..0], dot product with weight row is 8 * val:
            # e0: 8*0.30 = 2.4, e1: 8*0.15 = 1.2, others: 0.0
            mlp.gate.weight.zero_()
            mlp.gate.weight[0, 0:8] = 0.30
            mlp.gate.weight[1, 0:8] = 0.15
            mlp.gate.weight[2, 8:16] = 0.30
            mlp.gate.weight[3, 8:16] = 0.15

        substrate = CorticalSubstrate(model, sub_cfg)
        reason_batch = [torch.arange(1, 12, dtype=torch.long).unsqueeze(0)]  # 11 tokens: 10 freq + 1 rare

        # 1. REAP active-token averaging + top-k gate renormalization + smoothing=1.0
        chap_reap = ChapSurgeryConfig(
            activation_norm_mode="exact_swiglu",
            renormalize_topk_gates=True,
            average_over_active_tokens=True,
            active_count_smoothing=1.0,
            outlier_expert_lock_ratio=0.0,
            min_active_experts_per_layer=2,
        )
        prof_reap = ChapSaliencyProfiler(sub_cfg, chap_reap)
        prof_reap.accumulate_split(substrate, reason_batch, "reason")

        self.assertEqual(float(prof_reap.hit_counts["reason"][0, 0].item()), 10.0)
        self.assertEqual(float(prof_reap.hit_counts["reason"][0, 1].item()), 10.0)
        self.assertEqual(float(prof_reap.hit_counts["reason"][0, 2].item()), 1.0)
        self.assertEqual(float(prof_reap.hit_counts["reason"][0, 3].item()), 1.0)
        for dead_e in (4, 5, 6, 7):
            self.assertEqual(float(prof_reap.hit_counts["reason"][0, dead_e].item()), 0.0)
            self.assertEqual(float(prof_reap.sal_reason[0, dead_e].item()), 0.0)

        mask_reap = prof_reap.build_brodmann_mask()
        # 0-hit dead experts must score strictly 0.0 (no NaN, no divide-by-zero)
        for dead_e in (4, 5, 6, 7):
            self.assertEqual(mask_reap.layers[0].chap_scores[dead_e], 0.0)

        # 2. Verify top-k renormalization boosts saliency by exact factor 1 / (p_top1 + p_top2)
        chap_no_renorm = ChapSurgeryConfig(
            activation_norm_mode="exact_swiglu",
            renormalize_topk_gates=False,
            average_over_active_tokens=True,
            active_count_smoothing=1.0,
            outlier_expert_lock_ratio=0.0,
            min_active_experts_per_layer=2,
        )
        prof_no_renorm = ChapSaliencyProfiler(sub_cfg, chap_no_renorm)
        prof_no_renorm.accumulate_split(substrate, reason_batch, "reason")

        # Compute exact raw top-2 softmax mass from the actual post-RMSNorm router logits for tokens 0..9
        actual_logits = substrate.latest_router_logits[0].reshape(-1, sub_cfg.num_experts)[:10].double()
        actual_probs = torch.softmax(actual_logits, dim=-1)
        topk_mass = float((actual_probs[:, 0] + actual_probs[:, 1]).mean().item())
        self.assertLess(topk_mass, 0.90)
        self.assertAlmostEqual(
            float(prof_reap.sal_reason[0, 0].item()) / float(prof_no_renorm.sal_reason[0, 0].item()),
            1.0 / topk_mass,
            places=5,
        )

        # 3. Verify active-token averaging preserves rare expert score vs global token averaging
        chap_global = ChapSurgeryConfig(
            activation_norm_mode="exact_swiglu",
            renormalize_topk_gates=True,
            average_over_active_tokens=False,
            active_count_smoothing=1.0,
            outlier_expert_lock_ratio=0.0,
            min_active_experts_per_layer=2,
        )
        prof_global = ChapSaliencyProfiler(sub_cfg, chap_global)
        prof_global.accumulate_split(substrate, reason_batch, "reason")
        mask_global = prof_global.build_brodmann_mask()

        # Rare expert 2 has 1 hit out of 11 total tokens:
        # active avg divides by (1 + 1) = 2, global avg divides by 11 -> exact 5.5x ratio
        self.assertAlmostEqual(
            mask_reap.layers[0].chap_scores[2] / mask_global.layers[0].chap_scores[2],
            11.0 / 2.0,
            places=5,
        )

        # 4. Verify Bayesian active_count_smoothing damps low-hit experts while dead experts stay 0.0
        chap_smooth_zero = ChapSurgeryConfig(
            activation_norm_mode="exact_swiglu",
            renormalize_topk_gates=True,
            average_over_active_tokens=True,
            active_count_smoothing=0.0,
            outlier_expert_lock_ratio=0.0,
            min_active_experts_per_layer=2,
        )
        chap_smooth_high = ChapSurgeryConfig(
            activation_norm_mode="exact_swiglu",
            renormalize_topk_gates=True,
            average_over_active_tokens=True,
            active_count_smoothing=4.0,
            outlier_expert_lock_ratio=0.0,
            min_active_experts_per_layer=2,
        )
        prof_reap.chap_cfg = chap_smooth_zero
        mask_s0 = prof_reap.build_brodmann_mask()
        prof_reap.chap_cfg = chap_smooth_high
        mask_s4 = prof_reap.build_brodmann_mask()

        # Expert 2 has 1 hit: smoothing=0 -> sal/1, smoothing=4 -> sal/5 (exact 5.0x damping)
        self.assertAlmostEqual(mask_s0.layers[0].chap_scores[2] / mask_s4.layers[0].chap_scores[2], 5.0, places=5)
        for dead_e in (4, 5, 6, 7):
            self.assertEqual(mask_s0.layers[0].chap_scores[dead_e], 0.0)
            self.assertEqual(mask_s4.layers[0].chap_scores[dead_e], 0.0)

    def test_v032_outlier_expert_locking_and_json_compat(self):
        import json
        import tempfile
        from armstrong.config import ChapSurgeryConfig
        from armstrong.cortex.chap_surgery import BrodmannLaminarMask

        # 1. Verify ArmstrongConfig.from_yaml Wave 1 defaults, alias, and validation
        repo_root = Path(__file__).resolve().parents[1]
        cfg_yaml = ArmstrongConfig.from_yaml(repo_root / "configs" / "armstrong_5090.yaml")
        self.assertEqual(cfg_yaml.chap.activation_norm_mode, "exact_swiglu")
        self.assertTrue(cfg_yaml.chap.renormalize_topk_gates)
        self.assertTrue(cfg_yaml.chap.average_over_active_tokens)
        self.assertAlmostEqual(cfg_yaml.chap.active_count_smoothing, 1.0)
        self.assertAlmostEqual(cfg_yaml.chap.outlier_expert_lock_ratio, 0.02)
        self.assertAlmostEqual(cfg_yaml.chap.super_expert_lock_ratio, cfg_yaml.chap.super_expert_top_quantile)

        with tempfile.TemporaryDirectory() as td:
            bad_yaml = Path(td) / "bad.yaml"
            bad_yaml.write_text("chap_surgery:\n  activation_norm_mode: invalid_mode\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                ArmstrongConfig.from_yaml(bad_yaml)

        # 2. Construct a SyntheticQwen36MoE where rare Outlier-Expert #29 has:
        #    - strongly NEGATIVE contrastive CHAP score (heavy trivia/arith activation)
        #    - low mean r_mean (so it is NOT in super_experts)
        #    - an extreme rare p99 activation spike on D_reason
        torch.manual_seed(2027)
        sub_cfg = SubstrateConfig(
            num_hidden_layers=1,
            hidden_size=32,
            num_experts=32,
            num_experts_per_tok=4,
            moe_intermediate_size=16,
            shared_expert_intermediate_size=16,
            vocab_size=128,
        )
        chap_cfg = ChapSurgeryConfig(
            use_contrastive_chap=True,
            lambda_trivia=1.15,
            lambda_arith=1.25,
            activation_norm_mode="exact_swiglu",
            renormalize_topk_gates=True,
            average_over_active_tokens=True,
            active_count_smoothing=1.0,
            super_expert_top_quantile=0.05,  # n_super = round(32*0.05) = 2
            outlier_expert_lock_ratio=0.02,  # max_outliers = max(1, round(32*0.02)) = 1
            min_active_experts_per_layer=8,
            sensory_retention=0.25,          # k_keep = 8
            associative_retention=0.25,
            prefrontal_retention=0.25,
        )
        model = SyntheticQwen36MoE(sub_cfg).eval()
        mlp = model.layers[0]["mlp"]

        with torch.no_grad():
            model.embed_tokens.weight.zero_()
            # Normal reasoning tokens (10..29): dim 0..15 = 1.0 -> route to experts 0..7
            model.embed_tokens.weight[10:30, 0:16] = 1.0
            # Rare outlier spike token (30): dim 0..15 = 0.0, dim 16..23 = 6.0 -> hits expert 29 with huge norm
            model.embed_tokens.weight[30, 16:24] = 6.0
            # Low-amplitude reason tokens (31..45) that also hit expert 29 weakly so its r_mean stays below super_ids
            model.embed_tokens.weight[31:46, 16:24] = 0.25
            # Trivia tokens (60..79): dim 24..31 = 2.0 -> route strongly to expert 29 + experts 12..15
            model.embed_tokens.weight[60:80, 24:32] = 2.0

            for exp in mlp.experts:
                exp.gate_proj.weight.fill_(0.12)
                exp.up_proj.weight.fill_(0.12)
                exp.down_proj.weight.fill_(0.12)

            # Give reasoning experts 0..7 solid steady output energy
            for e in range(8):
                mlp.experts[e].gate_proj.weight.fill_(0.45)
                mlp.experts[e].up_proj.weight.fill_(0.45)
                mlp.experts[e].down_proj.weight.fill_(0.45)

            # Expert 29: fires weakly on small inputs (0.25), spikes massively on outlier dim 16..23 (6.0),
            # and also fires strongly on trivia dim 24..31 (2.0) -> negative contrastive CHAP!
            mlp.experts[29].gate_proj.weight.zero_()
            mlp.experts[29].up_proj.weight.zero_()
            mlp.experts[29].gate_proj.weight[:, 16:24] = 0.8
            mlp.experts[29].up_proj.weight[:, 16:24] = 0.8
            mlp.experts[29].gate_proj.weight[:, 24:32] = 1.8
            mlp.experts[29].up_proj.weight[:, 24:32] = 1.8
            mlp.experts[29].down_proj.weight.fill_(0.6)

            mlp.gate.weight.zero_()
            # Normal reasoning tokens select experts 0, 1, 2, 3 (top-4)
            mlp.gate.weight[0:4, 0:16] = 2.5
            mlp.gate.weight[4:8, 0:16] = 1.0
            # Tokens 30..45 select experts (0, 1, 2, 29) with smaller logit on 29 so its gate weight is modest
            mlp.gate.weight[0:3, 16:24] = 2.2
            mlp.gate.weight[29, 16:24] = 1.6
            # Trivia tokens select experts (29, 12, 13, 14) with highest logit on 29
            mlp.gate.weight[29, 24:32] = 3.5
            mlp.gate.weight[12:15, 24:32] = 2.0

        substrate = CorticalSubstrate(model, sub_cfg)
        profiler = ChapSaliencyProfiler(sub_cfg, chap_cfg)
        reason_ids = torch.cat([torch.arange(10, 30), torch.tensor([30]), torch.arange(31, 46)]).unsqueeze(0)
        trivia_ids = torch.arange(60, 80, dtype=torch.long).unsqueeze(0)
        arith_ids = torch.arange(10, 18, dtype=torch.long).unsqueeze(0)

        profiler.accumulate_split(substrate, [reason_ids], "reason")
        profiler.accumulate_split(substrate, [trivia_ids], "trivia")
        profiler.accumulate_split(substrate, [arith_ids], "arith")

        mask = profiler.build_brodmann_mask()
        spec = mask.layers[0]

        # Expert 29 must have negative CHAP score, NOT be a super expert, YET be locked into active & outlier experts
        self.assertLess(spec.chap_scores[29], 0.0)
        self.assertNotIn(29, spec.super_experts)
        self.assertIn(29, spec.outlier_experts)
        self.assertIn(29, spec.active_experts)
        self.assertEqual(len(spec.active_experts), 8)  # Strictly honors k_keep budget
        self.assertNotIn(29, spec.ghost_fact_experts)
        self.assertNotIn(29, spec.ghost_calc_experts)
        self.assertNotIn(29, spec.ghost_dormant_experts)
        self.assertEqual(mask.summary()["locked_outlier_experts"], float(len(spec.outlier_experts)))

        # Disabling outlier locking must prune expert 29 (confirming outlier lock specifically saved it)
        profiler.chap_cfg = ChapSurgeryConfig(
            use_contrastive_chap=True,
            lambda_trivia=1.15,
            lambda_arith=1.25,
            activation_norm_mode="exact_swiglu",
            renormalize_topk_gates=True,
            average_over_active_tokens=True,
            active_count_smoothing=1.0,
            super_expert_top_quantile=0.05,
            outlier_expert_lock_ratio=0.0,
            min_active_experts_per_layer=8,
            sensory_retention=0.25,
            associative_retention=0.25,
            prefrontal_retention=0.25,
        )
        mask_no_lock = profiler.build_brodmann_mask()
        self.assertEqual(mask_no_lock.layers[0].outlier_experts, [])
        self.assertNotIn(29, mask_no_lock.layers[0].active_experts)

        # Verify bounded reservoir handles > 512 hits without growing beyond reservoir_capacity
        profiler._update_reason_reservoir(0, 0, torch.linspace(1.0, 600.0, steps=600, dtype=torch.float64))
        self.assertGreater(int(profiler._reason_reservoir_counts[0, 0].item()), profiler.reservoir_capacity)
        self.assertEqual(profiler._reason_reservoir.shape[-1], 512)
        self.assertTrue(torch.isfinite(profiler._compute_layer_reason_spike_norms(0)).all())

        # 3. save_json / load_json round-trip + legacy JSON compatibility (missing "outlier_experts" -> [])
        with tempfile.TemporaryDirectory() as td:
            mask_path = Path(td) / "mask_v032.json"
            mask.save_json(mask_path)

            raw_payload = json.loads(mask_path.read_text(encoding="utf-8"))
            self.assertIn("outlier_experts", raw_payload["layers"]["0"])
            self.assertEqual(raw_payload["layers"]["0"]["outlier_experts"], spec.outlier_experts)

            reloaded = BrodmannLaminarMask.load_json(mask_path)
            self.assertEqual(reloaded.layers[0].outlier_experts, spec.outlier_experts)
            self.assertEqual(reloaded.layers[0].active_experts, spec.active_experts)
            self.assertEqual(reloaded.summary()["locked_outlier_experts"], mask.summary()["locked_outlier_experts"])

            # Strip "outlier_experts" to simulate a pre-v0.3.2 mask JSON
            for layer_dict in raw_payload["layers"].values():
                layer_dict.pop("outlier_experts", None)
            legacy_path = Path(td) / "legacy_mask.json"
            legacy_path.write_text(json.dumps(raw_payload, indent=2), encoding="utf-8")

            legacy_loaded = BrodmannLaminarMask.load_json(legacy_path)
            self.assertEqual(legacy_loaded.layers[0].outlier_experts, [])
            self.assertEqual(legacy_loaded.summary()["locked_outlier_experts"], 0.0)




    def test_v035_auto_compile_skills_orchestrator_live_decoder_and_rejections(self):
        from armstrong.cerebellum.mcp_hot_registry import McpHotToolRegistry
        from armstrong.cerebellum.skill_compiler import CerebellarSkillCompiler, VerifiedToolStep
        from armstrong.runtime.live_decoder import ArmstrongLiveDecoder

        # --- Part A: Compiler rejections (< 4 steps, error steps, forbidden AST, forged output) never mutate registry ---
        reg = McpHotToolRegistry()
        compiler = CerebellarSkillCompiler(reg, fuzz_trials=40)
        baseline_tools = set(reg.list_tools())

        short_steps = [
            VerifiedToolStep("sympy_calc", {"expression": f"2*{i}+5"}, str(2 * i + 5), python_expr=f"2*{i}+5")
            for i in (1, 2, 3)
        ]
        rec_short = compiler.compile_from_verified_trace(short_steps, min_steps=4)
        self.assertFalse(rec_short.accepted)
        self.assertIn("Insufficient verified steps", rec_short.reason)
        self.assertEqual(set(reg.list_tools()), baseline_tools)

        err_steps = short_steps + [
            VerifiedToolStep("sympy_calc", {"expression": "2*4+5"}, "TOOL_ERROR (sympy_calc): boom", python_expr="2*4+5")
        ]
        rec_err = compiler.compile_from_verified_trace(err_steps, min_steps=4)
        self.assertFalse(rec_err.accepted)
        self.assertEqual(set(reg.list_tools()), baseline_tools)

        valid_four = short_steps + [
            VerifiedToolStep("sympy_calc", {"expression": "2*4+5"}, "13", python_expr="2*4+5")
        ]
        rec_ast_src = compiler.compile_from_verified_trace(
            valid_four,
            tool_name="evil_import_skill",
            python_fn_source="def evil_import_skill(x):\n    import os\n    return x\n",
        )
        self.assertFalse(rec_ast_src.accepted)
        self.assertEqual(set(reg.list_tools()), baseline_tools)

        bad_expr_steps = [
            VerifiedToolStep("sympy_calc", {"expression": "__import__('os').system('echo pwn')"}, "0", python_expr="__import__('os').system('echo pwn')")
            for _ in range(4)
        ]
        rec_ast_expr = compiler.compile_from_verified_trace(bad_expr_steps, min_steps=4)
        self.assertFalse(rec_ast_expr.accepted)
        self.assertEqual(set(reg.list_tools()), baseline_tools)

        forged_steps = [
            VerifiedToolStep("sympy_calc", {"expression": "2*1+5"}, "999", python_expr="2*1+5"),
            VerifiedToolStep("sympy_calc", {"expression": "2*2+5"}, "9", python_expr="2*2+5"),
            VerifiedToolStep("sympy_calc", {"expression": "2*3+5"}, "11", python_expr="2*3+5"),
            VerifiedToolStep("sympy_calc", {"expression": "2*4+5"}, "13", python_expr="2*4+5"),
        ]
        rec_forged = compiler.compile_from_verified_trace(forged_steps, min_steps=4)
        self.assertFalse(rec_forged.accepted)
        self.assertEqual(set(reg.list_tools()), baseline_tools)

        # Cross-module seam check: mixed trace with verified python_sandbox statement + 4 sympy_calc steps compiles cleanly
        mixed_steps = valid_four + [
            {"tool_name": "python_sandbox", "kwargs": {"code": "print(42)"}, "output": "42", "python_expr": None}
        ]
        rec_mixed = compiler.compile_from_verified_trace(mixed_steps, min_steps=4)
        self.assertTrue(rec_mixed.accepted, msg=rec_mixed.reason)
        self.assertEqual(rec_mixed.fuzz_trials_run, 40)
        self.assertEqual(reg.call(rec_mixed.tool_name, x=10), 25)

    def test_chap_grouped_mm_cpu_algorithmic_parity(self):
        from transformers import Qwen3_5MoeForCausalLM, Qwen3_5MoeTextConfig

        for dtype, atol in ((torch.float32, 1e-4), (torch.bfloat16, 1e-1)):
            with self.subTest(dtype=str(dtype)):
                torch.manual_seed(2027)
                hf_cfg = Qwen3_5MoeTextConfig(
                    vocab_size=64,
                    hidden_size=32,
                    intermediate_size=48,
                    moe_intermediate_size=16,
                    shared_expert_intermediate_size=16,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    head_dim=8,
                    linear_num_key_heads=2,
                    linear_num_value_heads=2,
                    linear_key_head_dim=8,
                    linear_value_head_dim=8,
                    num_experts=6,
                    num_experts_per_tok=2,
                    full_attention_interval=2,
                    layer_types=["linear_attention", "full_attention"],
                    tie_word_embeddings=False,
                )
                hf_model = Qwen3_5MoeForCausalLM(hf_cfg).to(dtype=dtype).eval()
                sub_cfg = SubstrateConfig(
                    hf_repo_id="local/tiny-qwen35-grouped-mm",
                    num_hidden_layers=2,
                    hidden_size=32,
                    num_experts=6,
                    num_experts_per_tok=2,
                    moe_intermediate_size=16,
                    shared_expert_intermediate_size=16,
                    vocab_size=64,
                )
                substrate = CorticalSubstrate(hf_model, sub_cfg)

                # Verify 16-byte alignment gate on aligned vs unaligned fused weights
                mlp0 = substrate.discover_moe_blocks()[0][1]
                gu_w, gu_s = ChapSaliencyProfiler._extract_3d_proj_and_scale(
                    mlp0.experts, "gate_up_proj", ("gate_up_proj_scale_inv", "weight_scale_inv", "scale")
                )
                d_w, d_s = ChapSaliencyProfiler._extract_3d_proj_and_scale(
                    mlp0.experts, "down_proj", ("down_proj_scale_inv", "weight_scale_inv", "scale")
                )
                self.assertTrue(
                    ChapSaliencyProfiler._can_use_grouped_mm_3d(
                        gu_w, gu_s, d_w, d_s, dtype, 32, force_grouped_mm=True
                    )
                )
                unaligned_gu = torch.randn(6, 24, 32, dtype=torch.bfloat16)
                unaligned_d = torch.randn(6, 32, 12, dtype=torch.bfloat16)
                self.assertFalse(
                    ChapSaliencyProfiler._can_use_grouped_mm_3d(
                        unaligned_gu, None, unaligned_d, None, torch.bfloat16, 32, force_grouped_mm=True
                    )
                )

                # Direct SwiGLU norm helper parity (grouped_mm vs reference loop)
                h_sample = torch.randn(5, 32, dtype=dtype)
                idx_sample = torch.tensor([[0, 2], [1, 3], [0, 4], [5, 1], [2, 5]], dtype=torch.long)
                pad_tok = torch.tensor([False, False, True, False, True], dtype=torch.bool)
                norms_gmm, meta = ChapSaliencyProfiler._compute_active_expert_swiglu_norms_grouped_mm(
                    mlp0, h_sample, idx_sample, is_pad_tok=pad_tok
                )
                norms_ref = ChapSaliencyProfiler._compute_active_expert_swiglu_norms(
                    mlp0, h_sample, idx_sample, is_pad_tok=pad_tok, force_grouped_mm=False
                )
                self.assertEqual(int(meta["offs"][-1].item()), 10)
                self.assertTrue(
                    torch.allclose(norms_gmm, norms_ref, atol=atol, rtol=1e-2 if dtype == torch.bfloat16 else 1e-4)
                )

                splits = {
                    "reason": [torch.tensor([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]], dtype=torch.long)],
                    "trivia": [torch.tensor([[11, 12, 13, 14, 15], [16, 17, 18, 19, 20]], dtype=torch.long)],
                    "arith": [torch.tensor([[21, 22, 23, 24, 25], [26, 27, 28, 29, 30]], dtype=torch.long)],
                }
                padded_masks = [
                    torch.tensor([[0.25, 0.25, 1.0, 1.0, 0.0], [0.25, 1.0, 1.0, 0.0, 0.0]], dtype=torch.float32)
                ]

                for use_pad in (False, True):
                    prof_ref = ChapSaliencyProfiler(sub_cfg, ArmstrongConfig().chap, force_vectorized=False)
                    prof_vec = ChapSaliencyProfiler(sub_cfg, ArmstrongConfig().chap, force_vectorized=True)
                    prof_ref.chap_cfg.min_active_experts_per_layer = 2
                    prof_vec.chap_cfg.min_active_experts_per_layer = 2
                    t_masks = padded_masks if use_pad else None
                    for sp in ("reason", "trivia", "arith"):
                        prof_ref.accumulate_split(substrate, splits[sp], sp, token_masks=t_masks)
                        prof_vec.accumulate_split(substrate, splits[sp], sp, token_masks=t_masks)

                    self.assertTrue(torch.allclose(prof_vec.sal_reason, prof_ref.sal_reason, atol=atol, rtol=1e-2))
                    self.assertTrue(torch.allclose(prof_vec.sal_trivia, prof_ref.sal_trivia, atol=atol, rtol=1e-2))
                    self.assertTrue(torch.allclose(prof_vec.sal_arith, prof_ref.sal_arith, atol=atol, rtol=1e-2))
                    for sp in ("reason", "trivia", "arith"):
                        self.assertTrue(
                            torch.allclose(prof_vec.hit_counts[sp], prof_ref.hit_counts[sp], atol=1e-6)
                        )
                        self.assertAlmostEqual(prof_vec.counts[sp], prof_ref.counts[sp], places=5)

    @unittest.skipUnless(
        torch.cuda.is_available(),
        "Requires real CUDA BF16 GPU (H100/5090) for CUDA grouped_mm kernel parity",
    )
    def test_cuda_grouped_mm_kernel_parity(self):
        from transformers import Qwen3_5MoeForCausalLM, Qwen3_5MoeTextConfig

        torch.manual_seed(2027)
        hf_cfg = Qwen3_5MoeTextConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=48,
            moe_intermediate_size=16,
            shared_expert_intermediate_size=16,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            linear_num_key_heads=2,
            linear_num_value_heads=2,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            num_experts=6,
            num_experts_per_tok=2,
            full_attention_interval=2,
            layer_types=["linear_attention", "full_attention"],
            tie_word_embeddings=False,
        )
        hf_model = Qwen3_5MoeForCausalLM(hf_cfg).to(device="cuda", dtype=torch.bfloat16).eval()
        enabled = CorticalSubstrate._maybe_enable_grouped_mm_experts(hf_model)
        self.assertIsInstance(enabled, bool)

        sub_cfg = SubstrateConfig(
            hf_repo_id="local/tiny-qwen35-cuda-grouped-mm",
            num_hidden_layers=2,
            hidden_size=32,
            num_experts=6,
            num_experts_per_tok=2,
            moe_intermediate_size=16,
            shared_expert_intermediate_size=16,
            vocab_size=64,
        )
        substrate = CorticalSubstrate(hf_model, sub_cfg)
        batch = [torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.long, device="cuda")]
        prof_ref = ChapSaliencyProfiler(sub_cfg, ArmstrongConfig().chap, force_vectorized=False)
        prof_vec = ChapSaliencyProfiler(sub_cfg, ArmstrongConfig().chap, force_vectorized=True)
        prof_ref.accumulate_split(substrate, batch, "reason")
        prof_vec.accumulate_split(substrate, batch, "reason")
        self.assertTrue(torch.allclose(prof_vec.sal_reason, prof_ref.sal_reason, atol=1e-1, rtol=2e-2))
        self.assertTrue(torch.allclose(prof_vec.hit_counts["reason"], prof_ref.hit_counts["reason"], atol=1e-6))

    def test_gpu_vitter_reservoir_last_update_wins_and_quantiles(self):
        # 1. Forced duplicate slot collisions + non-finite + padded token filtering
        sub_cfg = SubstrateConfig(
            num_hidden_layers=2,
            hidden_size=32,
            num_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=16,
            shared_expert_intermediate_size=16,
            vocab_size=64,
        )
        cap = 4
        prof = ChapSaliencyProfiler(sub_cfg, ArmstrongConfig().chap, gpu_reservoir_capacity=cap)
        prof._ensure_gpu_reservoir(torch.device("cpu"))
        self.assertEqual(tuple(prof._gpu_reason_reservoir.shape), (2, 4, cap + 1))

        # Prefill expert 0 with [10, 20, 30, 40] (valid), skip NaN/Inf/pad
        init_idx = torch.tensor([[0, 0], [0, 0], [0, 0], [0, 1]], dtype=torch.long)
        init_norms = torch.tensor(
            [[10.0, float("nan")], [20.0, float("inf")], [30.0, 40.0], [999.0, float("-inf")]],
            dtype=torch.float64,
        )
        init_w = torch.tensor([1.0, 1.0, 1.0, 0.0], dtype=torch.float64)
        init_u = torch.zeros(init_idx.numel(), dtype=torch.float64)
        prof._update_gpu_reason_reservoir_layer(0, init_idx, init_norms, w_1d=init_w, precomputed_u=init_u)

        # Now force 4 more updates to expert 0 that ALL collide on slot 1 (except last on slot 2 -> then slot 1)
        col_idx = torch.tensor([[0, 0], [0, 0], [0, 0]], dtype=torch.long)
        col_norms = torch.tensor([[101.0, 202.0], [303.0, float("nan")], [404.0, 505.0]], dtype=torch.float64)
        col_w = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float64)
        # With seen=4, stream_idx for valid items = [4, 5, 6, 7, 8] -> denom = [5, 6, 7, 8, 9]
        # Force slot 1 for items 0,1,2,4 and slot 2 for item 3 (plus dummy u for NaN item)
        col_u = torch.tensor(
            [1.0 / 5.0 + 1e-6, 1.0 / 6.0 + 1e-6, 1.0 / 7.0 + 1e-6, 0.5, 2.0 / 8.0 + 1e-6, 1.0 / 9.0 + 1e-6],
            dtype=torch.float64,
        )
        prof._update_gpu_reason_reservoir_layer(0, col_idx, col_norms, w_1d=col_w, precomputed_u=col_u)
        prof._finalize_gpu_reservoir_to_cpu()

        # Sequential Vitter Algorithm R reference matching the exact same valid stream order
        ref_buf = [0.0] * cap
        ref_seen = 0
        ref_max = 0.0
        streams = [
            (init_idx, init_norms, init_w, init_u),
            (col_idx, col_norms, col_w, col_u),
        ]
        for idx_b, norm_b, w_b, u_b in streams:
            flat_e = idx_b.reshape(-1).tolist()
            flat_v = norm_b.reshape(-1).tolist()
            flat_w = w_b.unsqueeze(-1).expand_as(idx_b).reshape(-1).tolist()
            flat_u = u_b.tolist()
            for e_i, v_i, w_i, u_i in zip(flat_e, flat_v, flat_w, flat_u):
                if w_i <= 0.0 or not torch.isfinite(torch.tensor(v_i)).item() or e_i != 0:
                    continue
                ref_max = max(ref_max, v_i)
                if ref_seen < cap:
                    ref_buf[ref_seen] = v_i
                else:
                    slot = int(u_i * (ref_seen + 1))
                    if 0 <= slot < cap:
                        ref_buf[slot] = v_i
                ref_seen += 1

        got_buf = prof._finalized_gpu_reservoir[0, 0].tolist()
        self.assertEqual(int(prof._finalized_gpu_counts[0, 0].item()), ref_seen)
        self.assertEqual(got_buf, ref_buf)
        self.assertEqual(got_buf[1], 505.0)  # Last-update-wins winner on collided slot 1
        self.assertEqual(got_buf[2], 404.0)
        self.assertEqual(float(prof.reason_max_norm[0, 0].item()), ref_max)
        self.assertEqual(int(prof._finalized_gpu_counts[0, 1].item()), 0)
        self.assertEqual(float(prof.reason_max_norm[0, 1].item()), 0.0)

        # 2. Full R = 2048 capacity, RNG reproducibility, and p99 quantile accuracy over >5,000 samples
        gen_data = torch.Generator().manual_seed(2027)
        stream_vals = torch.rand(6000, generator=gen_data, dtype=torch.float64) * 100.0
        stream_idx = torch.zeros((6000, 1), dtype=torch.long)
        stream_norms = stream_vals.unsqueeze(-1)

        prof_a = ChapSaliencyProfiler(sub_cfg, ArmstrongConfig().chap)
        prof_b = ChapSaliencyProfiler(sub_cfg, ArmstrongConfig().chap)
        self.assertEqual(prof_a.gpu_reservoir_capacity, 2048)
        for p in (prof_a, prof_b):
            for start in range(0, 6000, 500):
                p._update_gpu_reason_reservoir_layer(
                    0, stream_idx[start : start + 500], stream_norms[start : start + 500]
                )
            p._finalize_gpu_reservoir_to_cpu()

        self.assertEqual(tuple(prof_a._gpu_reason_reservoir.shape), (2, 4, 2049))
        self.assertTrue(torch.equal(prof_a._finalized_gpu_reservoir, prof_b._finalized_gpu_reservoir))
        self.assertTrue(torch.equal(prof_a._finalized_gpu_counts, prof_b._finalized_gpu_counts))
        self.assertEqual(int(prof_a._finalized_gpu_counts[0, 0].item()), 6000)
        self.assertAlmostEqual(
            float(prof_a.reason_max_norm[0, 0].item()), float(stream_vals.max().item()), places=10
        )
        est_p99 = float(prof_a._compute_layer_reason_spike_norms(0)[0].item())
        true_p99 = float(torch.quantile(stream_vals, 0.99).item())
        self.assertAlmostEqual(est_p99, true_p99, delta=2.0)

    def test_chap_resumable_checkpoints_exact_equivalence(self):
        import tempfile

        cfg, substrate = _make_specialized_synthetic_substrate()
        splits = {
            "reason": [
                torch.arange(10 + i * 8, 18 + i * 8).reshape(1, 8) for i in range(4)
            ],
            "trivia": [
                torch.arange(100 + i * 8, 108 + i * 8).reshape(1, 8) for i in range(4)
            ],
            "arith": [
                torch.arange(200 + i * 8, 208 + i * 8).reshape(1, 8) for i in range(4)
            ],
        }

        prof_full = ChapSaliencyProfiler(cfg.substrate, cfg.chap, force_vectorized=True)
        fp = prof_full.compute_config_fingerprint(extra={"test": "resumable"})
        for sp in ("reason", "trivia", "arith"):
            prof_full.accumulate_split(substrate, splits[sp], sp)
        mask_full = prof_full.build_brodmann_mask()

        with tempfile.TemporaryDirectory() as td:
            ckpt_path = Path(td) / "chap_resume.pt"
            prof_part = ChapSaliencyProfiler(cfg.substrate, cfg.chap, force_vectorized=True)
            # Save checkpoint after batch 2 of `reason`
            prof_part.accumulate_split(
                substrate,
                splits["reason"][:2],
                "reason",
                checkpoint_path=ckpt_path,
                checkpoint_every_batches=2,
                completed_splits=[],
                config_fingerprint=fp,
            )
            self.assertTrue(ckpt_path.exists())

            prof_resumed = ChapSaliencyProfiler(cfg.substrate, cfg.chap, force_vectorized=True)
            with self.assertRaises(ValueError):
                prof_resumed.load_checkpoint(ckpt_path, expected_fingerprint="deadbeef_wrong_fp")

            meta = prof_resumed.load_checkpoint(ckpt_path, expected_fingerprint=fp)
            self.assertEqual(meta["split"], "reason")
            self.assertEqual(meta["next_batch_offset"], 2)
            self.assertEqual(meta["completed_splits"], [])
            self.assertEqual(meta["config_fingerprint"], fp)
            self.assertIsNotNone(prof_resumed._gpu_reservoir_rng)
            self.assertTrue(prof_resumed._gpu_reservoir_active)

            prof_resumed.accumulate_split(
                substrate,
                splits["reason"],
                "reason",
                start_batch=meta["next_batch_offset"],
            )
            for sp in ("trivia", "arith"):
                prof_resumed.accumulate_split(substrate, splits[sp], sp)
            mask_resumed = prof_resumed.build_brodmann_mask()

        self.assertTrue(torch.equal(prof_resumed.sal_reason, prof_full.sal_reason))
        self.assertTrue(torch.equal(prof_resumed.sal_trivia, prof_full.sal_trivia))
        self.assertTrue(torch.equal(prof_resumed.sal_arith, prof_full.sal_arith))
        self.assertTrue(torch.equal(prof_resumed.reason_max_norm, prof_full.reason_max_norm))
        self.assertEqual(prof_resumed.counts, prof_full.counts)
        for sp in ("reason", "trivia", "arith"):
            self.assertTrue(torch.equal(prof_resumed.hit_counts[sp], prof_full.hit_counts[sp]))
        self.assertTrue(torch.equal(prof_resumed._finalized_gpu_counts, prof_full._finalized_gpu_counts))
        self.assertTrue(
            torch.equal(prof_resumed._finalized_gpu_reservoir, prof_full._finalized_gpu_reservoir)
        )
        self.assertEqual(mask_resumed.summary(), mask_full.summary())
        for l_idx in range(cfg.substrate.num_hidden_layers):
            self.assertEqual(
                mask_resumed.layers[l_idx].active_experts,
                mask_full.layers[l_idx].active_experts,
            )
            self.assertEqual(
                mask_resumed.layers[l_idx].ghost_fact_experts,
                mask_full.layers[l_idx].ghost_fact_experts,
            )
            self.assertEqual(
                mask_resumed.layers[l_idx].ghost_calc_experts,
                mask_full.layers[l_idx].ghost_calc_experts,
            )


    def test_parallel_shard_packer_determinism_and_hf_dry_run(self):
        import json
        import subprocess
        import sys
        import tempfile
        from safetensors.torch import save_file

        repo_root = Path(__file__).resolve().parents[1]
        cfg, substrate = _make_specialized_synthetic_substrate()
        profiler = ChapSaliencyProfiler(cfg.substrate, cfg.chap)
        profiler.accumulate_split(substrate, [torch.arange(10, 42).reshape(2, 16)], "reason")
        profiler.accumulate_split(substrate, [torch.arange(100, 132).reshape(2, 16)], "trivia")
        profiler.accumulate_split(substrate, [torch.arange(200, 232).reshape(2, 16)], "arith")
        mask = profiler.build_brodmann_mask()
        packer = CheckpointSurgicalPacker(mask)

        full_sd = substrate.model.state_dict()
        full_sd["layers.5.mlp.experts.gate_up_proj.weight"] = torch.randn(32, 64, 64)
        full_sd["layers.5.mlp.experts.down_proj.weight_scale_inv"] = torch.randn(32, 1)
        full_sd["mtp.layers.0.mlp.gate.weight"] = torch.randn(32, 64)
        full_sd["visual.blocks.0.attn.qkv.weight"] = torch.randn(64, 64)

        keys = sorted(full_sd.keys())
        n_shards = 4
        chunks = [keys[i * len(keys) // n_shards : (i + 1) * len(keys) // n_shards] for i in range(n_shards)]

        with tempfile.TemporaryDirectory() as td:
            src_dir = Path(td) / "src4"
            out_w1 = Path(td) / "out_w1"
            out_w4 = Path(td) / "out_w4"
            out_cli = Path(td) / "out_cli"
            mask_path = Path(td) / "mask.json"
            src_dir.mkdir()
            mask.save_json(mask_path)

            weight_map = {}
            for i, ckeys in enumerate(chunks):
                sname = f"model-{i + 1:05d}-of-{n_shards:05d}.safetensors"
                save_file({k: full_sd[k] for k in ckeys}, str(src_dir / sname))
                for k in ckeys:
                    weight_map[k] = sname

            (src_dir / "model.safetensors.index.json").write_text(
                json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}),
                encoding="utf-8",
            )
            (src_dir / "config.json").write_text(
                json.dumps({"text_config": {"num_experts": 32, "num_experts_per_tok": 4}}),
                encoding="utf-8",
            )

            rep1 = packer.pack_directory(src_dir, out_w1, num_workers=1, show_progress=False)
            rep4 = packer.pack_directory(src_dir, out_w4, num_workers=4, show_progress=False)
            self.assertEqual(rep1["shards_packed"], 4)
            self.assertEqual(rep4["num_workers"], 4)
            self.assertEqual(rep1["params_excised"], rep4["params_excised"])
            self.assertEqual(rep1["total_bytes_after"], rep4["total_bytes_after"])

            cli_proc = subprocess.run(
                [
                    sys.executable,
                    str(repo_root / "scripts" / "03_pack_pruned_model.py"),
                    "--model-dir",
                    str(src_dir),
                    "--mask",
                    str(mask_path),
                    "--out-dir",
                    str(out_cli),
                    "--num-workers",
                    "4",
                    "--no-progress",
                ],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("Surgical Packing Complete", cli_proc.stdout)

            # Exact byte-for-byte determinism across all shards, ghost bank, and index.json
            check_files = [
                f"model-{i + 1:05d}-of-{n_shards:05d}.safetensors" for i in range(n_shards)
            ] + ["ghost_receptors.safetensors", "model.safetensors.index.json", "config.json"]
            for fname in check_files:
                b1 = (out_w1 / fname).read_bytes()
                b4 = (out_w4 / fname).read_bytes()
                bcli = (out_cli / fname).read_bytes()
                self.assertEqual(b1, b4, f"Mismatch between num_workers=1 and 4 on {fname}")
                self.assertEqual(b1, bcli, f"Mismatch between num_workers=1 and CLI on {fname}")

            # Verify scripts/07_push_hf_checkpoint.py --dry-run --enable-hf-transfer emits pure valid JSON
            from armstrong.rsi.ring0_evaluator import compute_checkpoint_weights_digest
            (out_w4 / "checkpoint_health_report.json").write_text(
                json.dumps(
                    {
                        "healthy": True,
                        "hard_rollback_triggered": False,
                        "weights_digest": compute_checkpoint_weights_digest(out_w4),
                        "stage2_omega_report": {
                            "stages": {
                                "stage1_sft_brain_v1": {"initial_loss": 2.0, "final_loss": 1.5},
                                "stage2_azr_tree_grpo": {"kl_history": [0.01], "final_cortex_logit_grad_norm": 1.0},
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            dry_proc = subprocess.run(
                [
                    sys.executable,
                    str(repo_root / "scripts" / "07_push_hf_checkpoint.py"),
                    "--checkpoint-dir",
                    str(out_w4),
                    "--dry-run",
                    "--enable-hf-transfer",
                ],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                check=True,
            )
            payload = json.loads(dry_proc.stdout)
            self.assertTrue(payload["dry_run"])
            self.assertIn("manifest", payload)
            self.assertIn("transfer_config", payload)
            self.assertIn("pre_upload_summary", payload)
            self.assertTrue(payload["manifest"]["valid"])
            self.assertEqual(payload["manifest"]["shard_count"], 4)
            self.assertEqual(payload["transfer_config"]["HF_XET_HIGH_PERFORMANCE"], "1")
            self.assertEqual(payload["pre_upload_summary"]["shard_count"], 4)



if __name__ == "__main__":
    unittest.main()
