"""Mutation-sensitive unit tests for Wave 17C (v1.2.0c remediation + v1.3.0 prep).

Covers:
1. scripts/20 hardening: direct torch291 image (no runpod-torch-v280 template), 150 GB disk,
   volumeInGb=0, api.runpod.io watchdog (rejects rest.runpod.io), Low-stock <= 1 fail-fast cap.
2. scripts/35 Stage-1B GPU branch floor_batch mixing + <obs> zero-grad check (Wave 17B finding #4).
3. v1.3.0 30%/70% QS/QE selective-memory batch, OPSDM ~545-token compact memory distillation,
   and PREACT probe-ranked best-of-K depth synchronization (K=1 default).
4. Open-Book Always-Tool FastMCP endpoints (search_index, browse_doc, search_entity, traverse_graph,
   retrieve_entity), sub-0.15s latency, path traversal guards, ~500-token evidence folding, and
   0.0 mute-model canary preservation.
5. 13-gram-decontaminated eval_v130_frontier_suite runner (7 suites, BFCL v4 per-category,
   transcript receipts, Rule-8 honest random_mini schema, mute-model canary == 0.0).
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import time
from types import SimpleNamespace

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(rel_path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, str(_REPO_ROOT / rel_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_scripts20_wave17c_hardening_no_template_torch291_api_base_and_low_stock_cap(tmp_path: Path) -> None:
    s20 = _load_script("scripts/20_runpod_v080_edge_cloud_driver.py", "s20_wave17c")
    assert s20.DEFAULT_RUNPOD_TEMPLATE_ID == ""
    assert s20.DEFAULT_RUNPOD_IMAGE == "runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404"
    assert s20.DEFAULT_NVME_GB == 150
    assert s20.DEFAULT_RUNPOD_API_BASE == "https://api.runpod.io"
    assert s20.DEFAULT_MAX_LOW_STOCK_ATTEMPTS == 1

    cmd = s20.build_pod_create_cmd(gpu_id="NVIDIA A100 80GB PCIe")
    assert "--template-id" not in cmd
    assert "--image" in cmd and cmd[cmd.index("--image") + 1] == "runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404"
    assert "--container-disk-in-gb" in cmd and cmd[cmd.index("--container-disk-in-gb") + 1] == "150"
    assert "--volume-in-gb" in cmd and cmd[cmd.index("--volume-in-gb") + 1] == "0"
    assert "--ports" in cmd and cmd[cmd.index("--ports") + 1] == "22/tcp"
    assert "--ssh" in cmd

    # GraphQL termination watchdog must use api.runpod.io and reject rest.runpod.io
    payload = s20.build_graphql_pod_terminate_payload("pod_abc123")
    assert payload["endpoint"] == "https://api.runpod.io/graphql"
    assert payload["variables"] == {"podId": "pod_abc123"}
    with pytest.raises(ValueError, match="rest.runpod.io"):
        s20.build_graphql_pod_terminate_payload("pod_abc123", api_base="https://rest.runpod.io")
    with pytest.raises(ValueError, match="rest.runpod.io"):
        s20.run_cloud_driver(api_base="https://rest.runpod.io", dry_run=True, output_dir=tmp_path / "dr")

    # Mocked Low-stock cap: 2 Low-stock SKUs stall -> MUST fail fast after 1 attempt (never cascade!)
    clean_d = tmp_path / "clean"
    clean_d.mkdir()
    (clean_d / "chap_1969.jsonl").write_text('{"raw_text":"hello"}\n', encoding="utf-8")
    calls = []

    def fake_rp(argv, env=None):
        calls.append(list(argv))
        if argv[:2] == ["pod", "list"]:
            return SimpleNamespace(returncode=0, stdout="[]", stderr="")
        if argv[:2] == ["gpu", "list"]:
            cat = [
                {"gpuId": "NVIDIA A100 80GB PCIe", "available": True, "secureCloud": True, "stockStatus": "Low", "securePricePerHr": 2.09, "dataCenterAvailability": [{"dataCenterId": "US-KS-2", "stockStatus": "Low"}]},
                {"gpuId": "NVIDIA H100 80GB HBM3", "available": True, "secureCloud": True, "stockStatus": "Low", "securePricePerHr": 4.39, "dataCenterAvailability": [{"dataCenterId": "US-NE-1", "stockStatus": "Low"}]},
            ]
            return SimpleNamespace(returncode=0, stdout=json.dumps(cat), stderr="")
        if argv[:2] == ["pod", "create"]:
            return SimpleNamespace(returncode=1, stdout='{"id":"pod_low_stall_01"}', stderr="wait_timeout: no container reported yet")
        if argv[:2] == ["pod", "delete"]:
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    with pytest.raises(RuntimeError, match="failing fast at cap 1/1"):
        s20.run_cloud_driver(
            vault_partition="NONE",
            clean_data_dir=clean_d,
            output_dir=tmp_path / "out_low",
            max_create_attempts=4,
            max_low_stock_attempts=1,
            runpod_cli=fake_rp,
            env={"RUNPOD_API_KEY": "rpa_dummy_12345678901234567890", "HF_TOKEN": "hf_dummy_12345678901234567890"},
        )
    create_calls = [c for c in calls if c[:2] == ["pod", "create"]]
    assert len(create_calls) == 1
    rep = json.loads((tmp_path / "out_low/cloud_driver_report.json").read_text(encoding="utf-8"))
    assert rep["pod_deleted"] is True and rep["remaining_pods_after_teardown"] == 0

    # Direct pre-create Low-stock cap test (max_low_stock_attempts=0 -> 0 create calls, kills M3 pre-create break)
    calls.clear()
    with pytest.raises(RuntimeError, match="Low-stock pod creation cap reached"):
        s20.run_cloud_driver(
            vault_partition="NONE",
            clean_data_dir=clean_d,
            output_dir=tmp_path / "out_low0",
            max_create_attempts=4,
            max_low_stock_attempts=0,
            runpod_cli=fake_rp,
            env={"RUNPOD_API_KEY": "rpa_dummy_12345678901234567890", "HF_TOKEN": "hf_dummy_12345678901234567890"},
        )
    assert [c for c in calls if c[:2] == ["pod", "create"]] == []


def test_v130_qs_qe_opsdm_and_preact_best_of_k() -> None:
    from armstrong.cortex.substrate import select_preact_best_of_k_candidates
    from armstrong.training.tree_grpo_loss import (
        build_compact_episodic_memory_summary,
        build_qs_qe_selective_memory_batch,
        compute_opsdm_distill_loss,
    )

    # 1. Exact 30%/70% QS/QE selective-memory split with <obs> wrapping & FP32 GDN flag
    batch = build_qs_qe_selective_memory_batch(num_samples=20, qs_ratio=0.30, distractor_chars=600, seed=1969)
    n_qs = sum(1 for r in batch if r["position"] == "qs")
    n_qe = sum(1 for r in batch if r["position"] == "qe")
    assert n_qs == 6 and n_qe == 14
    assert all(r["use_fp32_gdn_cache"] is True and "<obs>" in r["text"] and "</obs>" in r["text"] for r in batch)
    assert all(r["text"].startswith("Question:") for r in batch if r["position"] == "qs")
    assert all(r["text"].startswith("<obs>") for r in batch if r["position"] == "qe")

    # 2. OPSDM compact ~545-token memory summary & zero-grad <obs> distillation
    eps = [{"tag": f"ep_{i}", "verified": (i % 2 == 0), "summary": ("verified token " * 25) + str(i)} for i in range(40)]
    mem = build_compact_episodic_memory_summary(eps, max_tokens=545)
    assert 0 < mem["estimated_tokens"] <= 545 and mem["zero_inference_overhead"] is True
    assert mem["num_entries_kept"] < len(eps)

    gen = torch.Generator().manual_seed(1969)
    s = torch.randn((2, 6, 16), generator=gen)
    om = torch.tensor([[1, 0, 0, 1, 1, 1], [1, 1, 0, 1, 1, 1]])
    s[om == 0] = float("nan")
    s.requires_grad_(True)
    mt = torch.randn((2, 6, 16), generator=gen)
    loss, info = compute_opsdm_distill_loss(s, mt, om, coef=0.25)
    loss.backward()
    assert torch.isfinite(loss) and s.grad is not None and torch.isfinite(s.grad).all()
    assert float(s.grad[om == 0].abs().max().item()) == 0.0 and info["zero_inference_overhead"] is True

    # 3. PREACT best-of-K (K=1 default, K=4 probe-ranked & depth-synchronized)
    cands_unsync = [{"text": "a", "slot_depth": 10}, {"text": "b", "slot_depth": 12}]
    with pytest.raises(ValueError, match="depth-synchronized"):
        select_preact_best_of_k_candidates(cands_unsync, best_of_k=2)

    k1 = select_preact_best_of_k_candidates(
        [{"text": "first", "slot_depth": 8, "hidden_state": [9.0]}, {"text": "second", "slot_depth": 8, "hidden_state": [-9.0]}],
        best_of_k=1,
        linear_probe_weights=[1.0],
    )
    assert k1["selected_index"] == 0 and k1["selection_mode"] == "single_pass_k1"

    k4 = select_preact_best_of_k_candidates(
        [
            {"text": "", "slot_depth": 8, "hidden_state": [-9.0]},
            {"text": "risky", "slot_depth": 8, "hidden_state": [8.0]},
            {"text": "safe_best", "slot_depth": 8, "hidden_state": [-8.0]},
            {"text": "mid", "slot_depth": 8, "hidden_state": [0.0]},
        ],
        best_of_k=4,
        linear_probe_weights=[1.0],
    )
    assert k4["selected_index"] == 2 and k4["selected"]["text"] == "safe_best"


def test_open_book_fastmcp_endpoints_latency_and_evidence_folding() -> None:
    from armstrong.cerebellum.mcp_hot_registry import (
        McpHotToolRegistry,
        OpenBookWorkspaceIndex,
        RepoAstCallGraph,
        compile_fastmcp_contracts,
        fold_workspace_evidence,
        parse_and_route_typed_tool_call,
    )
    from armstrong.integrity.anti_regression_gates import extract_strict_model_final_text
    from armstrong.memory.hipporag_graph import HippoRagMemory

    w_idx = OpenBookWorkspaceIndex()
    w_idx.add_document("doc_alpha", "Armstrong v1.3.0 selective memory retains needle ALPHA-9941 cleanly.")
    w_idx.add_document("doc_beta", "Completely unrelated culinary recipe about rosemary bread.")
    with pytest.raises(ValueError, match="Unsafe"):
        w_idx.add_document("../escape", "bad")

    r_grp = RepoAstCallGraph()
    r_grp.index_python_source(
        "pkg/mod.py",
        "def helper_x(a):\n    return a + 1\n\nclass Engine:\n    def run(self):\n        return helper_x(5)\n",
    )
    reg = McpHotToolRegistry(hipporag=HippoRagMemory(), enable_open_book_tools=True, workspace_index=w_idx, repo_graph=r_grp)
    contracts = compile_fastmcp_contracts(include_open_book=True)
    assert {"search_index", "browse_doc", "search_entity", "traverse_graph", "retrieve_entity"}.issubset(contracts.keys())

    t0 = time.perf_counter()
    s_out = reg.call("search_index", query="ALPHA-9941 needle", top_k=2)
    b_out = reg.call("browse_doc", doc_id="doc_alpha", start_char=0, max_chars=200)
    e_out = reg.call("search_entity", query="Engine", top_k=4)
    g_out = reg.call("traverse_graph", entity_id="pkg.mod.Engine.run", depth=2, direction="both")
    r_out = reg.call("retrieve_entity", entity_id="pkg.mod.helper_x", max_lines=20)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.15, f"Open-book FastMCP latency exceeded 0.15s: {elapsed:.4f}s"
    assert "doc_alpha" in s_out and "ALPHA-9941" in b_out
    assert "pkg.mod.Engine" in e_out and "helper_x" in g_out and "def helper_x" in r_out

    # Path traversal blocked on browse_doc (must reject with invalid_doc_id, not doc_not_found — kills M9)
    assert "invalid_doc_id" in reg.call("browse_doc", doc_id="../etc/passwd")

    # Typed-IR routing works for new Open-Book contract
    routed = parse_and_route_typed_tool_call(
        '<tool_call>{"name": "search_index", "query": "ALPHA-9941"}</tool_call>',
        reg,
        contracts=contracts,
    )
    assert routed["ok"] is True and "doc_alpha" in routed["output"]

    # ~500-token evidence folding strictly wraps in <obs>...</obs> so mute-model canary scores empty
    folded = fold_workspace_evidence(
        [{"tool": "search_index", "ref": f"doc_{i}", "output": "needle text " * 30} for i in range(25)],
        max_tokens=500,
    )
    assert folded.startswith("<obs>") and folded.endswith("</obs>")
    assert len(folded.split()) <= 420
    assert extract_strict_model_final_text(folded) == ""


def test_scripts35_stage1b_gpu_floor_batch_and_v130_frontier_suite(tmp_path: Path) -> None:
    s35 = _load_script("scripts/35_phase6b_sub8b_gen0.py", "s35_wave17c")

    # 1. Stage-1B build_and_verify_gen0 mini-smoke with QS/QE + OPSDM enabled
    #    (note: mini-smoke DOES populate chap_parent_h_list, so this executes the REAL Teacher-KL branch!)
    out_g = tmp_path / "gen0_out"
    gen0_d = tmp_path / "gen0_dir"
    rc_g = s35.main([
        "--substage", "build_and_verify_gen0",
        "--output-dir", str(out_g),
        "--gen0-dir", str(gen0_d),
        "--max-seq-len", "32",
        "--batch-size", "2",
        "--stage1b-steps", "1",
        "--use-qs-qe-memory",
        "--use-opsdm-memory",
        "--floor-batch-weight", "0.25",
        "--test-time-best-of-k", "1",
        "--mini-smoke",
    ])
    assert rc_g == 0
    g_sum = json.loads((out_g / "gen0_build_and_verify_summary.json").read_text(encoding="utf-8"))
    st1b = g_sum["stage1b_shlora_recovery"]
    assert st1b["floor_batch_gpu_steps"] >= 1
    assert st1b["floor_batch_rows"] == 20
    assert st1b["qs_qe_memory_rows"] == 20
    assert st1b["opsdm_enabled"] is True
    assert st1b["floor_batch_obs_max_abs_grad"] == 0.0
    assert g_sum["wave17c_config"]["use_qs_qe_memory"] is True
    assert g_sum["wave17c_config"]["use_opsdm_memory"] is True

    # 2. 13-gram-decontaminated v1.3.0 frontier suite runner (mute-model canary == 0.0, >=20 transcripts)
    out_f = tmp_path / "frontier_out"
    rc_f = s35.main([
        "--substage", "eval_v130_frontier_suite",
        "--output-dir", str(out_f),
        "--gen0-dir", str(tmp_path / "nonexistent_dir"),
        "--test-time-best-of-k", "4",
        "--mini-smoke",
    ])
    assert rc_f == 0
    f_rep = json.loads((out_f / "v130_frontier_suite_report.json").read_text(encoding="utf-8"))
    assert f_rep["evidence_class"] == "random_mini"
    assert f_rep["headline_metric"] == "tool_enabled_open_book_accuracy"
    assert f_rep["mute_model_canary_accuracy"] == 0.0
    assert f_rep["closed_book_no_tool_diagnostics"]["gating"] is False
    assert f_rep["decontamination_13gram_audit"]["zero_overlap"] is True
    assert f_rep["transcripts_audit"]["count"] >= 20
    assert set(f_rep["suites"].keys()) == {
        "bfcl_v4", "tau2_bench", "math_aime_sympy", "z3_formal_logic",
        "code_humaneval_lcb", "vit_visual_grounding", "gdn_64k_selective_recall",
    }
    assert set(f_rep["bfcl_v4_categories"].keys()) == {"multi_turn", "live", "non_live", "irrelevance_abstention"}
