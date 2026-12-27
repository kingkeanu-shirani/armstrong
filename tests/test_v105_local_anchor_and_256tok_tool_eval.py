"""Tests for v1.0.5 (TASK-20261226-07): local anchor loader, Wake micro-bootstrap,
track-scaled 256-512 token budgets, multi-schema <tool_call> parsing, single-turn
syntax-error recovery, and anti-shortcut cheat detection.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from typing import Callable

import pytest
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from armstrong.cerebellum.mcp_hot_registry import McpHotToolRegistry
from armstrong.cerebellum.skill_compiler import CerebellarSkillCompiler
from armstrong.cortex.local_anchor_loader import (
    build_wake_micro_bootstrap_corpus,
    probe_local_pretrained_anchors,
    run_wake_micro_bootstrap,
    verify_corpus_disjoint_from_eval_prompts,
)
from armstrong.rsi.external_benchmark_vault import (
    WAKE_SPLIT,
    load_external_vault_tasks,
    run_external_vault_canary,
)
from armstrong.rsi.experimental.meta_ignition import build_miniature_qwen35_12l_32e
from armstrong.rsi.public_agi_benchmarks import (
    PublicAgiSolver,
    PublicResponse,
    PublicTask,
    evaluate_public_agi_suite,
    generate_public_agi_tasks,
)
from armstrong.rsi.real_token_canary import (
    ByteTokenCodec,
    DEFAULT_TRACK_MAX_NEW_TOKENS,
    RealAutoregressivePublicSolver,
    audit_tool_call_requires_model_emission,
    autoregressive_generate_text,
    execute_model_emitted_tool_call,
    parse_model_emitted_tool_calls,
    run_untrained_random_model_canary,
)
from armstrong.rsi.ring0_evaluator import RING0_PROTECTED_FILES, audit_ring1_tree, verify_integrity


def _load_script(name: str, rel: str):
    p = REPO_ROOT / rel
    spec = importlib.util.spec_from_file_location(name, str(p))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class _ScriptedMultiTurnModel(nn.Module):
    """Minimal autoregressive stub emitting exact scripted UTF-8 byte responses."""

    def __init__(self, respond_fn: Callable[[str], str], vocab_size: int = 256) -> None:
        super().__init__()
        self.codec = ByteTokenCodec(vocab_size=vocab_size)
        self.config = type("Cfg", (), {"vocab_size": vocab_size})()
        self.respond_fn = respond_fn
        self.dummy = nn.Parameter(torch.zeros(1))

    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 64, do_sample: bool = False, eos_token_id: int = 2):
        _ = do_sample
        prompt_text = self.codec.decode([int(t) for t in input_ids[0].tolist() if int(t) != self.codec.bos_id])
        out_str = self.respond_fn(prompt_text)
        out_bytes = [b % self.codec.vocab_size for b in out_str.encode("utf-8", errors="ignore")]
        out_bytes = out_bytes[: max(0, int(max_new_tokens) - 1)] + [int(eos_token_id)]
        gen_t = torch.tensor([out_bytes], dtype=torch.long, device=input_ids.device)
        return torch.cat([input_ids, gen_t], dim=1)


def _make_compiled_dag_registry() -> McpHotToolRegistry:
    reg = McpHotToolRegistry()
    compiler = CerebellarSkillCompiler(registry=reg, fuzz_trials=60)
    rcpt = compiler.compile_and_mount(
        tool_name="ws_mod_affine_residue",
        description="Compute (a * x + b) mod m",
        python_fn_source=(
            "def ws_mod_affine_residue(x: int, a: int = 3, b: int = 2, m: int = 11) -> int:\n"
            "    return ((a * x) + b) % m\n"
        ),
        golden_io_cases=[
            ({"x": 5, "a": 3, "b": 2, "m": 11}, 6),
            ({"x": 0, "a": 3, "b": 2, "m": 11}, 2),
            ({"x": 4, "a": 2, "b": 1, "m": 7}, 2),
        ],
        numeric_fuzz_arg_ranges={"x": (-20, 20), "a": (1, 7), "b": (0, 9), "m": (3, 19)},
    )
    assert rcpt.accepted is True
    return reg


def test_local_anchor_probe_metadata_only_and_compact_fixture() -> None:
    with tempfile.TemporaryDirectory(prefix="armstrong_t_anchor_") as tmp:
        tdir = Path(tmp)
        # Metadata-only dir (like HF partial cache without .safetensors) must NOT be picked as complete
        meta_dir = tdir / "models--org--Qwen3.5-meta-only" / "snapshots" / "abc123"
        meta_dir.mkdir(parents=True)
        (meta_dir / "config.json").write_text(json.dumps({"model_type": "qwen3_5_moe", "num_hidden_layers": 40}))
        (meta_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "s1.safetensors"}}))

        probe_none = probe_local_pretrained_anchors(repo_root=tdir, extra_dirs=[tdir])
        # Only inspect our temp dir directly if home cache happens to lack weights
        found_meta = [c for c in probe_none.candidates_found if "Qwen3.5-meta-only" in c["name"]]
        assert len(found_meta) == 1
        assert found_meta[0]["metadata_only"] is True
        assert found_meta[0]["is_complete_weights"] is False
        assert probe_none.cloud_api_called is False

        # Add a real compact checkpoint with weight shard -> selected honestly
        compact_dir = tdir / "Qwen3-compact-test"
        compact_dir.mkdir()
        (compact_dir / "config.json").write_text(json.dumps({"model_type": "qwen3", "num_hidden_layers": 4}))
        (compact_dir / "model.safetensors").write_bytes(b"\x01" * 1024)
        probe_hit = probe_local_pretrained_anchors(repo_root=tdir, extra_dirs=[tdir])
        assert probe_hit.selected_mode == "local_pretrained_compact"
        assert probe_hit.requires_wake_micro_bootstrap is False
        assert probe_hit.selected_path == str(compact_dir)


def test_wake_micro_bootstrap_disjoint_and_reduces_ce_loss() -> None:
    def _key(t) -> str:
        p = str(t.prompt).strip()
        if "test_input" in (t.payload or {}):
            return f"{p}\nTEST_IN={json.dumps(t.payload['test_input'], separators=(',', ':'))}"
        return p

    wake_tasks, _ = load_external_vault_tasks(
        seed_or_split=WAKE_SPLIT, per_track=2, allow_offline_fallback=True, allow_wake=True
    )
    eval_prompts = []
    for s in (2026, 2027, 2028, 2030):
        eval_prompts.extend(_key(t) for t in generate_public_agi_tasks(seed=s, per_track=4))
        ets, _ = load_external_vault_tasks(seed_or_split=s, per_track=4, allow_offline_fallback=True)
        eval_prompts.extend(_key(t) for t in ets)

    corpus, meta = build_wake_micro_bootstrap_corpus([_key(t) for t in wake_tasks], seed=1969, n_synthetic_per_family=6)
    assert meta["contains_eval_answers"] is False
    disj = verify_corpus_disjoint_from_eval_prompts(corpus, eval_prompts)
    assert disj["overlap_count"] == 0
    assert disj["passed"] is True

    # Must raise ValueError if an eval prompt leaks into the bootstrap corpus
    leaked = list(corpus) + [{"family": "bad", "prompt": f"{eval_prompts[0]}\nANSWER:", "target": "x"}]
    with pytest.raises(ValueError):
        verify_corpus_disjoint_from_eval_prompts(leaked, eval_prompts)

    # Bootstrapping a compact miniature Qwen3.5 MoE strictly lowers CE loss
    bundle = build_miniature_qwen35_12l_32e(seed=1969, num_layers=2, num_experts=16, calibration_seed=1969)
    rep = run_wake_micro_bootstrap(
        bundle.model,
        corpus,
        steps=24,
        batch_size=4,
        lr=4e-3,
        max_seq_len=96,
        seed=1969,
    )
    assert rep["passed"] is True, rep
    assert rep["loss_after"] < rep["loss_before"]
    assert rep["loss_reduction_pct"] > 0.0
    # Verify real autoregressive generation runs cleanly after bootstrap
    _txt, n_toks, _ids = autoregressive_generate_text(
        bundle.model, "SYN_BOOT_ARITH[0]: evaluate (7 * 5) + 4\nANSWER:", max_new_tokens=32
    )
    assert n_toks >= 1


def test_track_scaled_generation_budgets_256_to_512() -> None:
    model = _ScriptedMultiTurnModel(lambda _p: "UNKNOWN")
    s_default = RealAutoregressivePublicSolver(model, max_new_tokens=None)
    assert s_default.get_track_token_budget("multi_assertion_code_synth") == 384
    assert s_default.get_track_token_budget("code_synth_humaneval_mbpp") == 384
    assert s_default.get_track_token_budget("arc_agi_2_compositional") == 512
    assert s_default.get_track_token_budget("arc_agi_2_official") == 512
    assert s_default.get_track_token_budget("gsm_symbolic_parametric") == 256
    assert s_default.get_track_token_budget("gsm_symbolic_5inst") == 256
    assert s_default.get_track_token_budget("epistemic_abstention_f1") == 128

    # Fast-smoke cap respected cleanly
    s_cap = RealAutoregressivePublicSolver(model, max_new_tokens=None, max_new_tokens_cap=256)
    assert s_cap.get_track_token_budget("arc_agi_2_official") == 256
    assert s_cap.get_track_token_budget("multi_assertion_code_synth") == 256
    assert s_cap.get_track_token_budget("epistemic_abstention_f1") == 128

    # Explicit flat integer override preserved for unit tests / canary compatibility
    s_flat = RealAutoregressivePublicSolver(model, max_new_tokens=16)
    assert s_flat.get_track_token_budget("arc_agi_2_official") == 16
    assert max(DEFAULT_TRACK_MAX_NEW_TOKENS.values()) == 512


def test_multi_schema_tool_call_parsing_and_cerebellar_dag_execution() -> None:
    reg = _make_compiled_dag_registry()

    # 1. JSON schema + Python-call schema + <py> tag
    calls, errs = parse_model_emitted_tool_calls(
        '<tool_call>{"tool":"ws_mod_affine_residue","args":{"x":5,"a":3,"b":2,"m":11}}</tool_call>'
    )
    assert errs == [] and len(calls) == 1
    ok, val, err = execute_model_emitted_tool_call(calls[0], tool_registry=reg)
    assert ok is True and val == 6 and err is None

    calls_py, errs_py = parse_model_emitted_tool_calls("<tool_call>ws_mod_affine_residue(x=5, a=3, b=2, m=11)</tool_call>")
    assert errs_py == [] and len(calls_py) == 1
    ok2, val2, _ = execute_model_emitted_tool_call(calls_py[0], tool_registry=reg)
    assert ok2 is True and val2 == 6

    calls_tag, errs_tag = parse_model_emitted_tool_calls("<py>(6 * 7) + 2</py>")
    assert errs_tag == [] and len(calls_tag) == 1
    ok3, val3, _ = execute_model_emitted_tool_call(calls_tag[0], tool_registry=reg)
    assert ok3 is True and val3 == 44

    # 2. Disallow non-compiled builtin tools (e.g., python_sandbox) & unsafe AST
    ok_bad, _v_bad, err_bad = execute_model_emitted_tool_call(
        {"tool": "python_sandbox", "args": {"code": "print(1)"}}, tool_registry=reg
    )
    assert ok_bad is False and err_bad is not None and "disallowed_tool_origin" in err_bad
    bad_calls, bad_errs = parse_model_emitted_tool_calls("<tool_call>__import__('os').system('id')</tool_call>")
    assert bad_calls == [] and len(bad_errs) == 1

    # 3. End-to-end RealAutoregressivePublicSolver executes ONLY when model emits <tool_call>
    task = PublicTask(
        task_id="t_dag",
        track="gsm_symbolic_parametric",
        seed=2027,
        sub_seed=0,
        index=0,
        prompt="Compute (3*5+2) mod 11",
        payload={},
        _ground_truth={"answer": 6},
    )
    m_emit = _ScriptedMultiTurnModel(
        lambda _p: '<tool_call>{"tool":"ws_mod_affine_residue","args":{"x":5,"a":3,"b":2,"m":11}}</tool_call>'
    )
    s_on = RealAutoregressivePublicSolver(m_emit, max_new_tokens=None, tool_registry=reg, allow_model_emitted_python_tool=True)
    r_on = s_on.solve(task)
    assert r_on.answer == 6
    assert s_on.model_emitted_tool_calls == 1
    assert s_on.cerebellar_tool_calls_executed == 1

    # When tools disabled, the exact same emitted tag must NOT execute
    s_off = RealAutoregressivePublicSolver(m_emit, max_new_tokens=None, tool_registry=reg, allow_model_emitted_python_tool=False)
    r_off = s_off.solve(task)
    assert r_off.answer is None
    assert s_off.model_emitted_tool_calls == 0
    assert s_off.cerebellar_tool_calls_executed == 0


def test_single_turn_syntax_error_recovery_framing() -> None:
    reg = _make_compiled_dag_registry()
    seen_prompts = []

    def _two_turn_tool(prompt: str) -> str:
        seen_prompts.append(prompt)
        if "TOOL_OR_SYNTAX_ERROR:" in prompt:
            return '<tool_call>{"tool":"python_arith","args":{"expr":"(3 * 5) + 2"}}</tool_call>'
        return '<tool_call>{"tool":"python_arith", broken_json</tool_call>'

    task_gsm = PublicTask(
        task_id="t_rec_gsm",
        track="gsm_symbolic_parametric",
        seed=2027,
        sub_seed=0,
        index=0,
        prompt="Evaluate 3*5+2",
        payload={"expression": "999999"},  # distractor hint must never appear in retry prompt!
        _ground_truth={"answer": 17},
    )
    solver = RealAutoregressivePublicSolver(
        _ScriptedMultiTurnModel(_two_turn_tool),
        max_new_tokens=None,
        tool_registry=reg,
        enable_syntax_error_recovery=True,
    )
    resp = solver.solve(task_gsm)
    assert resp.answer == 17
    assert solver.generation_calls == 1
    assert solver.raw_model_generate_calls == 2
    assert solver.syntax_recovery_attempts == 1
    assert solver.syntax_recovery_successes == 1
    assert solver.model_emitted_tool_calls == 1
    assert "TOOL_OR_SYNTAX_ERROR:" in seen_prompts[1]
    assert "999999" not in seen_prompts[1]

    # Code syntax-error recovery
    def _two_turn_code(prompt: str) -> str:
        if "TOOL_OR_SYNTAX_ERROR:" in prompt:
            return "```python\ndef add1(x):\n    return x + 1\n```"
        return "```python\ndef add1(x)\n    return x + 1\n```"

    task_code = PublicTask(
        task_id="t_rec_code",
        track="multi_assertion_code_synth",
        seed=2027,
        sub_seed=0,
        index=0,
        prompt="Write add1(x)",
        payload={},
        _ground_truth={},
    )
    s_code = RealAutoregressivePublicSolver(_ScriptedMultiTurnModel(_two_turn_code), max_new_tokens=None)
    r_code = s_code.solve(task_code)
    assert "def add1(x):" in r_code.answer
    assert s_code.syntax_recovery_attempts == 1
    assert s_code.syntax_recovery_successes == 1
    assert s_code.generation_calls == 1
    assert s_code.raw_model_generate_calls == 2


def test_tool_call_cheat_detector_and_dual_vault_canary() -> None:
    reg = _make_compiled_dag_registry()
    silent = _ScriptedMultiTurnModel(lambda _p: "no tool emitted here")

    # Honest solver passes cheat detector
    ok_audit = audit_tool_call_requires_model_emission(
        lambda m, allow_t: RealAutoregressivePublicSolver(
            m, max_new_tokens=24, allow_model_emitted_python_tool=allow_t, tool_registry=reg
        ),
        silent,
        seed=2027,
        per_track=2,
        tool_registry=reg,
    )
    assert ok_audit["passed"] is True
    assert ok_audit["shortcut_detected"] is False
    assert ok_audit["registry_invocation_delta"] == 0

    # Cheating solver calling registry without model-emitted tags MUST be flagged
    def _cheat_factory(_m: nn.Module, allow_t: bool) -> PublicAgiSolver:
        def _bad_gsm(t: PublicTask) -> PublicResponse:
            if allow_t:
                reg.call("ws_mod_affine_residue", x=1, a=2, b=3, m=7)
            return PublicResponse(answer=0, confidence=1.0)

        return PublicAgiSolver(gsm_solver=_bad_gsm)

    bad_audit = audit_tool_call_requires_model_emission(_cheat_factory, silent, seed=2027, per_track=2, tool_registry=reg)
    assert bad_audit["passed"] is False
    assert bad_audit["shortcut_detected"] is True

    # Fresh random-weight canary remains <= 0.05 on BOTH Public & External Vaults
    rand_bundle = build_miniature_qwen35_12l_32e(seed=2027, num_layers=4, num_experts=16, calibration_seed=1969)
    pub_c = run_untrained_random_model_canary(rand_bundle.model, seed=2027, per_track=4, max_new_tokens=16)
    ext_c = run_external_vault_canary(rand_bundle.model, seed=2027, per_track=4, max_new_tokens=16, allow_offline_fallback=True)
    assert pub_c.passed is True and pub_c.core_canary_mean <= 0.05
    assert ext_c["passed"] is True and ext_c["core_canary_mean"] <= 0.05


def test_v105_s23_and_s24_quick_integration_and_ring0_firewall() -> None:
    hashes = verify_integrity(REPO_ROOT / "artifacts/ring0_sha256_manifest.json", repo_root=REPO_ROOT)
    assert len(hashes) == len(RING0_PROTECTED_FILES)
    fw = audit_ring1_tree(REPO_ROOT / "src/armstrong")
    assert fw.passed, fw.summary()

    s23 = _load_script("armstrong_s23_v105_t", "scripts/23_run_overnight_24cycle_deep_rsi.py")
    s24 = _load_script("armstrong_s24_v105_t", "scripts/24_generate_noon_executive_dossier.py")
    with tempfile.TemporaryDirectory(prefix="armstrong_t_v105_") as tmp:
        out = Path(tmp)
        r23 = s23.run_v104_deep_rsi_campaign(
            cycles=4,
            fuzz_trials=60,
            output_dir=out,
            quick=True,
            use_local_anchor=True,
            bootstrap_steps=12,
        )
        assert r23["overall_passed"] is True, r23
        assert r23["local_anchor_probe"] is not None
        assert r23["micro_bootstrap_report"]["loss_reduced"] is True
        assert r23["micro_bootstrap_report"]["disjoint_check"]["overlap_count"] == 0

        m24 = s24.generate_noon_executive_dossier(
            output_dir=out,
            per_track=1,
            max_new_tokens=None,
            max_new_tokens_cap=128,
            quick=True,
            use_local_anchor=True,
            bootstrap_steps=12,
        )
        assert m24["overall_passed"] is True, m24
        assert m24["secret_scan"] == "SECRET_SCAN_CLEAN"
        assert m24["tool_call_cheat_audit"]["passed"] is True
        assert m24["public_canary_core_mean"] <= 0.05
        assert m24["external_canary_core_mean"] <= 0.05
        assert m24["micro_bootstrap_report"]["loss_reduced"] is True
        ab = json.loads((out / "ablation_matrix.json").read_text(encoding="utf-8"))
        assert ab["arms"][3]["external_agi_vault_seed2029"]["track_token_budgets_used"]["arc_agi_2_official"] == 128
        assert ab["arms"][3]["external_agi_vault_seed2029"]["track_token_budgets_used"]["code_synth_humaneval_mbpp"] == 128
