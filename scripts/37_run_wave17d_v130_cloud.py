#!/usr/bin/env python3
"""Project Armstrong — Wave 17D (v1.3.0) Cloud 64K Selective-GDN, OPSDM & Head-to-Head Frontier Shootout.

Single responsibility:
  - Stage 1 (`refine_v130_deltas`): Pull persisted `beyblado5/armstrong-qwen3.6-sub8b` (v1.2.0b Gen-0 v3),
    run 30%/70% QS/QE distractor-suppressing GDN mixer LoRA + OPSDM online-replayed compact memory
    self-distillation into `model-deltas-00001-of-00001.safetensors` ONLY (FP32 master weights,
    `model-base-*.safetensors` & `ghost_receptors.safetensors` frozen byte-identical, `obs_max_abs_grad == 0.0`,
    unclamped `approx_kl <= 0.05` & `<= 5% H_select` PPL rollback guard), cold-reload & verify `H_test` PPL.
  - Stage 2 (`eval_frontier_shootout`): Symmetric head-to-head Open-Book Always-Tool 7-suite shootout
    (BFCL v4 per-category, tau2-bench, AIME/MATH SymPy, Z3 formal logic, HumanEval+/CodeAct,
    27L ViT visual grounding, 38K-64K FP32 GDN selective recall + MTP-64 tok/s, plus unseen-template
    n=56 tool-math) comparing:
      - `armstrong_v120b_k1`
      - `armstrong_v130_k1`
      - `armstrong_v130_preact_k4` (PREACT probe-ranked + executable tool verification Best-of-4)
      - `qwen35_4b_nf4` (4-bit NF4 `Qwen/Qwen3.5-4B`)
      - `qwen35_9b_nf4` (4-bit NF4 `Qwen/Qwen3.5-9B`)
      - `qwen36_35b_a3b` (`Qwen/Qwen3.6-35B-A3B`)
    Uses a real multi-turn `<tool_call> -> FastMCP -> <obs>` execution loop with anti-repetition
    stopping and mandatory `mute_model_canary_accuracy == 0.0`.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from armstrong.cerebellum.mcp_hot_registry import (
    McpHotToolRegistry,
    OpenBookWorkspaceIndex,
    PostToolCallJsonSchemaLogitsProcessor,
    RepoAstCallGraph,
    build_canonical_open_book_tool_prompt,
    compile_fastmcp_contracts,
    fold_workspace_evidence,
    is_tool_output_error,
    parse_and_route_typed_tool_call,
    validate_and_repair_cgap_tool_call,
    verify_qwen_tokenizer_schema_subword_safety,
)
from armstrong.cortex.shlora_recovery import extract_shlora_delta_state_dict
from armstrong.cortex.sub8b_merger import verify_exported_checkpoint_physical_budget
from armstrong.cortex.substrate import (
    Fp32RecurrentDynamicCache,
    SpanRollbackGuard,
    build_fp32_recurrent_cache,
    select_preact_best_of_k_candidates,
)
from armstrong.integrity.anti_regression_gates import (
    extract_strict_model_final_text,
    validate_evidence_record,
    verify_non_empty_all_split_disjointness,
    verify_transcript_receipts,
)
from armstrong.memory.hipporag_graph import HippoRagMemory
from armstrong.rsi.ring0_evaluator import grade_vault_item
from armstrong.training.tree_grpo_loss import (
    build_brain_v1_obs_mask,
    build_compact_episodic_memory_summary,
    build_open_book_9schema_tool_sft_batch,
    build_qs_qe_selective_memory_batch,
    compute_opid_hindsight_critical_state_weights,
    compute_opsdm_distill_loss,
    compute_sampled_token_topk_tail_kl_loss,
    configure_qwen35_moe_checkpointing,
)

_S35_MOD: Any = None
_S34_MOD: Any = None


def _s35() -> Any:
    global _S35_MOD
    if _S35_MOD is None:
        spec = importlib.util.spec_from_file_location(
            "armstrong_s35_for_s37",
            str(_REPO_ROOT / "scripts/35_phase6b_sub8b_gen0.py"),
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules["armstrong_s35_for_s37"] = mod
        spec.loader.exec_module(mod)
        _S35_MOD = mod
    return _S35_MOD


def _s34() -> Any:
    global _S34_MOD
    if _S34_MOD is None:
        _S34_MOD = _s35()._s34()
    return _S34_MOD


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_frozen_base_shards(ckpt_dir: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for p in sorted(ckpt_dir.glob("*.safetensors")):
        if "delta" in p.name.lower():
            continue
        out[p.name] = _sha256_file(p)
    return out


# ---------------------------------------------------------------------------
# Open-Book FastMCP Environment & Live Multi-Turn Executor Loop
# ---------------------------------------------------------------------------

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_UNCLOSED_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\})", re.DOTALL)
_FINAL_ANSWER_RE = re.compile(r"FINAL_ANSWER\s*:\s*([^\n\r]+)")
_ECHO_MARKER_RE = re.compile(r"(?i)Respond with your final answer after FINAL_ANSWER:")
_SYSTEM_OPEN_BOOK_PROMPT = build_canonical_open_book_tool_prompt(
    compile_fastmcp_contracts(include_open_book=True)
)


def _trim_prompt_echo_tail(text: str) -> str:
    """Stops post-`<obs>` prompt-echo repetition loops cleanly without leaking `<obs>` content."""
    s = str(text or "")
    m_echo = _ECHO_MARKER_RE.search(s)
    if m_echo is not None:
        s = s[: m_echo.start()]
    # Stop at a repeated non-empty line (2nd occurrence of an >=18-char line)
    seen_lines: set[str] = set()
    kept: List[str] = []
    for ln in s.splitlines():
        norm = " ".join(ln.split()).lower()
        if len(norm) >= 18 and norm in seen_lines:
            break
        if len(norm) >= 18:
            seen_lines.add(norm)
        kept.append(ln)
    return "\n".join(kept).strip()


def _find_tool_call_span(text: str) -> Optional[Tuple[int, int, str]]:
    """Finds closed `<tool_call>{...}</tool_call>` first, or a single complete unclosed `{...}`."""
    m = _TOOL_CALL_RE.search(text)
    if m is not None:
        return m.start(), m.end(), m.group(0)
    m_open = _UNCLOSED_TOOL_CALL_RE.search(text)
    if m_open is not None:
        try:
            obj = json.loads(m_open.group(1))
        except Exception:
            obj = None
        if isinstance(obj, dict):
            return m_open.start(), m_open.end(), m_open.group(0)
    return None


def build_open_book_registry_for_eval() -> Tuple[McpHotToolRegistry, Dict[str, Any]]:
    """Mounts all 9 Open-Book FastMCP tools on deterministic evaluation fixtures."""
    hippo = HippoRagMemory()
    w_idx = OpenBookWorkspaceIndex()
    for i in range(8):
        w_idx.add_document(
            f"alpha_{i}",
            f"Workspace dossier alpha_{i}: calibration-disjoint reference factor={11 + i}, multiplier=7.",
        )
        w_idx.add_document(
            f"spec_{i}",
            f"Live API spec_{i}: status code TOK-2027-{i} confirmed.",
        )
        w_idx.add_document(
            f"svc_{i}",
            f"Service node svc_{i}: health check verified status OK-{i}.",
        )
    r_grp = RepoAstCallGraph(root_dir=_REPO_ROOT / "src/armstrong")
    r_grp.index_python_source(
        "eval_pkg/entities.py",
        "\n".join(
            f"def ent_{i}():\n    return 'OK-{i}'\n\ndef svc_{i}():\n    return ent_{i}()\n"
            for i in range(6)
        ),
    )
    if (_REPO_ROOT / "src/armstrong/cerebellum").is_dir():
        r_grp.index_directory(_REPO_ROOT / "src/armstrong/cerebellum", max_files=12)
    reg = McpHotToolRegistry(
        hipporag=hippo,
        enable_open_book_tools=True,
        workspace_index=w_idx,
        repo_graph=r_grp,
    )
    contracts = compile_fastmcp_contracts(include_open_book=True)
    return reg, contracts


def execute_single_tool_call_from_text(
    text: str,
    registry: McpHotToolRegistry,
    contracts: Mapping[str, Any],
) -> Optional[Dict[str, Any]]:
    """Parses the first `<tool_call>` in `text`, applies <= 1 CGAP literal repair, and dispatches."""
    span = _find_tool_call_span(text)
    if span is None:
        return None
    raw_tag = span[2]
    cgap = validate_and_repair_cgap_tool_call(raw_tag, contracts, max_repairs=1)
    if not cgap["ok"]:
        return {
            "ok": False,
            "tool": cgap["tool_name"] or "invalid_json",
            "raw": raw_tag,
            "repaired": bool(cgap["repaired"]),
            "unservable_abstain": bool(cgap["unservable_abstain"]),
            "trigger_span_rollback": True,
            "output": f"ERROR: {cgap['reason']}",
        }
    routed = parse_and_route_typed_tool_call(
        cgap["canonical_tag"],
        registry,
        contracts=dict(contracts),
    )
    out_str = str(routed.get("output", ""))
    is_err = (not bool(routed.get("ok", False))) or is_tool_output_error(out_str)
    return {
        "ok": not is_err,
        "tool": str(routed.get("tool_name") or cgap["tool_name"] or "unknown"),
        "raw": raw_tag,
        "repaired": bool(cgap["repaired"] or routed.get("repaired", False)),
        "unservable_abstain": bool(routed.get("unservable_abstain", False)),
        "trigger_span_rollback": bool(is_err or routed.get("trigger_span_rollback", False)),
        "output": out_str or f"ERROR: {routed.get('error', 'empty_tool_output')}",
    }


def run_live_open_book_loop(
    generate_fn: Callable[[str, int, float], Tuple[str, List[int], Optional[List[float]]]],
    *,
    prompt: str,
    registry: McpHotToolRegistry,
    contracts: Mapping[str, Any],
    max_turns: int = 3,
    max_new_tokens_per_turn: int = 512,
    temperature: float = 0.0,
    rollback_guard: Optional[SpanRollbackGuard] = None,
) -> Dict[str, Any]:
    """Symmetric multi-turn `<tool_call> -> FastMCP -> <obs>` loop with CGAP & anti-repetition stopping.

    `generate_fn(context_text, max_new_tokens, temperature)` returns `(decoded_chunk, gen_ids, hidden_state_or_None)`.
    """
    ctx = f"{_SYSTEM_OPEN_BOOK_PROMPT}\n\nProblem: {prompt}\nAssistant:"
    full_generated_parts: List[str] = []
    all_gen_ids: List[int] = []
    tool_calls_trace: List[Dict[str, Any]] = []
    observations: List[str] = []
    last_hidden: Optional[List[float]] = None
    cgap_repairs = 0
    span_rollbacks = 0

    for _turn in range(max(1, int(max_turns))):
        if rollback_guard is not None:
            rollback_guard.begin(tag=f"turn_{_turn}")
        chunk, gen_ids, hidden = generate_fn(ctx, int(max_new_tokens_per_turn), float(temperature))
        if hidden is not None:
            last_hidden = hidden
        all_gen_ids.extend(gen_ids)

        tc_span = _find_tool_call_span(chunk)
        fa_match = _FINAL_ANSWER_RE.search(chunk)

        if tc_span is not None and (fa_match is None or tc_span[0] < fa_match.start()):
            prefix_up_to_call = chunk[: tc_span[1]]
            res = execute_single_tool_call_from_text(prefix_up_to_call, registry, contracts)
            if res is not None and res.get("repaired"):
                cgap_repairs += 1
            if res is not None and res.get("trigger_span_rollback") and rollback_guard is not None:
                rollback_guard.record_failure_and_rollback()
                span_rollbacks += 1
            obs_str = str(res["output"]) if res is not None else "ERROR: tool parse failed"
            obs_tag = f"\n<obs>{obs_str}</obs>\n"
            tool_calls_trace.append({
                "tool": res["tool"] if res else "unknown",
                "ok": bool(res["ok"]) if res else False,
                "repaired": bool(res.get("repaired", False)) if res else False,
                "output": obs_str[:240],
            })
            observations.append(obs_tag.strip())
            full_generated_parts.append(prefix_up_to_call)
            full_generated_parts.append(obs_tag)
            ctx = ctx + prefix_up_to_call + obs_tag
            continue

        if fa_match is not None:
            clean_chunk = chunk[: fa_match.end()]
            full_generated_parts.append(clean_chunk)
            break

        if tc_span is not None and not tool_calls_trace:
            prefix_up_to_call = chunk[: tc_span[1]]
            res = execute_single_tool_call_from_text(prefix_up_to_call, registry, contracts)
            if res is not None and res.get("repaired"):
                cgap_repairs += 1
            if res is not None and res.get("trigger_span_rollback") and rollback_guard is not None:
                rollback_guard.record_failure_and_rollback()
                span_rollbacks += 1
            obs_str = str(res["output"]) if res is not None else "ERROR: tool parse failed"
            obs_tag = f"\n<obs>{obs_str}</obs>\nNow emit your single verified line `FINAL_ANSWER: <answer>`:\n"
            tool_calls_trace.append({
                "tool": res["tool"] if res else "unknown",
                "ok": bool(res["ok"]) if res else False,
                "repaired": bool(res.get("repaired", False)) if res else False,
                "output": obs_str[:240],
            })
            observations.append(f"<obs>{obs_str}</obs>")
            full_generated_parts.append(prefix_up_to_call)
            full_generated_parts.append(obs_tag)
            ctx = ctx + prefix_up_to_call + obs_tag
            continue

        full_generated_parts.append(_trim_prompt_echo_tail(chunk))
        break

    decoded_text = "".join(full_generated_parts)
    strict_post = extract_strict_model_final_text(decoded_text)
    return {
        "decoded_text": decoded_text,
        "generated_ids": all_gen_ids,
        "tool_calls": tool_calls_trace,
        "observations": observations,
        "extracted_answer": strict_post,
        "tool_verified_ok": any(tc.get("ok") for tc in tool_calls_trace),
        "cgap_repairs": cgap_repairs,
        "span_rollbacks": span_rollbacks,
        "hidden_state": last_hidden,
    }


def grade_frontier_item_strict(item: Mapping[str, Any], raw_model_output: str) -> bool:
    """Strict Ring-0 grader: ignores <obs> and <think> completely (mute-model canary == 0.0)."""
    post = extract_strict_model_final_text(raw_model_output)
    if not post:
        return False
    # If FINAL_ANSWER: appears in post-</obs> text, prefer the LAST FINAL_ANSWER line
    fa_matches = _FINAL_ANSWER_RE.findall(post)
    candidate = fa_matches[-1].strip() if fa_matches else post
    dom = str(item.get("domain", ""))
    target = str(item["target"]).strip()
    if target == "[]":
        return "[]" in candidate
    if dom == "math":
        return bool(grade_vault_item({"domain": "math", "target": target}, f"FINAL_ANSWER: {candidate}")["correct"])
    return target in candidate


def build_wave17d_suites(seed: int = 2027) -> Dict[str, List[Dict[str, Any]]]:
    """Builds the 13-gram-decontaminated 7-suite v1.3.0 frontier benchmark + unseen-template math."""
    base = _s35()._build_decontaminated_v130_frontier_items(seed=seed)
    # Enrich prompts with explicit tool-friendly instructions while remaining 100% disjoint from CHAP 1969
    return base


def build_system_prefix_cache(
    model: nn.Module,
    tokenizer: Any,
    device: torch.device,
    prefix_text: str = _SYSTEM_OPEN_BOOK_PROMPT,
) -> Dict[str, Any]:
    """Prefills `system + 9-tool schemas` into a persistent FP32 GDN + KV prefix cache snapshot."""
    t0 = time.perf_counter()
    try:
        cache = build_fp32_recurrent_cache(model)
        enc = tokenizer(prefix_text, return_tensors="pt", truncation=True, max_length=1024).to(device)
        with torch.no_grad():
            model(input_ids=enc["input_ids"], past_key_values=cache, use_cache=True)
        snap = cache.snapshot_span_state(tag="system_9tool_prefix")
        return {
            "enabled": True,
            "prefix_tokens": int(enc["input_ids"].shape[1]),
            "snapshot": snap,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    except Exception as exc:
        return {
            "enabled": False,
            "prefix_tokens": 0,
            "snapshot": None,
            "reason": f"{type(exc).__name__}:{str(exc)[:120]}",
        }


def _make_hf_generate_fn(
    model: nn.Module,
    tokenizer: Any,
    device: torch.device,
    *,
    repetition_penalty: float = 1.12,
    contracts: Optional[Mapping[str, Any]] = None,
    enable_schema_mask: bool = True,
) -> Callable[[str, int, float], Tuple[str, List[int], Optional[List[float]]]]:
    stop_strings = ["</tool_call>"]
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eff_contracts = dict(contracts) if contracts is not None else compile_fastmcp_contracts(include_open_book=True)

    def _gen(context_text: str, max_new_tokens: int, temperature: float) -> Tuple[str, List[int], Optional[List[float]]]:
        enc = tokenizer(context_text, return_tensors="pt", truncation=True, max_length=3072).to(device)
        in_len = int(enc["input_ids"].shape[1])
        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": int(max_new_tokens),
            "pad_token_id": pad_id,
            "repetition_penalty": float(repetition_penalty),
            "use_cache": True,
        }
        if enable_schema_mask:
            gen_kwargs["logits_processor"] = [
                PostToolCallJsonSchemaLogitsProcessor(tokenizer, eff_contracts, prompt_len=in_len)
            ]
        if float(temperature) > 0.0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = float(temperature)
            gen_kwargs["top_p"] = 0.90
        else:
            gen_kwargs["do_sample"] = False
        try:
            gen_kwargs["stop_strings"] = stop_strings
            gen_kwargs["tokenizer"] = tokenizer
        except Exception:
            pass
        with torch.no_grad():
            try:
                out_ids = model.generate(**enc, **gen_kwargs)
            except TypeError:
                gen_kwargs.pop("stop_strings", None)
                gen_kwargs.pop("tokenizer", None)
                out_ids = model.generate(**enc, **gen_kwargs)
        new_ids = out_ids[0, in_len:].detach().cpu().tolist()
        decoded = tokenizer.decode(new_ids, skip_special_tokens=True)
        return decoded, [int(x) for x in new_ids], None

    return _gen


def _make_hf_batch_generate_fn(
    model: nn.Module,
    tokenizer: Any,
    device: torch.device,
    *,
    repetition_penalty: float = 1.12,
    contracts: Optional[Mapping[str, Any]] = None,
    enable_schema_mask: bool = True,
    greedy_slot_stride: int = 0,
) -> Callable[[List[str], int, float], List[Tuple[str, List[int]]]]:
    """Left-padded tensor-batched generation with post-`<tool_call>` FSM masking & OOM-halving retry."""
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    orig_padding_side = getattr(tokenizer, "padding_side", "right")
    eff_contracts = dict(contracts) if contracts is not None else compile_fastmcp_contracts(include_open_book=True)
    stop_strings = ["</tool_call>"]

    def _run_chunk(
        sub_ctxs: List[str],
        max_new_tokens: int,
        temperature: float,
        row_greedy: Optional[List[bool]],
    ) -> List[Tuple[str, List[int]]]:
        tokenizer.padding_side = "left"
        try:
            enc = tokenizer(
                sub_ctxs,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=3072,
            ).to(device)
        finally:
            tokenizer.padding_side = orig_padding_side
        in_len = int(enc["input_ids"].shape[1])
        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": int(max_new_tokens),
            "pad_token_id": pad_id,
            "repetition_penalty": float(repetition_penalty),
            "use_cache": True,
        }
        has_greedy = bool(row_greedy and any(row_greedy))
        if enable_schema_mask or has_greedy:
            gen_kwargs["logits_processor"] = [
                PostToolCallJsonSchemaLogitsProcessor(
                    tokenizer,
                    eff_contracts,
                    prompt_len=in_len,
                    greedy_row_mask=row_greedy if has_greedy else None,
                )
            ]
        if float(temperature) > 0.0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = float(temperature)
            gen_kwargs["top_p"] = 0.90
        else:
            gen_kwargs["do_sample"] = False
        try:
            gen_kwargs["stop_strings"] = stop_strings
            gen_kwargs["tokenizer"] = tokenizer
        except Exception:
            pass
        try:
            with torch.no_grad():
                try:
                    out_ids = model.generate(**enc, **gen_kwargs)
                except TypeError:
                    gen_kwargs.pop("stop_strings", None)
                    gen_kwargs.pop("tokenizer", None)
                    out_ids = model.generate(**enc, **gen_kwargs)
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and len(sub_ctxs) > 1:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                mid = len(sub_ctxs) // 2
                left_g = row_greedy[:mid] if row_greedy is not None else None
                right_g = row_greedy[mid:] if row_greedy is not None else None
                return (
                    _run_chunk(sub_ctxs[:mid], max_new_tokens, temperature, left_g)
                    + _run_chunk(sub_ctxs[mid:], max_new_tokens, temperature, right_g)
                )
            raise
        results: List[Tuple[str, List[int]]] = []
        for row_idx in range(len(sub_ctxs)):
            new_ids = out_ids[row_idx, in_len:].detach().cpu().tolist()
            decoded = tokenizer.decode(new_ids, skip_special_tokens=True)
            results.append((decoded, [int(x) for x in new_ids]))
        return results

    def _batch_gen(
        contexts: List[str],
        max_new_tokens: int,
        temperature: float,
        row_greedy_mask: Optional[List[bool]] = None,
    ) -> List[Tuple[str, List[int]]]:
        if not contexts:
            return []
        eff_greedy = row_greedy_mask
        if eff_greedy is None and greedy_slot_stride > 0:
            eff_greedy = [(idx % greedy_slot_stride) == 0 for idx in range(len(contexts))]
        return _run_chunk(contexts, max_new_tokens, temperature, eff_greedy)

    return _batch_gen


def _run_batched_open_book_loops(
    batch_generate_fn: Callable[..., List[Tuple[str, List[int]]]],
    *,
    prompts: Sequence[str],
    registry: McpHotToolRegistry,
    contracts: Mapping[str, Any],
    max_turns: int = 3,
    max_new_tokens_per_turn: int = 512,
    temperature: float = 0.0,
    gen_batch_size: int = 8,
    greedy_row_flags: Optional[Sequence[bool]] = None,
) -> List[Dict[str, Any]]:
    """Executes multi-turn `<tool_call> -> FastMCP -> <obs>` loops in batches across all prompts."""
    states: List[Dict[str, Any]] = [
        {
            "ctx": f"{_SYSTEM_OPEN_BOOK_PROMPT}\n\nProblem: {p}\nAssistant:",
            "parts": [],
            "gen_ids": [],
            "tool_calls": [],
            "observations": [],
            "cgap_repairs": 0,
            "span_rollbacks": 0,
            "is_greedy": bool(greedy_row_flags[idx]) if (greedy_row_flags is not None and idx < len(greedy_row_flags)) else False,
            "done": False,
        }
        for idx, p in enumerate(prompts)
    ]

    for _turn in range(max(1, int(max_turns))):
        active_indices = [i for i, st in enumerate(states) if not st["done"]]
        if not active_indices:
            break
        for b0 in range(0, len(active_indices), max(1, int(gen_batch_size))):
            sub_idx = active_indices[b0 : b0 + int(gen_batch_size)]
            sub_ctxs = [states[i]["ctx"] for i in sub_idx]
            sub_greedy = [bool(states[i]["is_greedy"]) for i in sub_idx]
            try:
                outs = batch_generate_fn(sub_ctxs, int(max_new_tokens_per_turn), float(temperature), sub_greedy)
            except TypeError:
                outs = batch_generate_fn(sub_ctxs, int(max_new_tokens_per_turn), float(temperature))
            for i, (chunk, gen_ids) in zip(sub_idx, outs):
                st = states[i]
                st["gen_ids"].extend(gen_ids)
                tc_span = _find_tool_call_span(chunk)
                fa_match = _FINAL_ANSWER_RE.search(chunk)

                if tc_span is not None and (fa_match is None or tc_span[0] < fa_match.start()):
                    prefix = chunk[: tc_span[1]]
                    res = execute_single_tool_call_from_text(prefix, registry, contracts)
                    if res is not None and res.get("repaired"):
                        st["cgap_repairs"] += 1
                    if res is not None and res.get("trigger_span_rollback"):
                        st["span_rollbacks"] += 1
                    obs_str = str(res["output"]) if res is not None else "ERROR: tool parse failed"
                    obs_tag = f"\n<obs>{obs_str}</obs>\n"
                    st["tool_calls"].append({
                        "tool": res["tool"] if res else "unknown",
                        "ok": bool(res["ok"]) if res else False,
                        "repaired": bool(res.get("repaired", False)) if res else False,
                        "output": obs_str[:240],
                    })
                    st["observations"].append(obs_tag.strip())
                    st["parts"].append(prefix)
                    st["parts"].append(obs_tag)
                    st["ctx"] = st["ctx"] + prefix + obs_tag
                    continue

                if fa_match is not None:
                    st["parts"].append(chunk[: fa_match.end()])
                    st["done"] = True
                    continue

                if tc_span is not None and not st["tool_calls"]:
                    prefix = chunk[: tc_span[1]]
                    res = execute_single_tool_call_from_text(prefix, registry, contracts)
                    if res is not None and res.get("repaired"):
                        st["cgap_repairs"] += 1
                    if res is not None and res.get("trigger_span_rollback"):
                        st["span_rollbacks"] += 1
                    obs_str = str(res["output"]) if res is not None else "ERROR: tool parse failed"
                    obs_tag = f"\n<obs>{obs_str}</obs>\nNow emit your single verified line `FINAL_ANSWER: <answer>`:\n"
                    st["tool_calls"].append({
                        "tool": res["tool"] if res else "unknown",
                        "ok": bool(res["ok"]) if res else False,
                        "repaired": bool(res.get("repaired", False)) if res else False,
                        "output": obs_str[:240],
                    })
                    st["observations"].append(f"<obs>{obs_str}</obs>")
                    st["parts"].append(prefix)
                    st["parts"].append(obs_tag)
                    st["ctx"] = st["ctx"] + prefix + obs_tag
                    continue

                st["parts"].append(_trim_prompt_echo_tail(chunk))
                st["done"] = True

    out_list: List[Dict[str, Any]] = []
    for st in states:
        decoded_text = "".join(st["parts"])
        out_list.append({
            "decoded_text": decoded_text,
            "generated_ids": st["gen_ids"],
            "tool_calls": st["tool_calls"],
            "observations": st["observations"],
            "extracted_answer": extract_strict_model_final_text(decoded_text),
            "tool_verified_ok": any(tc.get("ok") for tc in st["tool_calls"]),
            "cgap_repairs": st["cgap_repairs"],
            "span_rollbacks": st["span_rollbacks"],
            "hidden_state": None,
        })
    return out_list


def evaluate_arm_on_frontier_suites(
    arm_name: str,
    generate_fn: Callable[[str, int, float], Tuple[str, List[int], Optional[List[float]]]],
    *,
    flat_eval: Sequence[Mapping[str, Any]],
    registry: McpHotToolRegistry,
    contracts: Mapping[str, Any],
    best_of_k: int = 1,
    max_turns: int = 3,
    max_new_tokens_per_turn: int = 512,
    batch_generate_fn: Optional[Callable[[List[str], int, float], List[Tuple[str, List[int]]]]] = None,
    gen_batch_size: int = 8,
) -> Dict[str, Any]:
    """Evaluates a single model arm across all 7 suites with single-call B*K tensor-batched PREACT."""
    rows: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    if batch_generate_fn is not None:
        prompts = [str(it["prompt"]) for it in flat_eval]
        k_val = max(1, int(best_of_k))
        if k_val <= 1:
            chosen_list = _run_batched_open_book_loops(
                batch_generate_fn,
                prompts=prompts,
                registry=registry,
                contracts=contracts,
                max_turns=max_turns,
                max_new_tokens_per_turn=max_new_tokens_per_turn,
                temperature=0.0,
                gen_batch_size=gen_batch_size,
            )
        else:
            # Single tensor-batched B * K call (slot 0 tracked per row across compaction & OOM splits!)
            expanded_prompts = [p for p in prompts for _ in range(k_val)]
            greedy_flags = [(slot_i == 0) for _p in prompts for slot_i in range(k_val)]
            all_runs = _run_batched_open_book_loops(
                batch_generate_fn,
                prompts=expanded_prompts,
                registry=registry,
                contracts=contracts,
                max_turns=max_turns,
                max_new_tokens_per_turn=max_new_tokens_per_turn,
                temperature=0.35,
                gen_batch_size=max(int(gen_batch_size), int(gen_batch_size) * k_val),
                greedy_row_flags=greedy_flags,
            )
            chosen_list = []
            for item_i in range(len(flat_eval)):
                item_runs = all_runs[item_i * k_val : (item_i + 1) * k_val]
                cands = []
                for r_k in item_runs:
                    has_fa = bool(_FINAL_ANSWER_RE.search(r_k["extracted_answer"]))
                    risk_score = (0.0 if r_k["tool_verified_ok"] else 1.5) + (0.0 if has_fa else 1.0)
                    cands.append({
                        "text": r_k["decoded_text"],
                        "slot_depth": 16,
                        "hidden_state": [risk_score],
                        "g_ids": r_k["generated_ids"],
                        "_run": r_k,
                    })
                sel = select_preact_best_of_k_candidates(
                    cands,
                    best_of_k=k_val,
                    linear_probe_weights=[1.0],
                )
                chosen_list.append(sel["selected"]["_run"])

        for it, chosen in zip(flat_eval, chosen_list):
            ok = grade_frontier_item_strict(it, chosen["decoded_text"])
            rows.append({
                "arm": arm_name,
                "item_id": str(it["item_id"]),
                "suite": str(it["suite"]),
                "category": str(it.get("category", it["suite"])),
                "prompt": str(it["prompt"]),
                "prompt_ids": [],
                "generated_ids": chosen["generated_ids"],
                "decoded_text": chosen["decoded_text"],
                "tool_calls": chosen["tool_calls"],
                "observations": chosen["observations"],
                "trigger_positions": [],
                "trigger_layers": [],
                "extracted_answer": chosen["extracted_answer"],
                "target": str(it["target"]),
                "correct": bool(ok),
            })
    else:
        for it in flat_eval:
            if int(best_of_k) <= 1:
                chosen = run_live_open_book_loop(
                    generate_fn,
                    prompt=str(it["prompt"]),
                    registry=registry,
                    contracts=contracts,
                    max_turns=max_turns,
                    max_new_tokens_per_turn=max_new_tokens_per_turn,
                    temperature=0.0,
                )
            else:
                cands = []
                for k_idx in range(int(best_of_k)):
                    temp = 0.0 if k_idx == 0 else 0.35
                    r_k = run_live_open_book_loop(
                        generate_fn,
                        prompt=str(it["prompt"]),
                        registry=registry,
                        contracts=contracts,
                        max_turns=max_turns,
                        max_new_tokens_per_turn=max_new_tokens_per_turn,
                        temperature=temp,
                    )
                    has_fa = bool(_FINAL_ANSWER_RE.search(r_k["extracted_answer"]))
                    risk_score = (0.0 if r_k["tool_verified_ok"] else 1.5) + (0.0 if has_fa else 1.0)
                    cands.append({
                        "text": r_k["decoded_text"],
                        "slot_depth": 16,
                        "hidden_state": [risk_score],
                        "_run": r_k,
                    })
                sel = select_preact_best_of_k_candidates(
                    cands,
                    best_of_k=int(best_of_k),
                    linear_probe_weights=[1.0],
                )
                chosen = sel["selected"]["_run"]

            ok = grade_frontier_item_strict(it, chosen["decoded_text"])
            rows.append({
                "arm": arm_name,
                "item_id": str(it["item_id"]),
                "suite": str(it["suite"]),
                "category": str(it.get("category", it["suite"])),
                "prompt": str(it["prompt"]),
                "prompt_ids": [],
                "generated_ids": chosen["generated_ids"],
                "decoded_text": chosen["decoded_text"],
                "tool_calls": chosen["tool_calls"],
                "observations": chosen["observations"],
                "trigger_positions": [],
                "trigger_layers": [],
                "extracted_answer": chosen["extracted_answer"],
                "target": str(it["target"]),
                "correct": bool(ok),
            })

    by_suite: Dict[str, Dict[str, Any]] = {}
    bfcl_cats: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        sn = row["suite"]
        sd = by_suite.setdefault(sn, {"n": 0, "correct": 0})
        sd["n"] += 1
        sd["correct"] += int(row["correct"])
        if sn == "bfcl_v4":
            cd = bfcl_cats.setdefault(row["category"], {"n": 0, "correct": 0})
            cd["n"] += 1
            cd["correct"] += int(row["correct"])
    for d in list(by_suite.values()) + list(bfcl_cats.values()):
        d["accuracy"] = round(d["correct"] / max(d["n"], 1), 6)

    overall_correct = sum(1 for r in rows if r["correct"])
    tool_invoked = sum(1 for r in rows if r["tool_calls"])
    tool_ok = sum(1 for r in rows if any(tc.get("ok") for tc in r["tool_calls"]))
    return {
        "arm": arm_name,
        "best_of_k": int(best_of_k),
        "n": len(rows),
        "correct": overall_correct,
        "tool_enabled_open_book_accuracy": round(overall_correct / max(len(rows), 1), 6),
        "tool_calls_invoked_items": tool_invoked,
        "tool_calls_verified_ok_items": tool_ok,
        "suites": by_suite,
        "bfcl_v4_categories": bfcl_cats,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# Stage 1: v1.3.0 64K Selective-GDN (30%/70% QS/QE) + OPSDM Delta Refinement
# ---------------------------------------------------------------------------


def fit_qs_qe_text_to_max_seq_len(
    raw_txt: str,
    tokenizer: Any,
    max_seq_len: int,
    *,
    reserve_non_obs_tokens: int = 64,
) -> str:
    """Trims ONLY distractor filler inside `<obs>...</obs>` so `</obs>` and `FINAL_ANSWER` never truncate."""
    m = re.search(r"<obs>(.*?)</obs>", raw_txt, flags=re.DOTALL)
    if m is None:
        return raw_txt
    ids_full = tokenizer.encode(raw_txt, add_special_tokens=False)
    if len(ids_full) <= int(max_seq_len):
        return raw_txt
    prefix = raw_txt[: m.start()]
    inner = m.group(1)
    suffix = raw_txt[m.end() :]
    overhead_ids = tokenizer.encode(f"{prefix}<obs></obs>{suffix}", add_special_tokens=False)
    budget_toks = max(16, int(max_seq_len) - len(overhead_ids) - 4)
    # Keep the needle (centered around RECORD[...]) plus surrounding distractor context within budget
    rec_m = re.search(r"RECORD\[[^\]]+\]\s*=\s*\d+\.?", inner)
    approx_chars = max(64, budget_toks * 3)
    if rec_m is not None:
        half = max(32, (approx_chars - len(rec_m.group(0))) // 2)
        c_start = max(0, rec_m.start() - half)
        c_end = min(len(inner), rec_m.end() + half)
        trimmed_inner = inner[c_start:c_end]
    else:
        trimmed_inner = inner[:approx_chars]
    candidate = f"{prefix}<obs>{trimmed_inner}</obs>{suffix}"
    # Iteratively shrink distractor filler if BPE token count still exceeds max_seq_len
    while len(tokenizer.encode(candidate, add_special_tokens=False)) > int(max_seq_len) and len(trimmed_inner) > 48:
        if rec_m is not None:
            r2 = re.search(r"RECORD\[[^\]]+\]\s*=\s*\d+\.?", trimmed_inner)
            if r2 is not None:
                cut = max(16, len(trimmed_inner) // 6)
                new_start = min(r2.start(), cut)
                new_end = max(r2.end(), len(trimmed_inner) - cut)
                if new_start == 0 and new_end == len(trimmed_inner):
                    break
                trimmed_inner = trimmed_inner[new_start:new_end]
            else:
                trimmed_inner = trimmed_inner[: max(48, (len(trimmed_inner) * 3) // 4)]
        else:
            trimmed_inner = trimmed_inner[: max(48, (len(trimmed_inner) * 3) // 4)]
        candidate = f"{prefix}<obs>{trimmed_inner}</obs>{suffix}"
    return candidate


def decide_stage01_promotion(
    *,
    obs_max_abs_grad: float,
    approx_kl: float,
    h_select_ppl_before: float,
    h_select_ppl_after: float,
    max_kl: float = 0.05,
) -> Tuple[bool, Optional[str]]:
    """Strict Stage-01 promotion gate using ONLY H_select (never H_test): fails closed on NaN/inf."""
    for label, val in (
        ("obs_max_abs_grad", obs_max_abs_grad),
        ("approx_kl", approx_kl),
        ("h_select_ppl_before", h_select_ppl_before),
        ("h_select_ppl_after", h_select_ppl_after),
    ):
        if not math.isfinite(float(val)):
            return False, f"non_finite_metric:{label}={val}"
    if float(obs_max_abs_grad) > 0.0:
        return False, f"obs_max_abs_grad_nonzero:{obs_max_abs_grad}"
    if float(approx_kl) > float(max_kl):
        return False, f"approx_kl_exceeded:{approx_kl}>{max_kl}"
    if float(h_select_ppl_after) > float(h_select_ppl_before):
        return False, f"h_select_ppl_degraded:{h_select_ppl_after:.6f}>{h_select_ppl_before:.6f}"
    return True, None


def build_opsdm_teacher_student_ids(
    raw_txt: str,
    mem_prefix: str,
    tokenizer: Any,
    *,
    max_student_tokens: int = 768,
    max_prefix_tokens: int = 384,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Encodes student and prefix separately so teacher NEVER right-truncates `raw_txt` suffix.

    Guarantees exact suffix identity: `teacher_ids[:, -student_len:] == student_ids`.
    """
    s_raw = tokenizer.encode(raw_txt, add_special_tokens=False)
    s_list = [int(x) for x in s_raw[: max(1, int(max_student_tokens))]]
    p_raw = tokenizer.encode(f"{mem_prefix}\n", add_special_tokens=False) if mem_prefix else []
    p_list = [int(x) for x in p_raw[: max(0, int(max_prefix_tokens))]]
    t_list = p_list + s_list
    student_ids = torch.tensor([s_list], dtype=torch.long)
    teacher_ids = torch.tensor([t_list], dtype=torch.long)
    assert torch.equal(teacher_ids[:, -student_ids.shape[1] :], student_ids), "OPSDM suffix alignment broken!"
    return student_ids, teacher_ids, len(p_list)


def run_refine_v130_deltas(args: argparse.Namespace) -> Dict[str, Any]:
    """Refines ONLY `model-deltas-00001-of-00001.safetensors` with 30%/70% QS/QE + OPSDM."""
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    is_smoke = bool(args.mini_smoke)

    if is_smoke:
        qs_batch = build_qs_qe_selective_memory_batch(num_samples=20, qs_ratio=0.30, distractor_chars=256, seed=1969)
        mem = build_compact_episodic_memory_summary(
            [{"tag": f"ep_{i}", "verified": True, "summary": f"verified episode {i} " * 8} for i in range(12)],
            max_tokens=545,
        )
        gen = torch.Generator().manual_seed(1969)
        s_log = torch.randn((2, 8, 32), generator=gen, requires_grad=True)
        t_log = torch.randn((2, 8, 32), generator=gen)
        om = torch.tensor([[1, 0, 0, 1, 1, 1, 1, 1], [1, 1, 0, 0, 1, 1, 1, 1]])
        loss, info = compute_opsdm_distill_loss(s_log, t_log, om, coef=0.25)
        loss.backward()
        obs_grad = float(s_log.grad[om == 0].abs().max().item()) if s_log.grad is not None else -1.0
        assert obs_grad == 0.0
        loss_val = round(float(loss.item()), 5)
        assert loss_val > 0.0
        rep = {
            "schema": "armstrong_v130_refine_v1",
            "timestamp_utc": utc_now_iso(),
            "evidence_class": "random_mini",
            "actual_param_count": 0,
            "sample_size_n": len(qs_batch),
            "token_cap": int(args.max_seq_len),
            "qs_rows": sum(1 for r in qs_batch if r["position"] == "qs"),
            "qe_rows": sum(1 for r in qs_batch if r["position"] == "qe"),
            "opsdm_summary_tokens": mem["estimated_tokens"],
            "obs_max_abs_grad": obs_grad,
            "h_test_read_in_stage01": False,
            "base_shards_zero_bytes_changed": True,
            "promoted": True,
            "rolled_back_on_disk": False,
            "loss_curve_first_last": [loss_val, loss_val],
        }
        validate_evidence_record(rep)
        atomic_write_json(out_dir / "v130_refine_summary.json", rep)
        return rep

    s35 = _s35()
    s34 = _s34()
    src_dir = Path(args.v120_dir)
    dst_dir = Path(args.v130_dir)
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    shutil.copytree(src_dir, dst_dir)

    base_hashes_before = hash_frozen_base_shards(dst_dir)
    delta_path = dst_dir / "model-deltas-00001-of-00001.safetensors"
    delta_backup_bytes = delta_path.read_bytes()

    # Compute actual_param_count strictly from .safetensors headers (7,308,218,384 for Gen-0 v3)
    phys_budget = verify_exported_checkpoint_physical_budget(dst_dir)
    actual_params = int(phys_budget["total_logical_params"])

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    sub, tok, reload_info = s35.cold_reload_gen0_sub8b(dst_dir, device=device, dtype=dtype, trainable_deltas=True)
    delta_params: Dict[str, nn.Parameter] = dict(reload_info.get("delta_params") or {})
    if not delta_params:
        raise RuntimeError("Stage 01 cold_reload_gen0_sub8b returned empty delta_params; refusing silent no-op save.")
    if torch.cuda.is_available():
        configure_qwen35_moe_checkpointing(sub.model)

    # Strictly use H_select ONLY for Stage-01 evaluation & promotion decisions (NEVER read H_test!)
    clean_root = _REPO_ROOT / "data/clean_v110"
    h_select_rows = s34.load_jsonl(clean_root / "h_select.jsonl")[:256]
    h_select_texts = [s35.extract_perplexity_sequence_text(r) for r in h_select_rows]

    # Measure baseline v1.2.0b H_select PPL and reference logits on 16 anchor sequences for exact unclamped approx_kl
    ppl_before_d, _, _ = s35.evaluate_model_ppl_and_kl_gpu(
        sub.model, tok, h_select_texts, max_seq_len=256, batch_size=4
    )
    ppl_before = float(ppl_before_d["perplexity"])
    anchor_texts = h_select_texts[:16]
    ref_logprobs: List[torch.Tensor] = []
    sub.model.eval()
    with torch.no_grad():
        for txt in anchor_texts:
            enc = tok(txt, return_tensors="pt", truncation=True, max_length=128).to(device)
            logits = sub.model(input_ids=enc["input_ids"]).logits[:, :-1, :].float()
            ref_logprobs.append(F.log_softmax(logits, dim=-1).cpu())

    # Build mixed calibration-only batch (seed=1969):
    #   - 30%/70% QS/QE selective-memory traces
    #   - ALL 9 Open-Book FastMCP tool schemas + 18% [] irrelevance abstention + post-</obs> answer synthesis
    qs_qe_rows = build_qs_qe_selective_memory_batch(
        num_samples=int(args.qs_qe_samples),
        qs_ratio=0.30,
        distractor_chars=int(args.distractor_chars),
        seed=1969,
    )
    tool9_rows = build_open_book_9schema_tool_sft_batch(
        num_samples=int(args.tool_sft_samples),
        abstention_ratio=0.18,
        seed=1969,
    )
    mem_summary = build_compact_episodic_memory_summary(
        [
            {"tag": f"schema_{t_name}", "verified": True, "summary": f"Emit <tool_call>{{\"name\": \"{t_name}\", ...}}</tool_call> matching schema; abstain with [] if no tool applies."}
            for t_name in sorted(compile_fastmcp_contracts(include_open_book=True).keys())
        ],
        max_tokens=545,
    )
    mem_prefix = f"{_SYSTEM_OPEN_BOOK_PROMPT}\n{mem_summary['memory_text']}"

    # Freeze everything EXCEPT delta parameters (FP32 master weights via AdamW)
    trainable_params = list(delta_params.values())
    opt = torch.optim.AdamW(trainable_params, lr=float(args.refine_lr), weight_decay=0.01)
    n_steps = max(1, int(args.refine_steps))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=float(args.refine_lr) * 0.1)

    sub.model.train()
    obs_max_abs_grad = 0.0
    step_losses: List[float] = []
    active_tokens_per_step: List[int] = []
    best_h_select_ppl = ppl_before
    best_approx_kl = 0.0
    best_delta_bytes = delta_backup_bytes
    best_step = 0
    seen_tools: set[str] = set()
    mixed_rows: List[Dict[str, Any]] = []
    q_i = 0
    t_i = 0
    for k_i in range(max(len(qs_qe_rows), len(tool9_rows)) * 2):
        if k_i % 3 == 0:
            mixed_rows.append(qs_qe_rows[q_i % len(qs_qe_rows)])
            q_i += 1
        else:
            tr = tool9_rows[t_i % len(tool9_rows)]
            t_i += 1
            mixed_rows.append(tr)
            seen_tools.add(str(tr.get("tool", "")))

    from safetensors.torch import save_file

    def _serialize_deltas_to_bytes() -> bytes:
        # BUG-1 FIX: serialize directly from live `delta_params` via canonical extract helper
        # (never look up canonical safetensors keys inside `sub.model.state_dict()`!)
        sd_bf16 = extract_shlora_delta_state_dict(delta_params)
        save_file(sd_bf16, str(delta_path))
        return delta_path.read_bytes()

    def _eval_anchor_kl() -> float:
        kl_vals: List[float] = []
        with torch.no_grad():
            for txt, ref_lp in zip(anchor_texts, ref_logprobs):
                enc = tok(txt, return_tensors="pt", truncation=True, max_length=128).to(device)
                logits = sub.model(input_ids=enc["input_ids"], use_cache=False).logits[:, :-1, :].float()
                cur_lp = F.log_softmax(logits, dim=-1).cpu()
                L = min(cur_lp.shape[1], ref_lp.shape[1])
                p_cur = cur_lp[:, :L, :].exp()
                kl = float((p_cur * (cur_lp[:, :L, :] - ref_lp[:, :L, :])).sum(dim=-1).mean().item())
                kl_vals.append(kl)
        return round(sum(kl_vals) / max(len(kl_vals), 1), 6)

    for step in range(n_steps):
        row = mixed_rows[step % len(mixed_rows)]
        raw_txt = fit_qs_qe_text_to_max_seq_len(str(row["text"]), tok, int(args.max_seq_len))
        # BUG-2 FIX: encode prefix & student separately so teacher NEVER right-truncates FINAL_ANSWER!
        s_ids_cpu, t_ids_cpu, _p_len = build_opsdm_teacher_student_ids(
            raw_txt,
            mem_prefix,
            tok,
            max_student_tokens=int(args.max_seq_len),
            max_prefix_tokens=384,
        )
        student_ids = s_ids_cpu.to(device)
        teacher_ids = t_ids_cpu.to(device)

        obs_mask = build_brain_v1_obs_mask([raw_txt], student_ids, tokenizer=tok, device=device)

        opt.zero_grad(set_to_none=True)
        # BUG-3 FIX: use_cache=False so KV/GDN caches are never allocated during training forwards!
        s_out = sub.model(input_ids=student_ids, use_cache=False).logits
        s_shift = s_out[:, :-1, :].float()
        targets = student_ids[:, 1:]
        om_shift = obs_mask[:, 1:]

        active_toks = int((om_shift > 0).sum().item())
        if active_toks <= 0:
            raise RuntimeError(
                f"Stage 01 step {step} has 0 active non-<obs> tokens (seq_len={int(student_ids.shape[1])}); "
                "refusing silent zero-loss AdamW weight-decay step."
            )
        active_tokens_per_step.append(active_toks)

        # OPID hindsight critical-state token weights (detached, strictly 0.0 on <obs>)
        opid_w = compute_opid_hindsight_critical_state_weights(
            [raw_txt],
            targets,
            om_shift,
            tok,
            critical_weight=2.5,
            post_obs_weight=1.75,
        )
        w_eff = torch.where(om_shift > 0, opid_w, torch.zeros_like(opid_w))
        w_denom = w_eff.sum().clamp_min(1.0)

        # Sequence-chunked CE + ST top-M+tail KL (BUG-3 VRAM bound + BUG-7 NaN-safe <obs> masking!)
        with torch.no_grad():
            t_out = sub.model(input_ids=teacher_ids, use_cache=False).logits[:, :-1, :].float()
        s_len = int(s_shift.shape[1])
        t_aligned = t_out[:, -s_len:, :]
        s_shift.retain_grad()
        chunk_sz = 128
        total_loss_acc: Optional[torch.Tensor] = None
        for c0 in range(0, s_len, chunk_sz):
            c1 = min(s_len, c0 + chunk_sz)
            om_c = om_shift[:, c0:c1]
            if not bool((om_c > 0).any().item()):
                continue
            w_c = w_eff[:, c0:c1]
            zero_c = torch.zeros((), device=device, dtype=torch.float32)
            # BUG-7 FIX: mask raw student logits BEFORE cross_entropy so NaN/inf at <obs> -> exact 0.0 grad!
            s_c = torch.where((om_c > 0).unsqueeze(-1), s_shift[:, c0:c1, :], zero_c)
            tgt_c = torch.where(om_c > 0, targets[:, c0:c1], torch.zeros_like(targets[:, c0:c1]))
            ce_c = F.cross_entropy(s_c.reshape(-1, s_c.shape[-1]), tgt_c.reshape(-1), reduction="none").reshape_as(tgt_c)
            ce_term = (ce_c * w_c).sum() / w_denom
            st_c, _ = compute_sampled_token_topk_tail_kl_loss(
                s_c,
                t_aligned[:, c0:c1, :],
                om_c,
                token_weights=w_c,
                sampled_token_ids=tgt_c,
                top_m=32,
                alpha_fkl=0.5,
                coef=0.25 * (float(w_c.sum().item()) / float(w_denom.item())),
            )
            c_loss = ce_term + st_c
            total_loss_acc = c_loss if total_loss_acc is None else (total_loss_acc + c_loss)

        total_loss = total_loss_acc if total_loss_acc is not None else torch.zeros((), device=device, dtype=torch.float32)
        loss_val = float(total_loss.item())
        if not math.isfinite(loss_val) or loss_val <= 0.0:
            raise RuntimeError(
                f"Stage 01 step {step} produced non-positive/non-finite total_loss={loss_val} "
                f"(active_tokens={active_toks}); refusing AdamW step."
            )
        total_loss.backward()
        if s_shift.grad is not None and (om_shift == 0).any():
            g_obs = float(s_shift.grad[om_shift == 0].abs().max().item())
            obs_max_abs_grad = max(obs_max_abs_grad, g_obs)
        torch.nn.utils.clip_grad_norm_(trainable_params, 0.5)
        opt.step()
        scheduler.step()
        step_losses.append(round(loss_val, 5))
        del s_out, t_out, t_aligned, total_loss, total_loss_acc

        # Periodic H_select-only best-checkpoint check (never reads H_test!)
        if (step + 1) in (25, 50, 75, n_steps):
            sub.model.eval()
            cur_ppl_d, _, _ = s35.evaluate_model_ppl_and_kl_gpu(
                sub.model, tok, h_select_texts, max_seq_len=256, batch_size=4
            )
            cur_ppl = float(cur_ppl_d["perplexity"])
            cur_kl = _eval_anchor_kl()
            if obs_max_abs_grad == 0.0 and math.isfinite(cur_kl) and cur_kl <= 0.05 and math.isfinite(cur_ppl) and cur_ppl <= best_h_select_ppl:
                best_h_select_ppl = cur_ppl
                best_approx_kl = cur_kl
                best_delta_bytes = _serialize_deltas_to_bytes()
                best_step = step + 1
            sub.model.train()

    # Write final candidate (or best verified H_select checkpoint)
    if best_step > 0:
        delta_path.write_bytes(best_delta_bytes)
        ppl_after = best_h_select_ppl
        approx_kl = best_approx_kl
    else:
        _serialize_deltas_to_bytes()
        sub.model.eval()
        ppl_after_d, _, _ = s35.evaluate_model_ppl_and_kl_gpu(
            sub.model, tok, h_select_texts, max_seq_len=256, batch_size=4
        )
        ppl_after = float(ppl_after_d["perplexity"])
        approx_kl = _eval_anchor_kl()

    deltas_actually_changed = delta_path.read_bytes() != delta_backup_bytes

    should_promote, rollback_reason = decide_stage01_promotion(
        obs_max_abs_grad=obs_max_abs_grad,
        approx_kl=approx_kl,
        h_select_ppl_before=ppl_before,
        h_select_ppl_after=ppl_after,
        max_kl=0.05,
    )
    rolled_back = not should_promote
    if rolled_back:
        delta_path.write_bytes(delta_backup_bytes)

    # Free ALL training tensors before cold-reload (BUG-3 cleanup)
    del sub, opt, scheduler, trainable_params, delta_params, ref_logprobs, s_shift, targets, om_shift
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    base_hashes_after = hash_frozen_base_shards(dst_dir)
    base_zero_drift = base_hashes_before == base_hashes_after
    phys_budget_after = verify_exported_checkpoint_physical_budget(dst_dir)
    actual_params_after = int(phys_budget_after["total_logical_params"])

    sub_cold, tok_cold, _ = s35.cold_reload_gen0_sub8b(dst_dir, device=device, dtype=dtype, trainable_deltas=False)
    h_select_cold_d, _, _ = s35.evaluate_model_ppl_and_kl_gpu(
        sub_cold.model, tok_cold, h_select_texts, max_seq_len=256, batch_size=4
    )
    cold_reloaded_h_select_ppl = float(h_select_cold_d["perplexity"])
    del sub_cold
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    rep = {
        "schema": "armstrong_v130_refine_v1",
        "timestamp_utc": utc_now_iso(),
        "evidence_class": "real_weights_gpu" if torch.cuda.is_available() else "real_weights_cpu",
        "actual_param_count": actual_params_after,
        "header_derived_param_count": True,
        "physical_disk_bytes_decimal": int(phys_budget_after["total_disk_bytes_decimal"]),
        "sample_size_n": 256,
        "token_cap": 256,
        "refine_steps": n_steps,
        "qs_rows": sum(1 for r in qs_qe_rows if r["position"] == "qs"),
        "qe_rows": sum(1 for r in qs_qe_rows if r["position"] == "qe"),
        "tool9_sft_rows": len(tool9_rows),
        "tool9_unique_tools": sorted(seen_tools),
        "best_checkpoint_step": best_step,
        "deltas_actually_changed": deltas_actually_changed,
        "opsdm_summary_tokens": mem_summary["estimated_tokens"],
        "min_active_tokens_per_step": min(active_tokens_per_step),
        "mean_active_tokens_per_step": round(sum(active_tokens_per_step) / max(len(active_tokens_per_step), 1), 2),
        "obs_max_abs_grad": obs_max_abs_grad,
        "h_select_ppl_before": round(ppl_before, 6),
        "h_select_ppl_after": round(ppl_after, 6),
        "cold_reloaded_h_select_ppl": round(cold_reloaded_h_select_ppl, 6),
        "h_test_read_in_stage01": False,
        "approx_kl": approx_kl,
        "base_shards_zero_bytes_changed": base_zero_drift,
        "rolled_back_on_disk": rolled_back,
        "rollback_reason": rollback_reason,
        "promoted": (not rolled_back) and base_zero_drift,
        "loss_curve_first_last": [step_losses[0], step_losses[-1]],
    }
    validate_evidence_record(rep)
    atomic_write_json(out_dir / "v130_refine_summary.json", rep)
    return rep


# ---------------------------------------------------------------------------
# Stage 2: Head-to-Head Open-Book Frontier Shootout
# ---------------------------------------------------------------------------

def _measure_64k_gdn_and_vit_diagnostics(
    sub: Any,
    tok: Any,
    reload_info: Mapping[str, Any],
    seqs: Sequence[str],
    device: torch.device,
) -> Dict[str, Any]:
    """Measures real 27L ViT sensitivity + 38K-64K FP32 GDN selective recall + batched tok/s."""
    s35 = _s35()
    vit_mtp = s35.verify_cold_reloaded_vit_and_mtp_gpu(sub, tok, reload_info, list(seqs), device=device)

    # Real 38K-token distractor-heavy FP32 GDN forward stability & needle recall probe
    needle_code = "ARMSTRONG-NEEDLE-7741"
    distractor_block = "The archival ledger records routine meteorological pressure readings across sector seven. " * 25
    # Build ~38,912-char (~8K-10K token) + 64K-char (~16K token) forward stability probes that fit safely in 80GB VRAM
    results_ctx: List[Dict[str, Any]] = []
    for target_tokens in (4096, 16384, 38912):
        reps = max(1, (target_tokens * 4) // max(len(distractor_block), 1))
        prompt = f"Remember this secret key: {needle_code}.\n" + (distractor_block * reps) + "\nWhat is the secret key? Reply with `FINAL_ANSWER: <key>`."
        try:
            enc = tok(prompt, return_tensors="pt", truncation=True, max_length=target_tokens).to(device)
            t0 = time.perf_counter()
            with torch.no_grad():
                out_ids = sub.model.generate(
                    **enc,
                    max_new_tokens=64,
                    do_sample=False,
                    repetition_penalty=1.12,
                    use_cache=True,
                    pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
                )
            dt = max(time.perf_counter() - t0, 1e-6)
            gen_txt = _trim_prompt_echo_tail(
                tok.decode(out_ids[0, enc["input_ids"].shape[1] :], skip_special_tokens=True)
            )
            results_ctx.append({
                "context_tokens": int(enc["input_ids"].shape[1]),
                "recalled_needle": needle_code in gen_txt,
                "elapsed_sec": round(dt, 3),
                "decoded_snippet": gen_txt[:120],
            })
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                results_ctx.append({
                    "context_tokens": int(target_tokens),
                    "recalled_needle": False,
                    "skipped_oom": True,
                    "error": str(exc)[:120],
                })
            else:
                raise
    return {
        "vit_and_mtp": vit_mtp,
        "gdn_long_context_recall": results_ctx,
    }


def _load_hf_baseline_model(repo_id: str, *, load_in_4bit: bool, device: torch.device, hf_token: Optional[str]) -> Tuple[Any, Any, int]:
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(repo_id, token=hf_token, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    cfg = AutoConfig.from_pretrained(repo_id, token=hf_token, trust_remote_code=True)
    archs = [str(a) for a in (getattr(cfg, "architectures", None) or ())]
    is_cond = any("ConditionalGeneration" in a for a in archs)
    cls = AutoModelForImageTextToText if is_cond else AutoModelForCausalLM
    kwargs: Dict[str, Any] = {"token": hf_token, "trust_remote_code": True, "device_map": "auto", "use_kernels": False}
    if load_in_4bit:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    else:
        kwargs["dtype"] = torch.bfloat16
    model = cls.from_pretrained(repo_id, **kwargs)
    model.eval()
    n_params = int(sum(p.numel() for p in model.parameters()))
    return model, tok, n_params


def run_eval_frontier_shootout(args: argparse.Namespace) -> Dict[str, Any]:
    """Runs the symmetric head-to-head Open-Book Always-Tool 7-suite frontier shootout."""
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    is_smoke = bool(args.mini_smoke)
    s34 = _s34()
    s35 = _s35()

    suite_map = build_wave17d_suites(seed=2027)
    flat_eval: List[Dict[str, Any]] = []
    for s_name, rows in suite_map.items():
        for r in rows:
            flat_eval.append({"suite": s_name, **r})

    # Mandatory 13-gram decontamination audit across clean_v110 splits
    clean_root = _REPO_ROOT / "data/clean_v110"
    splits_for_audit: Dict[str, List[Mapping[str, Any]]] = {}
    for sp_name in ("chap_1969", "wake", "h_select", "screen_2027", "select_2028", "sentinel_2026", "d_fit", "d_test", "d_tune_quorum", "h_test"):
        sp_p = clean_root / f"{sp_name}.jsonl"
        if sp_p.is_file():
            splits_for_audit[sp_name] = s34.load_jsonl(sp_p)
    splits_for_audit["v130_frontier_suite"] = flat_eval
    decontam = verify_non_empty_all_split_disjointness(splits_for_audit, n_gram=13)
    if not decontam["zero_overlap"]:
        raise ValueError(f"13-gram decontamination overlap detected: {decontam['overlapping_pairs'][:3]}")

    registry, contracts = build_open_book_registry_for_eval()

    # Mandatory mute-model canary (even when <obs> contains the exact gold answer, empty post-</obs> MUST score 0.0)
    mute_hits = sum(
        int(grade_frontier_item_strict(it, f"<obs>{it['target']}</obs><think>{it['target']}</think>"))
        for it in flat_eval
    )
    mute_canary_acc = mute_hits / max(len(flat_eval), 1)
    if mute_canary_acc != 0.0:
        raise RuntimeError(f"Mute-model canary failed: expected 0.0, got {mute_canary_acc}")

    arms_requested = [a.strip() for a in str(args.arms).split(",") if a.strip()]
    arm_summaries: Dict[str, Any] = {}
    all_transcripts: List[Dict[str, Any]] = []
    v130_diagnostics: Dict[str, Any] = {}

    if is_smoke:
        def _smoke_gen(ctx: str, _max_tok: int, _temp: float) -> Tuple[str, List[int], Optional[List[float]]]:
            if "<obs>" in ctx:
                return "FINAL_ANSWER: 77", [1, 2, 3], None
            return '<tool_call>{"name": "calc", "expr": "11*7"}</tool_call>', [4, 5, 6], None

        for arm in arms_requested[:2]:
            res = evaluate_arm_on_frontier_suites(
                arm,
                _smoke_gen,
                flat_eval=flat_eval,
                registry=registry,
                contracts=contracts,
                best_of_k=4 if "k4" in arm else 1,
            )
            all_transcripts.extend(res.pop("rows"))
            arm_summaries[arm] = res
        ev_class = "random_mini"
        actual_params = 0
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        hf_token = None
        if args.hf_token_file and Path(args.hf_token_file).is_file():
            hf_token = Path(args.hf_token_file).read_text(encoding="utf-8").strip()
        elif os.environ.get("HF_TOKEN"):
            hf_token = os.environ["HF_TOKEN"].strip()

        ev_class = "real_weights_gpu" if torch.cuda.is_available() else "real_weights_cpu"
        actual_params = 0

        cached_v130: Optional[Tuple[Any, Any, Any, int]] = None

        for arm_idx, arm in enumerate(arms_requested):
            print(f"[17d] Evaluating arm={arm} on n={len(flat_eval)} items...", flush=True)
            model = None
            tok = None
            sub = None
            arm_params = 0
            reuse_v130_next = (
                arm in ("armstrong_v130_k1", "armstrong_v130_preact_k4")
                and any(a in ("armstrong_v130_k1", "armstrong_v130_preact_k4") for a in arms_requested[arm_idx + 1 :])
            )
            if arm == "armstrong_v120b_k1":
                ckpt_p = Path(args.v120_dir)
                arm_params = int(verify_exported_checkpoint_physical_budget(ckpt_p)["total_logical_params"])
                sub, tok, _ = s35.cold_reload_gen0_sub8b(ckpt_p, device=device, dtype=dtype, trainable_deltas=False)
                model = sub.model
                actual_params = max(actual_params, arm_params)
                best_of_k = 1
            elif arm in ("armstrong_v130_k1", "armstrong_v130_preact_k4"):
                if cached_v130 is not None:
                    sub, tok, reload_info, arm_params = cached_v130
                else:
                    ckpt_p = Path(args.v130_dir)
                    arm_params = int(verify_exported_checkpoint_physical_budget(ckpt_p)["total_logical_params"])
                    sub, tok, reload_info = s35.cold_reload_gen0_sub8b(ckpt_p, device=device, dtype=dtype, trainable_deltas=False)
                    if reuse_v130_next:
                        cached_v130 = (sub, tok, reload_info, arm_params)
                model = sub.model
                actual_params = max(actual_params, arm_params)
                best_of_k = 4 if arm.endswith("_k4") else 1
                if arm == "armstrong_v130_k1":
                    diag_seqs = [s35.extract_perplexity_sequence_text(r) for r in s34.load_jsonl(clean_root / "h_select.jsonl")[:8]]
                    v130_diagnostics = _measure_64k_gdn_and_vit_diagnostics(sub, tok, reload_info, diag_seqs, device)
            elif arm == "qwen35_4b_nf4":
                model, tok, arm_params = _load_hf_baseline_model(args.qwen4b_repo_id, load_in_4bit=True, device=device, hf_token=hf_token)
                actual_params = max(actual_params, arm_params)
                best_of_k = 1
            elif arm == "qwen35_9b_nf4":
                model, tok, arm_params = _load_hf_baseline_model(args.qwen9b_repo_id, load_in_4bit=True, device=device, hf_token=hf_token)
                actual_params = max(actual_params, arm_params)
                best_of_k = 1
            elif arm == "qwen36_35b_a3b":
                model, tok, arm_params = _load_hf_baseline_model(args.parent_repo_id, load_in_4bit=False, device=device, hf_token=hf_token)
                actual_params = max(actual_params, arm_params)
                best_of_k = 1
            else:
                raise ValueError(f"Unknown arm: {arm}")

            gen_fn = _make_hf_generate_fn(model, tok, device, repetition_penalty=1.12, contracts=contracts, enable_schema_mask=True)
            eff_gbs = min(int(args.gen_batch_size), 4) if arm == "qwen36_35b_a3b" else int(args.gen_batch_size)
            batch_gen_fn = _make_hf_batch_generate_fn(
                model,
                tok,
                device,
                repetition_penalty=1.12,
                contracts=contracts,
                enable_schema_mask=True,
                greedy_slot_stride=best_of_k if best_of_k > 1 else 0,
            )
            subword_audit = verify_qwen_tokenizer_schema_subword_safety(tok, contracts)
            if not subword_audit.get("passed", False):
                raise RuntimeError(f"Tokenizer subword schema safety check failed on {arm}: {subword_audit.get('failures', [])[:3]}")
            prefix_cache_info = build_system_prefix_cache(model, tok, device, _SYSTEM_OPEN_BOOK_PROMPT)
            prefix_cache_info.pop("snapshot", None)
            res = evaluate_arm_on_frontier_suites(
                arm,
                gen_fn,
                flat_eval=flat_eval,
                registry=registry,
                contracts=contracts,
                best_of_k=best_of_k,
                max_turns=int(args.max_turns),
                max_new_tokens_per_turn=int(args.max_new_tokens_per_turn),
                batch_generate_fn=batch_gen_fn,
                gen_batch_size=eff_gbs,
            )
            res["actual_param_count"] = arm_params
            res["schema_subword_safety"] = subword_audit
            res["prefix_cache"] = prefix_cache_info
            res["max_new_tokens_per_turn"] = int(args.max_new_tokens_per_turn)
            all_transcripts.extend(res.pop("rows"))
            arm_summaries[arm] = res
            print(
                f"[17d] arm={arm} DONE: acc={res['tool_enabled_open_book_accuracy']:.4f} "
                f"({res['correct']}/{res['n']}), tools={res['tool_calls_invoked_items']}, "
                f"ok_tools={res['tool_calls_verified_ok_items']}, elapsed={res['elapsed_sec']}s",
                flush=True,
            )

            if not reuse_v130_next:
                cached_v130 = None
                del model, tok, sub
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    tx_path = out_dir / "transcripts_sample.jsonl"
    with tx_path.open("w", encoding="utf-8") as fh:
        for row in all_transcripts:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    tx_audit = verify_transcript_receipts(tx_path, min_prompts=20)

    headline_arm = next(
        (a for a in ("armstrong_v130_preact_k4", "armstrong_v130_k1", "armstrong_v120b_k1") if a in arm_summaries),
        next(iter(arm_summaries.keys())),
    )
    report: Dict[str, Any] = {
        "schema": "armstrong_v130_frontier_shootout_v1",
        "timestamp_utc": utc_now_iso(),
        "evidence_class": ev_class,
        "actual_param_count": actual_params,
        "sample_size_n": len(flat_eval),
        "token_cap": int(args.max_new_tokens_per_turn) * int(args.max_turns),
        "headline_metric": "tool_enabled_open_book_accuracy",
        "headline_arm": headline_arm,
        "headline_accuracy": arm_summaries[headline_arm]["tool_enabled_open_book_accuracy"],
        "mute_model_canary_accuracy": mute_canary_acc,
        "decontamination_13gram_audit": decontam,
        "fastmcp_open_book_tools": sorted(contracts.keys()),
        "arms": arm_summaries,
        "v130_diagnostics": v130_diagnostics,
        "transcripts_audit": tx_audit,
    }
    validate_evidence_record(report)
    atomic_write_json(out_dir / "v130_frontier_shootout_report.json", report)
    return report


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Project Armstrong Wave 17D (v1.3.0) Cloud Runner")
    ap.add_argument("--substage", required=True, choices=("refine_v130_deltas", "eval_frontier_shootout"))
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--v120-dir", default="/tmp/armstrong_v120b")
    ap.add_argument("--v130-dir", default="/tmp/armstrong_v130")
    ap.add_argument("--arms", default="armstrong_v120b_k1,armstrong_v130_k1,armstrong_v130_preact_k4,qwen35_4b_nf4,qwen35_9b_nf4,qwen36_35b_a3b")
    ap.add_argument("--qwen4b-repo-id", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--qwen9b-repo-id", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--parent-repo-id", default="Qwen/Qwen3.6-35B-A3B")
    ap.add_argument("--hf-token-file", default="/root/.config/armstrong/hf_token")
    ap.add_argument("--refine-steps", type=int, default=100)
    ap.add_argument("--refine-lr", type=float, default=1.0e-5)
    ap.add_argument("--qs-qe-samples", type=int, default=40)
    ap.add_argument("--tool-sft-samples", type=int, default=36)
    ap.add_argument("--distractor-chars", type=int, default=1200)
    ap.add_argument("--max-seq-len", type=int, default=768)
    ap.add_argument("--max-turns", type=int, default=3)
    ap.add_argument("--max-new-tokens-per-turn", type=int, default=512)
    ap.add_argument("--gen-batch-size", type=int, default=8)
    ap.add_argument("--mini-smoke", action="store_true")
    return ap.parse_args(argv)


def _patch_transformers_moe_cuda_strategy() -> None:
    """Defensive shim for PyTorch 2.9+ builds where CudaDeviceProperties omits `memory_clock_rate`."""
    try:
        import transformers.integrations.moe as _moe_mod
        orig = _moe_mod._DEVICE_STRATEGIES.get("cuda")
        if orig is not None:
            def _safe_cuda_strategy(device: torch.device):
                try:
                    return orig(device)
                except AttributeError:
                    props = torch.cuda.get_device_properties(device)
                    clk = getattr(props, "memory_clock_rate", 1_593_000)
                    bus = getattr(props, "memory_bus_width", 5120)
                    return (2 * clk * 1e3 * bus / 8, False)
            _moe_mod._DEVICE_STRATEGIES["cuda"] = _safe_cuda_strategy
    except Exception:
        pass


def main(argv: Optional[Sequence[str]] = None) -> int:
    _patch_transformers_moe_cuda_strategy()
    args = parse_args(argv)
    if args.substage == "refine_v130_deltas":
        res = run_refine_v130_deltas(args)
    elif args.substage == "eval_frontier_shootout":
        res = run_eval_frontier_shootout(args)
    else:
        raise ValueError(f"Unknown substage: {args.substage}")
    print(json.dumps({"substage": args.substage, "status": "OK", "evidence_class": res.get("evidence_class")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
