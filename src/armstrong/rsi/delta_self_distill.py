"""Project Armstrong — Multi-Gen Zero-Teacher Delta RSI (Wave 19A: OG-OPSD + Temporal Snapshots)."""
from __future__ import annotations
from collections import Counter
from datetime import datetime, timezone
import gc, hashlib, json, math, os, re, shutil, time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
from safetensors.torch import save_file
from scipy.stats import binomtest
import torch, torch.nn as nn, torch.nn.functional as F
from armstrong.cortex.shlora_recovery import extract_shlora_delta_state_dict, resolve_decision_entry_token_ids
from armstrong.cortex.substrate import build_fp32_recurrent_cache, select_preact_best_of_k_candidates
from armstrong.cerebellum.mcp_hot_registry import run_ast_rlimit_python_worker
from armstrong.rsi.ring0_evaluator import grade_vault_item, run_in_bwrap_sandbox
from armstrong.training.tree_grpo_loss import (
    TemporalDeltaSnapshotScheduler, build_brain_v1_obs_mask, build_compact_episodic_memory_summary,
    build_qs_qe_selective_memory_batch, build_turn_sliced_recovery_mask, compute_cf_moe_credit_weights,
    compute_og_opsd_outcome_switched_loss, compute_opsdm_distill_loss, compute_sod_af_scs_forward_kl_loss,
    configure_qwen35_moe_checkpointing, enforce_delta_only_rsi_training_guard,
)
_FINAL_ANS_RE = re.compile(r"FINAL_ANSWER:\s*([^\n]+)", re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_LABEL_KEYS = frozenset({"target", "aliases", "target_entities", "answer", "reference", "gold", "ground_truth"})
def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()
def _utc_iso() -> str: return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""): h.update(chunk)
    return h.hexdigest()
def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"); os.replace(tmp, path); return path
def _collect_frozen_shards(ckpt: Path) -> List[Path]:
    shards, ghost = sorted(ckpt.glob("model-base-*.safetensors")), ckpt / "ghost_receptors.safetensors"
    return shards + ([ghost] if ghost.is_file() else [])


def write_pre_rsi_airgap_proof(
    checkpoint_dir: Path | str, *, out_path: Path | str, parent_model_dir: Optional[Path | str] = None, external_teacher_vram_bytes: int = 0
) -> Dict[str, Any]:
    """Asserts pure-RSI airgap preconditions before step 1 and records pre-RSI base/ghost SHA-256 hashes."""
    if os.environ.get("ARMSTRONG_PURE_RSI_AIRGAP", "") != "1":
        raise RuntimeError("ARMSTRONG_PURE_RSI_AIRGAP must be set to '1' before Stage 2 RSI.")
    if int(external_teacher_vram_bytes) != 0:
        raise RuntimeError(f"external_teacher_vram_bytes must be 0, got {external_teacher_vram_bytes}")
    if parent_model_dir is not None and Path(parent_model_dir).exists():
        raise RuntimeError(f"72GB parent cache still exists before Stage 2 RSI: {parent_model_dir}")
    ckpt = Path(checkpoint_dir)
    frozen = _collect_frozen_shards(ckpt)
    if not frozen:
        raise RuntimeError(f"No model-base-*.safetensors or ghost_receptors.safetensors found in {ckpt}")
    proof = {
        "schema": "armstrong_rsi_airgap_proof_v1", "timestamp_utc": _utc_iso(), "parent_72gb_deleted": True,
        "external_teacher_vram_bytes": 0, "ARMSTRONG_PURE_RSI_AIRGAP": "1", "checkpoint_dir": str(ckpt),
        "pre_rsi_shard_sha256": {p.name: _sha256_file(p) for p in frozen},
    }
    _atomic_write_json(Path(out_path), proof)
    return proof


def verify_post_rsi_base_shard_invariance(checkpoint_dir: Path | str, pre_rsi_shard_sha256: Mapping[str, str]) -> Dict[str, Any]:
    """Re-hashes all base & ghost shards after RSI and fails loudly on any single-byte modification."""
    ckpt, post_hashes, diffs = Path(checkpoint_dir), {}, []
    for name, expected in sorted(pre_rsi_shard_sha256.items()):
        p = ckpt / name
        if not p.is_file():
            diffs.append(f"missing:{name}")
            continue
        got = _sha256_file(p)
        post_hashes[name] = got
        if got != str(expected):
            diffs.append(f"{name}:expected={expected}!=got={got}")
    if diffs:
        raise RuntimeError(f"Post-RSI base/ghost shard SHA-256 invariance FAILED: {diffs}")
    return {"zero_bytes_changed": True, "checked_shard_count": len(pre_rsi_shard_sha256), "post_rsi_shard_sha256": post_hashes}


def _strip_labels(row: Mapping[str, Any]) -> Dict[str, Any]: return {k: v for k, v in row.items() if str(k).lower() not in _LABEL_KEYS}
def _extract_answer_str(text: str) -> str:
    m = _FINAL_ANS_RE.search(text or "")
    if m: return m.group(1).strip().rstrip(".,;")
    nums = re.findall(r"-?\d+(?:\.\d+)?", text or "")
    return nums[-1] if nums else (text or "").strip()[-32:]

@torch.no_grad()
def run_epic_preflight(
    model: nn.Module, tok: Any, wake_rows: Sequence[Mapping[str, Any]], *, device: torch.device, num_prompts: int = 64, max_seq_len: int = 128
) -> Dict[str, Any]:
    """Zero-gradient EpiC epistemic-contrast preflight Delta_rho(c_+, c_0) on unlabeled wake prompts."""
    was_train, deltas = model.training, []
    model.eval()
    for row in wake_rows[: max(1, int(num_prompts))]:
        prompt = str(_strip_labels(row).get("prompt") or _strip_labels(row).get("raw_text") or "").strip()
        if not prompt:
            continue
        e0 = tok([f"Question: {prompt}\nAnswer:"], return_tensors="pt", truncation=True, max_length=int(max_seq_len))
        ep = tok([f"Verify every step.\nQuestion: {prompt}\nStep-by-step Answer:"], return_tensors="pt", truncation=True, max_length=int(max_seq_len))
        p0 = F.softmax(model(input_ids=e0["input_ids"].to(device), use_cache=False).logits[:, -1, :].float(), dim=-1).clamp_min(1e-12)
        pp = F.softmax(model(input_ids=ep["input_ids"].to(device), use_cache=False).logits[:, -1, :].float(), dim=-1).clamp_min(1e-12)
        h0, hp = float(-(p0 * p0.log()).sum(dim=-1).item()), float(-(pp * pp.log()).sum(dim=-1).item())
        js = 0.5 * float((pp * (pp.log() - (0.5 * (pp + p0)).log())).sum(dim=-1).item())
        deltas.append(max(h0 - hp, 0.0) + js)
    if was_train:
        model.train()
    mean_delta = sum(deltas) / max(len(deltas), 1)
    return {"num_prompts": len(deltas), "delta_rho": round(float(mean_delta), 6), "passed": bool(mean_delta > 0.0), "zero_grad_steps": 0, "ground_truth_labels_accessed": False}


def select_uopsd_consensus_pair(rollouts: Sequence[Mapping[str, Any]], *, min_consensus: float = 0.5) -> Optional[Dict[str, Any]]:
    """Selects U-OPSD majority-consensus pair (tau >= 0.5, shorter non-truncated winner, disagreeing prefix idx)."""
    if not rollouts:
        return None
    answers = [_extract_answer_str(str(r.get("text", ""))) for r in rollouts]
    counts = Counter(a for a in answers if a)
    if not counts:
        return None
    top_ans, top_cnt = counts.most_common(1)[0]
    frac = float(top_cnt) / float(len(rollouts))
    if frac < float(min_consensus):
        return None
    winners = [dict(r) for r, a in zip(rollouts, answers) if a == top_ans]
    losers = [dict(r) for r, a in zip(rollouts, answers) if a != top_ans]
    winners.sort(key=lambda r: (bool(r.get("truncated", False)), len(r.get("token_ids") or r.get("text", ""))))
    winner, loser = winners[0], (losers[0] if losers else winners[-1])
    start_idx = 0
    for wt, lt in zip(list(winner.get("token_ids") or []), list(loser.get("token_ids") or [])):
        if wt != lt:
            break
        start_idx += 1
    return {"consensus_answer": top_ans, "consensus_fraction": round(frac, 6), "winner": winner, "loser": loser, "disagreeing_start_idx": int(start_idx)}


def verify_code_rollout_in_bwrap(code_source: str, *, timeout_sec: float = 10.0, allow_pod_ast_fallback: bool = False) -> Dict[str, Any]:
    """Executes code inside Ring-0 `bwrap` (optional pod-only AST/rlimit fallback when `bwrap` absent)."""
    m = _CODE_FENCE_RE.search(code_source or "")
    src = m.group(1) if m else str(code_source or "")
    if shutil.which("bwrap") is None:
        if allow_pod_ast_fallback:
            return run_ast_rlimit_python_worker(src, timeout_sec=float(timeout_sec), require_bwrap_unavailable=True)
        return {"passed": False, "returncode": -1, "status": "BWRAP_UNAVAILABLE", "grader_mode": "bwrap_unavailable", "obs_text": ""}
    try: rc, stdout, stderr, status = run_in_bwrap_sandbox(src, timeout_sec=float(timeout_sec))
    except RuntimeError:
        if allow_pod_ast_fallback:
            return run_ast_rlimit_python_worker(src, timeout_sec=float(timeout_sec), require_bwrap_unavailable=False)
        return {"passed": False, "returncode": -1, "status": "BWRAP_UNAVAILABLE", "grader_mode": "bwrap_unavailable", "obs_text": ""}
    obs = "\n".join(x for x in (stdout.strip(), stderr.strip()) if x).strip()[:1024]
    return {"passed": bool(rc == 0 and status == "OK"), "returncode": int(rc), "status": str(status), "grader_mode": "bwrap_ring0", "obs_text": obs}


def compute_convex_forward_kl_loss(
    *, student_logits: torch.Tensor, teacher_logits: torch.Tensor, ref_logits: torch.Tensor, obs_token_mask: torch.Tensor,
    active_token_mask: Optional[torch.Tensor] = None, sign_mask: Optional[torch.Tensor] = None,
    w_pos: float = 1.0, w_neg: float = 0.25, kl_beta: float = 0.1,
    special_token_ids: Sequence[int] = (), eos_token_id: Optional[int] = None,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Wave 17A unclipped convex forward KL via SOD + AF-OPD + SCS-OPD + SkipStop (zero-grad `<obs>`)."""
    return compute_sod_af_scs_forward_kl_loss(
        student_logits=student_logits, teacher_logits=teacher_logits, ref_logits=ref_logits,
        obs_token_mask=obs_token_mask, active_token_mask=active_token_mask, sign_mask=sign_mask,
        special_token_ids=special_token_ids, eos_token_id=eos_token_id,
        w_pos=w_pos, w_neg=w_neg, kl_beta=kl_beta,
    )


def enforce_disk_rollback_if_degraded(
    *, candidate_delta_path: Path | str, incumbent_delta_path: Path | str, gen0_h_select_ppl: float,
    candidate_h_select_ppl: float, approx_kl: float, max_ppl_rise_ratio: float = 1.05, max_approx_kl: float = 0.05,
) -> Dict[str, Any]:
    """Restores incumbent delta shard bytes on disk if H_select PPL degrades > 5% or approx_kl > 0.05."""
    cand_p, inc_p, reasons = Path(candidate_delta_path), Path(incumbent_delta_path), []
    if (not math.isfinite(candidate_h_select_ppl)) or (candidate_h_select_ppl > float(gen0_h_select_ppl) * float(max_ppl_rise_ratio)):
        reasons.append(f"h_select_ppl_degraded:{candidate_h_select_ppl:.4f}>{gen0_h_select_ppl * max_ppl_rise_ratio:.4f}")
    if (not math.isfinite(approx_kl)) or (float(approx_kl) > float(max_approx_kl)):
        reasons.append(f"approx_kl_exceeded:{approx_kl:.6f}>{max_approx_kl:.6f}")
    if reasons:
        tmp = cand_p.with_suffix(".rollback.tmp")
        shutil.copy2(inc_p, tmp)
        os.replace(tmp, cand_p)
        return {"rolled_back_on_disk": True, "reasons": reasons, "restored_sha256": _sha256_file(cand_p)}
    return {"rolled_back_on_disk": False, "reasons": [], "candidate_sha256": _sha256_file(cand_p)}


def compute_paired_mcnemar(incumbent_correct: Sequence[bool], candidate_correct: Sequence[bool]) -> Dict[str, Any]:
    """Exact two-sided paired McNemar test on item-by-item correctness (`n01 > n10` required to promote)."""
    inc, cand = [bool(x) for x in incumbent_correct], [bool(x) for x in candidate_correct]
    if len(inc) != len(cand) or not inc:
        raise ValueError(f"Mismatched or empty paired correctness lists: {len(inc)} vs {len(cand)}")
    n01 = sum(1 for a, b in zip(inc, cand) if (not a) and b)
    n10 = sum(1 for a, b in zip(inc, cand) if a and (not b))
    p_val = float(binomtest(n01, n01 + n10, 0.5).pvalue) if (n01 + n10) > 0 else 1.0
    return {"n": len(inc), "incumbent_acc": round(sum(inc) / float(len(inc)), 6), "candidate_acc": round(sum(cand) / float(len(cand)), 6), "n01": int(n01), "n10": int(n10), "p_value": round(p_val, 6), "promote": bool(n01 > n10)}


def _evaluate_disjoint_select_cold(
    model: nn.Module, tok: Any, items: Sequence[Mapping[str, Any]], *, device: torch.device, batch_size: int, max_new_tokens: int, best_of_k: int = 1,
) -> Tuple[List[bool], int]:
    if hasattr(tok, "padding_side"): tok.padding_side = "left"
    correct_vec, trunc_cnt, bsz, eos_id, k_eff = [], 0, max(1, int(batch_size)), getattr(tok, "eos_token_id", None), max(1, int(best_of_k))
    for i0 in range(0, len(items), bsz):
        chunk = list(items[i0 : i0 + bsz])
        prompts = [str(it.get("prompt") or it.get("raw_text") or "") for it in chunk]
        enc = {k: v.to(device) for k, v in tok([p for p in prompts for _ in range(k_eff)], return_tensors="pt", padding=True).items()}
        in_len = int(enc["input_ids"].shape[1])
        g_kw: Dict[str, Any] = {"max_new_tokens": int(max_new_tokens), "do_sample": k_eff > 1, "pad_token_id": int(getattr(tok, "pad_token_id", 0) or 0), "use_cache": True}
        if k_eff > 1: g_kw["temperature"] = 0.7
        if getattr(model, "config", None) is not None: g_kw["past_key_values"] = build_fp32_recurrent_cache(model)
        with torch.no_grad(): out_ids = model.generate(**enc, **g_kw)
        for j, it in enumerate(chunk):
            cands = [{"text": tok.decode(out_ids[j * k_eff + s, in_len:].tolist(), skip_special_tokens=True), "g_ids": out_ids[j * k_eff + s, in_len:].tolist(), "slot_depth": in_len} for s in range(k_eff)]
            chosen = select_preact_best_of_k_candidates(cands, best_of_k=k_eff)["selected"]
            g_ids = chosen["g_ids"]
            if len(g_ids) >= int(max_new_tokens) and not (eos_id is not None and int(eos_id) in g_ids): trunc_cnt += 1
            norm = dict(it); norm.setdefault("domain", "math")
            correct_vec.append(bool(grade_vault_item(norm, chosen["text"])["correct"]))
    return correct_vec, trunc_cnt


def _collect_wake_signals(
    model: nn.Module, tok: Any, wake_rows: Sequence[Mapping[str, Any]], *, device: torch.device, batch_size: int, max_seq_len: int, is_mini_smoke: bool
) -> Dict[str, Any]:
    """Generates left-padded batched U-OPSD (G=6, T=0.7) math rollouts & bwrap-verified ROSD code rollouts."""
    if hasattr(tok, "padding_side"):
        tok.padding_side = "left"
    clean_rows = [_strip_labels(r) for r in wake_rows]
    math_p = [str(r.get("prompt") or r.get("raw_text") or "") for r in clean_rows if str(r.get("domain", "")).lower() != "code" and str(r.get("prompt") or r.get("raw_text") or "").strip()]
    code_p = [str(r.get("prompt") or r.get("raw_text") or "") for r in clean_rows if str(r.get("domain", "")).lower() == "code" and str(r.get("prompt") or r.get("raw_text") or "").strip()]
    g_cnt = 2 if is_mini_smoke else 6
    m_sub = math_p[: (2 if is_mini_smoke else max(4, batch_size // g_cnt))]
    uopsd_pairs, rosd_repairs = [], []
    if m_sub:
        enc = {k: v.to(device) for k, v in tok([p for p in m_sub for _ in range(g_cnt)], return_tensors="pt", padding=True, truncation=True, max_length=max_seq_len).items()}
        in_len = int(enc["input_ids"].shape[1])
        g_kw: Dict[str, Any] = {"max_new_tokens": 8 if is_mini_smoke else 1024, "do_sample": True, "temperature": 0.7, "pad_token_id": int(getattr(tok, "pad_token_id", 0) or 0), "use_cache": True}
        if getattr(model, "config", None) is not None:
            g_kw["past_key_values"] = build_fp32_recurrent_cache(model)
        with torch.no_grad():
            out = model.generate(**enc, **g_kw)
        eos_id = getattr(tok, "eos_token_id", None)
        for idx_p in range(len(m_sub)):
            group = [{"text": tok.decode(out[idx_p * g_cnt + j, in_len:].tolist(), skip_special_tokens=True), "token_ids": out[idx_p * g_cnt + j, in_len:].tolist(), "truncated": len(out[idx_p * g_cnt + j, in_len:].tolist()) >= g_kw["max_new_tokens"] and not (eos_id is not None and int(eos_id) in out[idx_p * g_cnt + j, in_len:].tolist())} for j in range(g_cnt)]
            pair = select_uopsd_consensus_pair(group, min_consensus=0.5)
            if pair is not None:
                uopsd_pairs.append({"prompt": m_sub[idx_p], **pair})
    bwrap_ok = True if is_mini_smoke else verify_code_rollout_in_bwrap("pass\n", timeout_sec=5.0)["passed"]
    for cp in (code_p[: (0 if (is_mini_smoke or not bwrap_ok) else 8)]):
        enc_c = {k: v.to(device) for k, v in tok([cp], return_tensors="pt", truncation=True, max_length=max_seq_len).items()}
        with torch.no_grad():
            out_c = model.generate(**enc_c, max_new_tokens=96, do_sample=True, temperature=0.7, pad_token_id=int(getattr(tok, "pad_token_id", 0) or 0), use_cache=True)
        code1 = tok.decode(out_c[0, int(enc_c["input_ids"].shape[1]) :].tolist(), skip_special_tokens=True)
        res1 = verify_code_rollout_in_bwrap(code1, timeout_sec=5.0)
        if res1["status"] == "BWRAP_UNAVAILABLE":
            bwrap_ok = False
            break
        if res1["passed"]:
            rosd_repairs.append({"student_text": f"{cp}\n{code1}", "teacher_text": f"Verified passing code.\n{cp}\n{code1}", "prefix_len": 1})
        elif res1["obs_text"]:
            rep_p = f"{cp}\n{code1}\n<obs>{res1['obs_text']}</obs>\nFix the code:\n"
            enc_r = {k: v.to(device) for k, v in tok([rep_p], return_tensors="pt", truncation=True, max_length=max_seq_len).items()}
            with torch.no_grad():
                out_r = model.generate(**enc_r, max_new_tokens=96, do_sample=True, temperature=0.7, pad_token_id=int(getattr(tok, "pad_token_id", 0) or 0), use_cache=True)
            code2 = tok.decode(out_r[0, int(enc_r["input_ids"].shape[1]) :].tolist(), skip_special_tokens=True)
            if verify_code_rollout_in_bwrap(code2, timeout_sec=5.0)["passed"]:
                rosd_repairs.append({"student_text": f"{rep_p}{code2}", "teacher_text": f"Self-repaired passing code.\n{rep_p}{code2}", "prefix_len": int(enc_r["input_ids"].shape[1])})
    return {"uopsd_pairs": uopsd_pairs, "rosd_repairs": rosd_repairs, "rosd_bwrap_passed": len(rosd_repairs), "rosd_bwrap_available": bool(bwrap_ok)}


def run_multi_gen_delta_rsi(
    *, gen0_dir: Path, output_dir: Path, parent_model_dir: Optional[Path],
    cold_reload_fn: Callable[..., Tuple[Any, Any, Dict[str, Any]]],
    eval_ppl_fn: Callable[..., Tuple[Dict[str, Any], List[float], Any]],
    eval_tool_math_fn: Callable[..., Dict[str, Any]],
    wake_rows: Sequence[Mapping[str, Any]], select_items: Sequence[Mapping[str, Any]],
    h_select_seqs: Sequence[str], h_test_seqs: Sequence[str], device: torch.device, dtype: torch.dtype,
    num_generations: int = 2, gen_batch_size: int = 16, max_seq_len: int = 128, max_new_tokens: int = 1024,
    steps_per_gen: int = 4, lr: float = 1e-5, max_grad_norm: float = 0.1,
    stop_at_unix: Optional[float] = None, reserve_seconds: float = 1200.0, is_mini_smoke: bool = False,
    use_qs_qe_memory: bool = False, use_opsdm_memory: bool = False, test_time_best_of_k: int = 1,
) -> Dict[str, Any]:
    """Orchestrates sequential cold-reloaded Gen-0 v3 -> Gen-1 -> Gen-2 pure air-gapped SOD Delta RSI."""
    output_dir.mkdir(parents=True, exist_ok=True)
    delta_path = gen0_dir / "model-deltas-00001-of-00001.safetensors"
    airgap = write_pre_rsi_airgap_proof(gen0_dir, out_path=output_dir / "rsi_airgap_proof.json", parent_model_dir=parent_model_dir)
    bsz_eval = 2 if is_mini_smoke else max(16, int(gen_batch_size))
    bsz_ppl = 2 if is_mini_smoke else 4

    sub0, tok0, _ = cold_reload_fn(gen0_dir, device=device, dtype=dtype, trainable_deltas=False)
    epic = run_epic_preflight(sub0.model, tok0, wake_rows, device=device, num_prompts=8 if is_mini_smoke else 64, max_seq_len=max_seq_len)
    if not epic["passed"]:
        raise RuntimeError(f"Zero-gradient EpiC preflight failed (Delta_rho <= 0): {epic}")
    g0_hsel, _, _ = eval_ppl_fn(sub0.model, tok0, h_select_seqs, max_seq_len=max_seq_len, batch_size=bsz_ppl)
    g0_htest, _, _ = eval_ppl_fn(sub0.model, tok0, h_test_seqs, max_seq_len=max_seq_len, batch_size=bsz_ppl)
    inc_correct, g0_trunc = _evaluate_disjoint_select_cold(sub0.model, tok0, select_items, device=device, batch_size=bsz_eval, max_new_tokens=16 if is_mini_smoke else max_new_tokens, best_of_k=test_time_best_of_k)
    g0_tool = eval_tool_math_fn(sub0.model, tok0, n=6 if is_mini_smoke else 56, batch_size=bsz_eval, max_new_tokens=16 if is_mini_smoke else max_new_tokens, out_jsonl=output_dir / "rsi_gen0_tool_math.jsonl")
    gen0_hsel_ppl = float(g0_hsel["perplexity"])
    generations: List[Dict[str, Any]] = [{
        "generation": "Gen-0 v2", "h_select_ppl": gen0_hsel_ppl, "h_test_ppl": float(g0_htest["perplexity"]),
        "select_n": len(inc_correct), "select_accuracy": round(sum(inc_correct) / max(len(inc_correct), 1), 6),
        "select_truncations": int(g0_trunc), "tool_math_accuracy": float(g0_tool["accuracy"]), "mcnemar": None, "promoted": True, "rolled_back": False,
    }]

    wake_prompts = [str(_strip_labels(r).get("prompt") or _strip_labels(r).get("raw_text") or "") for r in wake_rows if str(_strip_labels(r).get("prompt") or _strip_labels(r).get("raw_text") or "").strip()]
    train_prompts = wake_prompts[: max(2, min(len(wake_prompts), 4 if is_mini_smoke else 32))]
    enc_w = tok0(train_prompts, return_tensors="pt", padding=True, truncation=True, max_length=max_seq_len)
    ref_ids, ref_am, kl_mb = enc_w["input_ids"], enc_w["attention_mask"], 2
    with torch.no_grad():
        ref_logits_cpu = torch.cat([sub0.model(input_ids=ref_ids[i : i + kl_mb].to(device), attention_mask=ref_am[i : i + kl_mb].to(device), use_cache=False).logits.detach().to(torch.bfloat16).cpu() for i in range(0, int(ref_ids.shape[0]), kl_mb)], dim=0)
    del sub0
    _clear_cuda()
    incumbent_backup, promoted_gen = output_dir / "incumbent_deltas_backup.safetensors", "Gen-0 v2"
    shutil.copy2(delta_path, incumbent_backup)
    snap0_path = output_dir / "snapshot_gen0_deltas.safetensors"
    shutil.copy2(delta_path, snap0_path)
    scheduler = TemporalDeltaSnapshotScheduler()
    select_tids = [str(it.get("task_id") or it.get("orig_id") or f"sel_{i}") for i, it in enumerate(select_items)]
    scheduler.record_snapshot(gen_index=0, delta_path=str(snap0_path), task_outcomes=dict(zip(select_tids, inc_correct)), h_select_ppl=gen0_hsel_ppl)
    snap_schedule = scheduler.build_schedule()

    for g_idx in range(1, max(2, int(num_generations)) + 1):
        if stop_at_unix is not None and (float(stop_at_unix) - time.time()) < float(reserve_seconds):
            generations.append({"generation": f"Gen-{g_idx}", "skipped_due_to_time_reserve": True})
            break
        sub_tr, tok_tr, r_tr = cold_reload_fn(gen0_dir, device=device, dtype=dtype, trainable_deltas=True)
        delta_params: Dict[str, nn.Parameter] = dict(r_tr.get("delta_params") or {})
        if not is_mini_smoke and torch.cuda.is_available():
            configure_qwen35_moe_checkpointing(sub_tr.model)
        guard_pre = enforce_delta_only_rsi_training_guard(trainable_param_names=list(delta_params.keys()), lr=float(lr), max_grad_norm=float(max_grad_norm), gen0_h_select_ppl=gen0_hsel_ppl, current_h_select_ppl=gen0_hsel_ppl, approx_kl=0.0)
        if guard_pre["abort_and_rollback"]:
            raise RuntimeError(f"Delta-only RSI guard failed before Gen-{g_idx}: {guard_pre}")

        wake_sig = _collect_wake_signals(sub_tr.model, tok_tr, wake_rows, device=device, batch_size=bsz_eval, max_seq_len=max_seq_len, is_mini_smoke=is_mini_smoke)
        # Build outcome-switched OG-OPSD batch: verified passes (FKL) + failed rollouts (entropy-reliability RKL) + exclusive-all-fail AF-OPD
        s_texts, t_texts, prefix_lens, pass_flags, eaf_flags = [], [], [], [], []
        for up in wake_sig["uopsd_pairs"][:16]:
            st = f"Question: {up['prompt']}\nAnswer: {up['winner']['text']}"
            s_texts.append(st); t_texts.append(f"Verified consensus answer: {up['consensus_answer']}.\n{st}")
            p_len = int(tok_tr([f"Question: {up['prompt']}\nAnswer:"], return_tensors="pt", truncation=True, max_length=max_seq_len)["input_ids"].shape[1])
            prefix_lens.append(p_len + int(up["disagreeing_start_idx"])); pass_flags.append(True); eaf_flags.append(False)
            if up.get("loser") and str(up["loser"].get("text", "")) != str(up["winner"].get("text", "")):
                lst = f"Question: {up['prompt']}\nAnswer: {up['loser']['text']}"
                s_texts.append(lst); t_texts.append(f"Correct consensus: {up['consensus_answer']}.\n{st}")
                prefix_lens.append(p_len + int(up["disagreeing_start_idx"])); pass_flags.append(False); eaf_flags.append(False)
        for rp in wake_sig["rosd_repairs"][:8]:
            s_texts.append(rp["student_text"]); t_texts.append(rp["teacher_text"]); prefix_lens.append(int(rp["prefix_len"])); pass_flags.append(True); eaf_flags.append(False)
        if use_qs_qe_memory:
            for qr in build_qs_qe_selective_memory_batch(num_samples=10, qs_ratio=0.30, distractor_chars=256 if is_mini_smoke else 1600, seed=1969)[:4]:
                s_texts.append(qr["text"]); t_texts.append(f"Attend selectively to target.\n{qr['text']}"); prefix_lens.append(0); pass_flags.append(True); eaf_flags.append(False)
        opsdm_mem = build_compact_episodic_memory_summary([{"tag": "uopsd", "verified": True, "summary": str(up.get("consensus_answer", ""))} for up in wake_sig["uopsd_pairs"][:8]], max_tokens=545)["memory_text"] if use_opsdm_memory else ""
        if s_texts:
            t_in = [f"{opsdm_mem}\n{tx}" if opsdm_mem else tx for tx in t_texts]
            enc_s = tok_tr(s_texts, return_tensors="pt", padding=True, truncation=True, max_length=max_seq_len)
            enc_t = tok_tr(t_in, return_tensors="pt", padding=True, truncation=True, max_length=max_seq_len)
            st_ids, st_am = enc_s["input_ids"], enc_s["attention_mask"]
            obs_m = build_brain_v1_obs_mask(s_texts, st_ids, tokenizer=tok_tr, device=torch.device("cpu")) * st_am
            act_m = st_am.clone()
            for bi, plen in enumerate(prefix_lens):
                if 0 < plen < int(act_m.shape[1]) - 1: act_m[bi, :plen] = 0
            with torch.no_grad():
                t_full = torch.cat([sub_tr.model(input_ids=enc_t["input_ids"][i : i + kl_mb].to(device), attention_mask=enc_t["attention_mask"][i : i + kl_mb].to(device), use_cache=False).logits.detach().to(torch.bfloat16).cpu() for i in range(0, int(st_ids.shape[0]), kl_mb)], dim=0)
                r_full = torch.cat([sub_tr.model(input_ids=st_ids[i : i + kl_mb].to(device), attention_mask=st_am[i : i + kl_mb].to(device), use_cache=False).logits.detach().to(torch.bfloat16).cpu() for i in range(0, int(st_ids.shape[0]), kl_mb)], dim=0)
        else:
            st_ids, st_am = ref_ids, ref_am
            enc_t = tok_tr([f"{opsdm_mem + chr(10) if opsdm_mem else ''}Verify every step.\n{p}" for p in train_prompts], return_tensors="pt", padding=True, truncation=True, max_length=max_seq_len)
            obs_m, act_m = st_am.clone(), st_am.clone()
            pass_flags, eaf_flags = [False] * int(st_ids.shape[0]), [True] * int(st_ids.shape[0])
            with torch.no_grad():
                t_full = torch.cat([sub_tr.model(input_ids=enc_t["input_ids"][i : i + kl_mb].to(device), attention_mask=enc_t["attention_mask"][i : i + kl_mb].to(device), use_cache=False).logits.detach().to(torch.bfloat16).cpu() for i in range(0, int(st_ids.shape[0]), kl_mb)], dim=0)
                r_full = ref_logits_cpu
        t_len, n_rows = min(int(st_ids.shape[1]), int(t_full.shape[1])), int(st_ids.shape[0])
        t_lg, r_lg, obs_m, act_m = t_full[:, -t_len:, :], r_full[:, -t_len:, :], obs_m[:, -t_len:], act_m[:, -t_len:]
        pass_t, eaf_t = torch.tensor(pass_flags, dtype=torch.bool), torch.tensor(eaf_flags, dtype=torch.bool)
        act_m = build_turn_sliced_recovery_mask(act_m, st_ids[:, -t_len:], loop_ngram=4)
        if obs_m.shape[1] >= 4: obs_m[:, 1:2] = 0
        cf_scales = compute_cf_moe_credit_weights(list(delta_params.keys()))
        sp_tok_ids = resolve_decision_entry_token_ids(tok_tr)
        opt, last_kl, last_og, obs_max_grad, n_mb = torch.optim.AdamW(list(delta_params.values()), lr=float(lr), weight_decay=0.0), 0.0, {}, 0.0, max(1, math.ceil(n_rows / float(kl_mb)))
        sub_tr.model.train()
        for _ in range(max(1, int(steps_per_gen))):
            opt.zero_grad(set_to_none=True); kl_acc = 0.0
            for m0 in range(0, n_rows, kl_mb):
                m1 = min(n_rows, m0 + kl_mb)
                s_out = sub_tr.model(input_ids=st_ids[m0:m1].to(device), attention_mask=st_am[m0:m1].to(device), use_cache=False).logits[:, -t_len:, :]
                s_out.retain_grad(); ob_mb = obs_m[m0:m1].to(device)
                loss, m_step = compute_og_opsd_outcome_switched_loss(
                    student_logits=s_out, teacher_logits=t_lg[m0:m1].to(device), ref_logits=r_lg[m0:m1].to(device), obs_token_mask=ob_mb,
                    verified_pass_mask=pass_t[m0:m1].to(device), active_token_mask=act_m[m0:m1].to(device), exclusive_all_fail_mask=eaf_t[m0:m1].to(device),
                    special_token_ids=sp_tok_ids, eos_token_id=getattr(tok_tr, "eos_token_id", None),
                )
                if use_opsdm_memory: loss = loss + compute_opsdm_distill_loss(s_out, t_lg[m0:m1].to(device), ob_mb, active_token_mask=act_m[m0:m1].to(device), coef=0.15)[0]
                (loss / float(n_mb)).backward()
                if s_out.grad is not None and bool((ob_mb == 0).any().item()):
                    obs_max_grad = max(obs_max_grad, float(s_out.grad[ob_mb == 0].abs().max().item()))
                    if obs_max_grad != 0.0: raise RuntimeError(f"<obs> zero-grad invariant violated: obs_max_abs_grad={obs_max_grad}")
                kl_acc += float(m_step["approx_kl"]); last_og = dict(m_step)
            for p_name, p_obj in delta_params.items():
                if p_obj.grad is not None: p_obj.grad.mul_(cf_scales.get(p_name, 1.0))
            torch.nn.utils.clip_grad_norm_(list(delta_params.values()), float(max_grad_norm))
            opt.step(); last_kl = kl_acc / float(n_mb)
        save_file(extract_shlora_delta_state_dict(delta_params), str(delta_path))
        snap_g_path = output_dir / f"snapshot_gen{g_idx}_deltas.safetensors"; shutil.copy2(delta_path, snap_g_path)
        del opt, delta_params, sub_tr, t_full, r_full, t_lg, r_lg
        _clear_cuda()
        sub_ev, tok_ev, _ = cold_reload_fn(gen0_dir, device=device, dtype=dtype, trainable_deltas=False)
        cand_hsel, _, _ = eval_ppl_fn(sub_ev.model, tok_ev, h_select_seqs, max_seq_len=max_seq_len, batch_size=bsz_ppl)
        rb = enforce_disk_rollback_if_degraded(candidate_delta_path=delta_path, incumbent_delta_path=incumbent_backup, gen0_h_select_ppl=gen0_hsel_ppl, candidate_h_select_ppl=float(cand_hsel["perplexity"]), approx_kl=last_kl)
        if rb["rolled_back_on_disk"]:
            generations.append({"generation": f"Gen-{g_idx}", "h_select_ppl": float(cand_hsel["perplexity"]), "approx_kl": last_kl, "obs_max_abs_grad": obs_max_grad, "rolled_back": True, "rollback_reasons": rb["reasons"], "promoted": False})
            del sub_ev
            _clear_cuda()
            continue
        cand_htest, _, _ = eval_ppl_fn(sub_ev.model, tok_ev, h_test_seqs, max_seq_len=max_seq_len, batch_size=bsz_ppl)
        cand_correct, c_trunc = _evaluate_disjoint_select_cold(sub_ev.model, tok_ev, select_items, device=device, batch_size=bsz_eval, max_new_tokens=16 if is_mini_smoke else max_new_tokens, best_of_k=test_time_best_of_k)
        c_tool = eval_tool_math_fn(sub_ev.model, tok_ev, n=6 if is_mini_smoke else 56, batch_size=bsz_eval, max_new_tokens=16 if is_mini_smoke else max_new_tokens, out_jsonl=output_dir / f"rsi_gen{g_idx}_tool_math.jsonl")
        mcnemar = compute_paired_mcnemar(inc_correct, cand_correct)
        scheduler.record_snapshot(gen_index=g_idx, delta_path=str(snap_g_path), task_outcomes=dict(zip(select_tids, cand_correct)), h_select_ppl=float(cand_hsel["perplexity"]))
        snap_schedule = scheduler.build_schedule()
        if mcnemar["promote"]:
            shutil.copy2(delta_path, incumbent_backup)
            inc_correct, promoted_gen = cand_correct, f"Gen-{g_idx}"
        else:
            shutil.copy2(incumbent_backup, delta_path)
        generations.append({
            "generation": f"Gen-{g_idx}", "h_select_ppl": float(cand_hsel["perplexity"]), "h_test_ppl": float(cand_htest["perplexity"]),
            "approx_kl": last_kl, "obs_max_abs_grad": obs_max_grad, "uopsd_pairs": len(wake_sig["uopsd_pairs"]),
            "rosd_bwrap_passed": int(wake_sig["rosd_bwrap_passed"]), "rosd_bwrap_available": bool(wake_sig.get("rosd_bwrap_available", True)), "select_n": len(cand_correct), "select_accuracy": mcnemar["candidate_acc"],
            "select_truncations": int(c_trunc), "tool_math_accuracy": float(c_tool["accuracy"]), "og_opsd_metrics": last_og,
            "mcnemar": mcnemar, "promoted": bool(mcnemar["promote"]), "rolled_back": False,
        })
        del sub_ev
        _clear_cuda()

    if incumbent_backup.is_file(): incumbent_backup.unlink()
    post_inv = verify_post_rsi_base_shard_invariance(gen0_dir, airgap["pre_rsi_shard_sha256"])
    scoreboard = {
        "schema": "armstrong_rsi_proof_scoreboard_v1", "timestamp_utc": _utc_iso(), "airgap_proof": airgap,
        "epic_preflight": epic, "promoted_generation": promoted_gen, "generations": generations,
        "temporal_snapshot_schedule": snap_schedule, "og_opsd_enabled": True,
        "base_shards_zero_bytes_changed": bool(post_inv["zero_bytes_changed"]),
        "post_rsi_shard_sha256": post_inv["post_rsi_shard_sha256"], "final_delta_sha256": _sha256_file(delta_path),
    }
    _atomic_write_json(output_dir / "rsi_proof_scoreboard.json", scoreboard); return scoreboard
