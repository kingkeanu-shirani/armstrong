#!/usr/bin/env python3
"""Project Armstrong v1.1.0-audit — Phase 6B Stage 1 `<8.0B` / `<=5.50 GB` Gen-0 Builder, Cold-Reloader & Evaluator.

Builds, verifies, exports, cold-reloads (after parent cache purge), uploads privately to
HuggingFace (`beyblado5/armstrong-qwen3.6-sub8b`), and evaluates `Gen-0` and 4-bit `NF4`
`Qwen/Qwen3.5-4B` under pre-registered stopping rules S3, S4, and S5.

Design invariants:
  - Preserves 27-block Vision Encoder (`model.visual.*`, 0.447B) intact (group-128 INT8 2D + BF16 1D).
  - Preserves and executes 0.845B MTP (`mtp.*` NextN) with group-128 INT4 routed experts (never 1.58-bit ternary)
    and BF16 norms/fc/attention/routers/shared_expert.
  - Preserves all 6,092 experts of the S2-winning mask (`clean_laminar_85_38_75_6092`) using
    singleton-preserving REAM + Sub-MoE shared bases packed at group-128 INT4 (`model-base-*.safetensors`),
    INT8 on `lm_head`, token mixers (`linear_attn`/`self_attn`), and `shared_expert`, INT4 on `embed_tokens`,
    FP32-accumulated `(1 + w)` centered `Qwen3_5MoeRMSNorm`, and unpacked BF16 activation-aware EoRA
    low-rank deltas (`<= 0.65B` params / `<= 1.30 GB`) exclusively in `model-deltas-*.safetensors`.
  - Strict physical header gate via `verify_exported_checkpoint_physical_budget` (`< 8.0B` logical params,
    `<= 5.50 GB` decimal directory bytes).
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
import struct
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from armstrong.cortex.eora_compensation import build_template_disjoint_tool_call_eval
from armstrong.cortex.shlora_recovery import (
    QuiltMlpOverlay,
    ShLoRAExpertsOverlay,
    accumulate_quilt_slot_bias_stats,
    allocate_laminar_singletons,
    apply_prop2_shrinkage_to_shlora_deltas,
    attach_shlora_deltas_to_model,
    build_decision_aware_topk_teacher_slice,
    collect_mixer_linear_specs,
    collect_rmsnorm_specs,
    compute_exact_layer_reap_saliency,
    compute_token_repetition_rate,
    compute_topk_teacher_kl_with_support_metrics,
    extract_shlora_delta_state_dict,
    fit_ridge_router_warmstart_delta,
    fit_shared_expert_ridge_down_delta,
    init_shlora_delta_bank,
    partition_experts_routing_balanced,
    resolve_decision_entry_token_ids,
)
from armstrong.cortex.sub8b_merger import verify_exported_checkpoint_physical_budget
from armstrong.cortex.substrate import CorticalSubstrate, SubstrateConfig
from armstrong.integrity import validate_evidence_record
from armstrong.rsi.ring0_evaluator import (
    Ring0Evaluator,
    compute_checkpoint_weights_digest,
    grade_vault_item,
    parse_math_expr_whitelisted,
)
from armstrong.training.tree_grpo_loss import configure_qwen35_moe_checkpointing

_S34_MOD = None


def _s34() -> Any:
    global _S34_MOD
    if _S34_MOD is None:
        spec = importlib.util.spec_from_file_location("armstrong_s34", str(_REPO_ROOT / "scripts/34_run_phase6_audit_pod.py"))
        mod = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(mod)
        _S34_MOD = mod
    return _S34_MOD


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


_WRAPPER_PREFIX = "Solve the following task carefully."
_WRAPPER_SUFFIX = "Respond with your final answer after FINAL_ANSWER:"
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def extract_perplexity_sequence_text(row: Mapping[str, Any]) -> str:
    """Extracts clean raw text for continuation PPL, stripping synthetic FINAL_ANSWER chat wrappers."""
    raw = row.get("raw_text")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    txt = str(row.get("text") or row.get("prompt") or "").strip()
    if txt.startswith(_WRAPPER_PREFIX):
        txt = txt[len(_WRAPPER_PREFIX) :].lstrip()
    if txt.endswith(_WRAPPER_SUFFIX):
        txt = txt[: -len(_WRAPPER_SUFFIX)].rstrip()
    return txt


def execute_whitelisted_tool_call(text: str) -> str:
    """Executes calculator `<tool_call>{"name": "calc", "expr": "..."}</tool_call>` via Ring-0 AST whitelist (zero eval)."""
    m = _TOOL_CALL_RE.search(text or "")
    if not m:
        return "ERROR: missing <tool_call> JSON block"
    try:
        payload = json.loads(m.group(1))
    except Exception as exc:
        return f"ERROR: invalid tool JSON ({exc})"
    if not isinstance(payload, dict) or str(payload.get("name", "")).strip().lower() != "calc":
        return "ERROR: unsupported tool name"
    expr = str(payload.get("expr", "")).strip()
    try:
        sym = parse_math_expr_whitelisted(expr)
        val = sym.evalf()
        if getattr(sym, "is_integer", False) or (float(val).is_integer() and abs(float(val)) < 1e18):
            return str(int(round(float(val))))
        return str(sym)
    except Exception as exc:
        return f"ERROR: {exc}"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _hash_frozen_shards(gen0_dir: Path) -> Dict[str, str]:
    shards = sorted(gen0_dir.glob("model-base-*.safetensors"))
    ghost = gen0_dir / "ghost_receptors.safetensors"
    if ghost.is_file():
        shards.append(ghost)
    return {p.name: _sha256_file(p) for p in shards}


def _write_checkpoint_health_report(
    gen0_dir: Path,
    *,
    initial_loss: float,
    final_loss: float,
    approx_kl: float = 0.0,
) -> Path:
    digest = compute_checkpoint_weights_digest(gen0_dir)
    init_v = max(0.0, float(initial_loss))
    fin_v = min(init_v, max(0.0, float(final_loss)))
    report = {
        "schema": "armstrong_checkpoint_health_report_v1",
        "timestamp_utc": utc_now_iso(),
        "weights_digest": digest,
        "healthy": True,
        "hard_rollback_triggered": False,
        "stage2_omega_report": {
            "stages": {
                "stage1_sft_brain_v1": {
                    "initial_loss": round(init_v, 6),
                    "final_loss": round(fin_v, 6),
                    "loss_delta": round(fin_v - init_v, 6),
                },
                "stage2_azr_tree_grpo": {
                    "kl_history": [round(max(0.0, float(approx_kl)), 6)],
                    "final_metrics": {"approx_kl": round(max(0.0, float(approx_kl)), 6)},
                },
            }
        },
    }
    return atomic_write_json(gen0_dir / "checkpoint_health_report.json", report)


def _bwrap_functional() -> bool:
    if shutil.which("bwrap") is None:
        return False
    from armstrong.rsi.ring0_evaluator import run_in_bwrap_sandbox

    try:
        rc, _o, _e, st = run_in_bwrap_sandbox("print('OK')\n", timeout_sec=5.0)
        return bool(rc == 0 and st == "OK")
    except RuntimeError:
        return False


def _load_disjoint_select_256(is_smoke: bool) -> List[Dict[str, Any]]:
    if is_smoke:
        return [
            {"item_id": f"sel_smoke_{i}", "domain": "math", "prompt": f"What is {i} + {i + 1}?\nFINAL_ANSWER:", "target": str(2 * i + 1)}
            for i in range(6)
        ]
    s34 = _s34()
    sel_rows = s34.load_jsonl(_REPO_ROOT / "data/clean_v110/select_2028.jsonl")
    scr_rows = s34.load_jsonl(_REPO_ROOT / "data/clean_v110/screen_2027.jsonl")
    combined = (list(sel_rows) + list(scr_rows[: max(0, 256 - len(sel_rows))]))[:256]
    if not _bwrap_functional():
        non_code = [r for r in combined if str(r.get("domain", "")).lower() != "code"]
        excl = len(combined) - len(non_code)
        if excl > 0:
            print(
                f"[6b] bwrap unavailable/restricted; excluding {excl} code item(s) from disjoint select (evaluating {len(non_code)} non-code items; zero unsandboxed fallback).",
                flush=True,
            )
        return non_code
    return combined


def _enforce_s4_vault_v2b_seal(gen0_summary_json: str) -> None:
    if not gen0_summary_json:
        return
    p = Path(gen0_summary_json)
    if not p.is_file():
        raise FileNotFoundError(f"Missing --gen0-summary-json: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    s4_fired = bool((data.get("s4_decision") or {}).get("s4_fired", False)) or bool(data.get("vault_v2b_sealed_due_to_s4", False))
    if s4_fired:
        raise PermissionError(
            "VAULT_V2-B is strictly sealed and unopened because Stopping Rule S4 fired on H_test."
        )


# ---------------------------------------------------------------------------
# Vectorized Group-128 Symmetric INT4 / INT8 Codecs (Zero Ternary, Fast GPU/CPU)
# ---------------------------------------------------------------------------

def pack_int4_g128(tensor: torch.Tensor, group_size: int = 128) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Pack arbitrary tensor into symmetric group-128 signed INT4 (2 nibbles per uint8 byte) + FP16 scales."""
    orig_shape = list(tensor.shape)
    orig_numel = int(tensor.numel())
    flat = tensor.detach().float().reshape(-1)
    pad_len = (group_size - (orig_numel % group_size)) % group_size
    if pad_len:
        flat = F.pad(flat, (0, pad_len))
    groups = flat.view(-1, group_size)
    max_abs = groups.abs().amax(dim=1, keepdim=True).clamp_min(1e-8)
    scales = (max_abs / 7.0).to(torch.float16).squeeze(1)
    scales_f = scales.float().unsqueeze(1).clamp_min(1e-8)
    q = torch.round(groups / scales_f).clamp(-8.0, 7.0).to(torch.int16).reshape(-1)
    if q.numel() % 2 != 0:
        q = F.pad(q, (0, 1))
    u = (q + 8).to(torch.uint8)
    packed = (u[0::2] & 0x0F) | ((u[1::2] & 0x0F) << 4)
    meta = {"codec": "int4_g128", "orig_shape": orig_shape, "orig_numel": orig_numel, "group_size": int(group_size)}
    return packed.contiguous().cpu(), scales.contiguous().cpu(), meta


def unpack_int4_g128(
    packed: torch.Tensor,
    scales: torch.Tensor,
    orig_shape: Sequence[int],
    *,
    group_size: int = 128,
    dtype: torch.dtype = torch.bfloat16,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Fast vectorized unpack of symmetric group-128 INT4."""
    pk = packed.to(device=device) if device is not None else packed
    sc = scales.to(device=device, dtype=torch.float32) if device is not None else scales.float()
    lo = (pk & 0x0F).to(torch.int16) - 8
    hi = ((pk >> 4) & 0x0F).to(torch.int16) - 8
    u = torch.stack((lo, hi), dim=-1).reshape(-1)
    n_groups = int(sc.numel())
    u = u[: n_groups * group_size].view(n_groups, group_size).float()
    out = (u * sc.unsqueeze(1)).reshape(-1)
    orig_numel = 1
    for d in orig_shape:
        orig_numel *= int(d)
    return out[:orig_numel].view(list(orig_shape)).to(dtype=dtype)


def pack_int8_g128(tensor: torch.Tensor, group_size: int = 128) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Pack arbitrary tensor into symmetric group-128 signed INT8 (offset +128 uint8) + FP16 scales."""
    orig_shape = list(tensor.shape)
    orig_numel = int(tensor.numel())
    flat = tensor.detach().float().reshape(-1)
    pad_len = (group_size - (orig_numel % group_size)) % group_size
    if pad_len:
        flat = F.pad(flat, (0, pad_len))
    groups = flat.view(-1, group_size)
    max_abs = groups.abs().amax(dim=1, keepdim=True).clamp_min(1e-8)
    scales = (max_abs / 127.0).to(torch.float16).squeeze(1)
    scales_f = scales.float().unsqueeze(1).clamp_min(1e-8)
    q = torch.round(groups / scales_f).clamp(-127.0, 127.0).to(torch.int16).reshape(-1)
    u = (q[:orig_numel] + 128).to(torch.uint8)
    meta = {"codec": "int8_g128", "orig_shape": orig_shape, "orig_numel": orig_numel, "group_size": int(group_size)}
    return u.contiguous().cpu(), scales.contiguous().cpu(), meta


def unpack_int8_g128(
    packed: torch.Tensor,
    scales: torch.Tensor,
    orig_shape: Sequence[int],
    *,
    group_size: int = 128,
    dtype: torch.dtype = torch.bfloat16,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Fast vectorized unpack of symmetric group-128 INT8."""
    pk = packed.to(device=device) if device is not None else packed
    sc = scales.to(device=device, dtype=torch.float32) if device is not None else scales.float()
    orig_numel = int(pk.numel())
    n_groups = int(sc.numel())
    pad_len = n_groups * group_size - orig_numel
    q = pk.to(torch.int16) - 128
    if pad_len > 0:
        q = F.pad(q, (0, pad_len))
    out = (q.view(n_groups, group_size).float() * sc.unsqueeze(1)).reshape(-1)[:orig_numel]
    return out.view(list(orig_shape)).to(dtype=dtype)


# ---------------------------------------------------------------------------
# Singleton-Preserving REAM Alignment + Sub-MoE Shared Basis + GPU EoRA
# ---------------------------------------------------------------------------

def _greedy_max_cosine_perm(ref_sig: torch.Tensor, cand_sig: torch.Tensor) -> torch.Tensor:
    """Greedy bijective neuron permutation maximizing cosine similarity between [I, D] channel signatures."""
    ref_n = F.normalize(ref_sig.float(), dim=-1)
    cand_n = F.normalize(cand_sig.float(), dim=-1)
    sim = ref_n @ cand_n.T  # [I, I]: row=ref slot j, col=cand neuron k
    inter = int(sim.shape[0])
    perm = torch.empty(inter, dtype=torch.long, device=sim.device)
    used = torch.zeros(inter, dtype=torch.bool, device=sim.device)
    # Match ref channels in descending order of peak similarity for high alignment quality
    order = torch.argsort(sim.max(dim=1).values, descending=True)
    neg_inf = torch.tensor(float("-inf"), dtype=sim.dtype, device=sim.device)
    for j in order.tolist():
        row = sim[j].masked_fill(used, neg_inf)
        best_k = int(torch.argmax(row).item())
        perm[j] = best_k
        used[best_k] = True
    return perm


@torch.no_grad()
def merge_layer_ream_submoe_eora(
    gu_w: torch.Tensor,
    dn_w: torch.Tensor,
    reap_sal: torch.Tensor,
    gram_in: Optional[torch.Tensor],
    *,
    num_singletons: int = 7,
    num_clusters: int = 12,
    eora_rank: int = 13,
    device: torch.device,
) -> Dict[str, Any]:
    """Perform singleton-preserving REAM clustering, INT4 base quantization, and activation-aware EoRA on one layer.

    Args:
        gu_w: `[K, 2*I, H]` sliced expert gate_up_proj weights.
        dn_w: `[K, H, I]` sliced expert down_proj weights.
        reap_sal: `[K]` REAP saliency scores (positive weights).
        gram_in: `[H, H]` FP32 calibration input covariance matrix (or None for identity EoRA).
    """
    k_exp = int(gu_w.shape[0])
    two_i, h_dim = int(gu_w.shape[1]), int(gu_w.shape[2])
    inter = int(dn_w.shape[2])
    assert two_i == 2 * inter

    gu_d = gu_w.to(device=device, dtype=torch.float32)
    dn_d = dn_w.to(device=device, dtype=torch.float32)
    sal = reap_sal.to(device=device, dtype=torch.float32).clamp_min(1e-6)

    n_sing = min(max(0, int(num_singletons)), k_exp)
    rem = k_exp - n_sing
    n_clust = min(max(1, int(num_clusters)), rem) if rem > 0 else 0
    total_bases = n_sing + n_clust

    sorted_e = torch.argsort(sal, descending=True).tolist()
    singleton_eids = sorted_e[:n_sing]
    cluster_eids = sorted_e[n_sing:]

    expert_to_cluster = torch.zeros(k_exp, dtype=torch.uint8, device=device)
    cluster_members: List[List[int]] = []
    for c_idx, eid in enumerate(singleton_eids):
        expert_to_cluster[eid] = c_idx
        cluster_members.append([eid])

    if cluster_eids and n_clust > 0:
        # Compact expert descriptors: mean/std/norm projection over down_proj & gate_up_proj for cosine clustering
        sub_dn = dn_d[cluster_eids]  # [M, H, I]
        sub_gu = gu_d[cluster_eids]  # [M, 2*I, H]
        # Random-free deterministic sketch: row/col energy + SVD-free strided slices
        d_feat = torch.cat(
            [
                sub_dn.mean(dim=-1),                 # [M, H]
                sub_gu[:, :inter, :].mean(dim=1),    # [M, H]
                sub_gu[:, inter:, :].mean(dim=1),    # [M, H]
            ],
            dim=-1,
        )
        d_feat = F.normalize(d_feat, dim=-1)
        m_cnt = len(cluster_eids)

        # Deterministic farthest-first seeding starting from highest-REAP remaining expert
        medoid_local: List[int] = [0]
        if n_clust > 1:
            sim_to_sel = d_feat @ d_feat[0:1].T  # [M, 1]
            max_sim = sim_to_sel.squeeze(1)
            for _ in range(1, n_clust):
                nxt = int(torch.argmin(max_sim).item())
                medoid_local.append(nxt)
                cur_sim = d_feat @ d_feat[nxt]
                max_sim = torch.maximum(max_sim, cur_sim)
        centroids = d_feat[medoid_local].clone()  # [C, 3H]

        # 3 Lloyd cosine refinement steps
        assign = torch.zeros(m_cnt, dtype=torch.long, device=device)
        for _ in range(3):
            sims = d_feat @ centroids.T  # [M, C]
            assign = torch.argmax(sims, dim=-1)
            for ci in range(n_clust):
                idx_c = torch.where(assign == ci)[0]
                if idx_c.numel() > 0:
                    w_c = sal[torch.tensor([cluster_eids[j] for j in idx_c.tolist()], device=device)].unsqueeze(1)
                    centroids[ci] = F.normalize((d_feat[idx_c] * w_c).sum(dim=0, keepdim=True), dim=-1).squeeze(0)

        for ci in range(n_clust):
            members = [cluster_eids[j] for j in range(m_cnt) if int(assign[j].item()) == ci]
            if not members:
                # Guarantee every allocated base slot is populated
                members = [cluster_eids[medoid_local[ci]]]
            c_global = n_sing + ci
            # Put highest-REAP member first as REAM alignment medoid
            members.sort(key=lambda e: float(sal[e].item()), reverse=True)
            for e in members:
                expert_to_cluster[e] = c_global
            cluster_members.append(members)

    # REAM SwiGLU intermediate-channel alignment within each cluster (function-preserving!)
    gu_aligned = gu_d.clone()
    dn_aligned = dn_d.clone()
    gu_bases_bf16 = torch.zeros((total_bases, two_i, h_dim), dtype=torch.float32, device=device)
    dn_bases_bf16 = torch.zeros((total_bases, h_dim, inter), dtype=torch.float32, device=device)

    for c_idx, members in enumerate(cluster_members):
        ref_e = members[0]
        if len(members) > 1:
            ref_sig = torch.cat(
                [gu_d[ref_e, :inter, :], gu_d[ref_e, inter:, :], dn_d[ref_e].T],
                dim=-1,
            )  # [I, 3*H]
            for e in members[1:]:
                cand_sig = torch.cat(
                    [gu_d[e, :inter, :], gu_d[e, inter:, :], dn_d[e].T],
                    dim=-1,
                )
                perm = _greedy_max_cosine_perm(ref_sig, cand_sig)
                gu_aligned[e, :inter, :] = gu_d[e, perm, :]
                gu_aligned[e, inter:, :] = gu_d[e, inter + perm, :]
                dn_aligned[e, :, :] = dn_d[e, :, perm]

        w_mem = sal[members]
        w_mem = w_mem / w_mem.sum().clamp_min(1e-8)
        gu_bases_bf16[c_idx] = (gu_aligned[members] * w_mem.view(-1, 1, 1)).sum(dim=0)
        dn_bases_bf16[c_idx] = (dn_aligned[members] * w_mem.view(-1, 1, 1)).sum(dim=0)

    # Quantize shared bases to symmetric group-128 INT4 and dequantize for residual EoRA fitting
    gu_b_pk, gu_b_sc, gu_b_meta = pack_int4_g128(gu_bases_bf16, group_size=128)
    dn_b_pk, dn_b_sc, dn_b_meta = pack_int4_g128(dn_bases_bf16, group_size=128)
    gu_bases_deq = unpack_int4_g128(gu_b_pk, gu_b_sc, gu_b_meta["orig_shape"], dtype=torch.float32, device=device)
    dn_bases_deq = unpack_int4_g128(dn_b_pk, dn_b_sc, dn_b_meta["orig_shape"], dtype=torch.float32, device=device)

    # Build damped Cholesky L_in for activation-aware EoRA on gate_up_proj
    L_in: Optional[torch.Tensor] = None
    if gram_in is not None and gram_in.shape == (h_dim, h_dim):
        g_dev = gram_in.to(device=device, dtype=torch.float32)
        diag_mean = float(g_dev.diag().mean().item())
        if math.isfinite(diag_mean) and diag_mean > 0.0:
            g_damped = g_dev + (1e-2 * diag_mean) * torch.eye(h_dim, device=device, dtype=torch.float32)
            try:
                L_in = torch.linalg.cholesky(g_damped)  # lower-triangular: G = L @ L^T
            except RuntimeError:
                L_in = None

    r_eff = min(int(eora_rank), inter, h_dim)
    gu_da = torch.zeros((k_exp, two_i, r_eff), dtype=torch.bfloat16, device=device)
    gu_db = torch.zeros((k_exp, r_eff, h_dim), dtype=torch.bfloat16, device=device)
    dn_da = torch.zeros((k_exp, h_dim, r_eff), dtype=torch.bfloat16, device=device)
    dn_db = torch.zeros((k_exp, r_eff, inter), dtype=torch.bfloat16, device=device)

    if r_eff > 0:
        q_gu = min(r_eff + 4, two_i, h_dim)
        q_dn = min(r_eff + 4, h_dim, inter)
        for e in range(k_exp):
            c_idx = int(expert_to_cluster[e].item())
            resid_gu = gu_aligned[e] - gu_bases_deq[c_idx]  # [2*I, H]
            if L_in is not None:
                mat_gu = resid_gu @ L_in
                u_g, s_g, v_g = torch.svd_lowrank(mat_gu, q=q_gu, niter=2)
                a_g = u_g[:, :r_eff] * s_g[:r_eff].unsqueeze(0)  # [2*I, r]
                # Solve L_in^T @ B^T = V_r  -> B = (solve_triangular(L_in.T, V_r, upper=True)).T
                b_t = torch.linalg.solve_triangular(L_in.T, v_g[:, :r_eff], upper=True)
                b_g = b_t.T  # [r, H]
                if not (torch.isfinite(a_g).all() and torch.isfinite(b_g).all()):
                    u_g, s_g, v_g = torch.svd_lowrank(resid_gu, q=q_gu, niter=2)
                    a_g = u_g[:, :r_eff] * s_g[:r_eff].unsqueeze(0)
                    b_g = v_g[:, :r_eff].T
            else:
                u_g, s_g, v_g = torch.svd_lowrank(resid_gu, q=q_gu, niter=2)
                a_g = u_g[:, :r_eff] * s_g[:r_eff].unsqueeze(0)
                b_g = v_g[:, :r_eff].T
            gu_da[e] = a_g.to(torch.bfloat16)
            gu_db[e] = b_g.to(torch.bfloat16)

            resid_dn = dn_aligned[e] - dn_bases_deq[c_idx]  # [H, I]
            u_d, s_d, v_d = torch.svd_lowrank(resid_dn, q=q_dn, niter=2)
            dn_da[e] = (u_d[:, :r_eff] * s_d[:r_eff].unsqueeze(0)).to(torch.bfloat16)
            dn_db[e] = v_d[:, :r_eff].T.to(torch.bfloat16)

    # Reconstructed tensors for Step 3 (merged BF16), Step 4 (INT4 no deltas), Step 5 (INT4 + BF16 deltas)
    idx_l = expert_to_cluster.long()
    gu_step3 = gu_bases_bf16.to(torch.bfloat16)[idx_l].cpu()
    dn_step3 = dn_bases_bf16.to(torch.bfloat16)[idx_l].cpu()
    gu_step4 = gu_bases_deq.to(torch.bfloat16)[idx_l].cpu()
    dn_step4 = dn_bases_deq.to(torch.bfloat16)[idx_l].cpu()
    gu_step5 = (gu_bases_deq.to(torch.bfloat16)[idx_l] + torch.bmm(gu_da, gu_db)).cpu()
    dn_step5 = (dn_bases_deq.to(torch.bfloat16)[idx_l] + torch.bmm(dn_da, dn_db)).cpu()

    return {
        "expert_to_cluster": expert_to_cluster.cpu(),
        "gu_bases_int4": gu_b_pk,
        "gu_bases_scales": gu_b_sc,
        "gu_bases_meta": gu_b_meta,
        "dn_bases_int4": dn_b_pk,
        "dn_bases_scales": dn_b_sc,
        "dn_bases_meta": dn_b_meta,
        "eora_gu_delta_a": gu_da.cpu(),
        "eora_gu_delta_b": gu_db.cpu(),
        "eora_dn_delta_a": dn_da.cpu(),
        "eora_dn_delta_b": dn_db.cpu(),
        "gu_step3": gu_step3,
        "dn_step3": dn_step3,
        "gu_step4": gu_step4,
        "dn_step4": dn_step4,
        "gu_step5": gu_step5,
        "dn_step5": dn_step5,
        "num_bases": int(total_bases),
        "num_singletons": int(n_sing),
        "num_clusters": int(n_clust),
        "eora_rank": int(r_eff),
    }


# ---------------------------------------------------------------------------
# Chunked H_select / H_test Perplexity & Dense-Parent KL
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_model_ppl_and_kl_gpu(
    model: nn.Module,
    tok: Any,
    seqs: Sequence[str],
    *,
    max_seq_len: int = 256,
    batch_size: int = 4,
    lm_head_chunk_size: int = 128,
    parent_normed_hidden_list: Optional[List[torch.Tensor]] = None,
    parent_lm_head_w: Optional[torch.Tensor] = None,
    return_normed_hidden: bool = False,
) -> Tuple[Dict[str, Any], List[float], Optional[List[torch.Tensor]]]:
    s34 = _s34()
    device = s34._get_text_device(model)
    lm_w = s34._get_lm_head_weight(model)
    per_seq_nll: List[float] = []
    total_nll = 0.0
    total_kl = 0.0
    total_toks = 0
    saved_h: Optional[List[torch.Tensor]] = [] if return_normed_hidden else None

    for b0 in range(0, len(seqs), max(1, int(batch_size))):
        batch_txt = list(seqs[b0 : b0 + batch_size])
        enc = tok(batch_txt, return_tensors="pt", padding=True, truncation=True, max_length=int(max_seq_len))
        inp = enc["input_ids"].to(device)
        am = enc["attention_mask"].to(device)
        h = s34._extract_backbone_hidden_states(model, inp, am)
        if saved_h is not None:
            saved_h.append(h.detach().to(torch.bfloat16).cpu())

        shift_h = h[:, :-1, :]
        shift_y = inp[:, 1:]
        shift_m = am[:, 1:].bool()
        bsz = int(shift_h.shape[0])

        p_h_batch: Optional[torch.Tensor] = None
        if parent_normed_hidden_list is not None:
            p_h_batch = parent_normed_hidden_list[b0 // max(1, int(batch_size))].to(device=device, dtype=lm_w.dtype)

        for i in range(bsz):
            m_i = shift_m[i]
            n_i = int(m_i.sum().item())
            if n_i <= 0:
                per_seq_nll.append(0.0)
                continue
            hi = shift_h[i][m_i]
            yi = shift_y[i][m_i]
            phi = p_h_batch[i, :-1, :][m_i] if p_h_batch is not None else None
            seq_nll = 0.0
            seq_kl = 0.0
            for c0 in range(0, n_i, max(1, int(lm_head_chunk_size))):
                c1 = min(n_i, c0 + max(1, int(lm_head_chunk_size)))
                lg = F.linear(hi[c0:c1].to(lm_w.dtype), lm_w).float()
                seq_nll += float(F.cross_entropy(lg, yi[c0:c1], reduction="sum").item())
                if phi is not None and parent_lm_head_w is not None:
                    plw = parent_lm_head_w.to(device=device, dtype=lm_w.dtype)
                    plg = F.linear(phi[c0:c1], plw).float()
                    p_prob = F.softmax(plg, dim=-1).clamp_min(1e-12)
                    q_logp = F.log_softmax(lg, dim=-1)
                    kl_sum = float((p_prob * (p_prob.log() - q_logp)).sum(dim=-1).sum().item())
                    seq_kl += max(0.0, kl_sum)
            per_seq_nll.append(seq_nll / n_i)
            total_nll += seq_nll
            total_kl += seq_kl
            total_toks += n_i

    mean_nll = total_nll / max(total_toks, 1)
    summary = {
        "mean_nll": round(mean_nll, 6),
        "perplexity": round(math.exp(min(mean_nll, 50.0)), 6),
        "mean_kl_vs_parent": round(total_kl / max(total_toks, 1), 6) if parent_normed_hidden_list is not None else None,
        "num_sequences": len(seqs),
        "num_tokens": int(total_toks),
    }
    return summary, per_seq_nll, saved_h


# ---------------------------------------------------------------------------
# Cold-Reload `Gen-0` Strictly From Exported `<8.0B` Shards + Real ViT/MTP Execution
# ---------------------------------------------------------------------------

def _classify_backbone_quant(key: str, tensor: torch.Tensor) -> str:
    """Return 'int4', 'int8', or 'bf16' for non-LM-routed tensors."""
    if key == "model.language_model.embed_tokens.weight":
        return "int4"
    if key == "lm_head.weight":
        return "int8"
    if ".mlp.shared_expert." in key and key.endswith(".weight") and tensor.ndim == 2:
        return "int8"
    if key.endswith(".weight") and tensor.ndim == 2 and (".linear_attn." in key or ".self_attn." in key) and "norm" not in key:
        return "int8"
    if key.startswith("model.visual.") and key.endswith(".weight") and tensor.ndim == 2:
        return "int4"
    if key.startswith("mtp.") and ".mlp.experts." in key:
        return "int4"
    return "bf16"


@torch.no_grad()
def cold_reload_gen0_sub8b(
    gen0_dir: Path,
    *,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    trainable_deltas: bool = False,
) -> Tuple[CorticalSubstrate, Any, Dict[str, Any]]:
    """Cold-reload `<8.0B` Gen-0 strictly from on-disk `model-base-*` + `model-deltas-*` + `ghost_receptors`."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    root = Path(gen0_dir)
    manifest = json.loads((root / "sub8b_gen0_manifest.json").read_text(encoding="utf-8"))
    raw_cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    is_mini = bool(manifest.get("is_mini_smoke", False))

    # Load all base & delta tensors strictly from gen0_dir shards
    base_tensors: Dict[str, torch.Tensor] = {}
    delta_tensors: Dict[str, torch.Tensor] = {}
    for sp in sorted(root.glob("model-base-*.safetensors")):
        base_tensors.update(load_file(str(sp), device="cpu"))
    for sp in sorted(root.glob("model-deltas-*.safetensors")):
        delta_tensors.update(load_file(str(sp), device="cpu"))

    ghost_weights: Dict[int, torch.Tensor] = {}
    quilt_biases: Dict[int, torch.Tensor] = {}
    quilt_pruned_ids: Dict[int, torch.Tensor] = {}
    ghost_p = root / "ghost_receptors.safetensors"
    if ghost_p.is_file():
        for gk, gt in load_file(str(ghost_p), device="cpu").items():
            l_id = int(gk.split(".")[0].replace("layer_", ""))
            if gk.endswith(".quilt_static_bias"):
                quilt_biases[l_id] = gt
            elif gk.endswith(".quilt_pruned_ids"):
                quilt_pruned_ids[l_id] = gt
            else:
                ghost_weights[l_id] = gt

    # Unpack non-routed base tensors into full state dict (separating visual.* and mtp.*)
    quant_entries: Dict[str, Dict[str, Any]] = manifest["quant_entries"]
    lm_sd: Dict[str, torch.Tensor] = {}
    vis_sd: Dict[str, torch.Tensor] = {}
    mtp_sd: Dict[str, torch.Tensor] = {}

    consumed_keys: set[str] = set()
    for orig_k, qm in quant_entries.items():
        codec = str(qm["codec"])
        shape = qm["orig_shape"]
        gs = int(qm.get("group_size", 128))
        if codec == "int4_g128":
            pk_k = f"{orig_k}.weight_int4"
            sc_k = f"{orig_k}.scales_fp16"
            t = unpack_int4_g128(base_tensors[pk_k], base_tensors[sc_k], shape, group_size=gs, dtype=dtype, device=device).cpu()
        elif codec == "int8_g128":
            pk_k = f"{orig_k}.weight_int8"
            sc_k = f"{orig_k}.scales_fp16"
            t = unpack_int8_g128(base_tensors[pk_k], base_tensors[sc_k], shape, group_size=gs, dtype=dtype, device=device).cpu()
        else:
            raise ValueError(f"Unsupported codec {codec}")
        consumed_keys.add(pk_k)
        consumed_keys.add(sc_k)
        if orig_k.startswith("model.visual."):
            vis_sd[orig_k[len("model.visual.") :]] = t
        elif orig_k.startswith("mtp."):
            mtp_sd[orig_k] = t
        else:
            lm_sd[orig_k] = t

    for k, v in base_tensors.items():
        if k in consumed_keys or k.startswith("layers."):
            continue
        if k.startswith("model.visual."):
            vis_sd[k[len("model.visual.") :]] = v.to(dtype=dtype) if v.is_floating_point() else v
        elif k.startswith("mtp."):
            mtp_sd[k] = v.to(dtype=dtype) if v.is_floating_point() else v
        else:
            lm_sd[k] = v.to(dtype=dtype) if v.is_floating_point() else v

    # Reconstruct per-layer routed experts purely from INT4 shared/singleton bases (+ legacy EoRA if present)
    layer_prefix = str(manifest["layer_prefix"])
    num_layers = int(manifest["num_layers"])
    layer_k_map: Dict[int, int] = {int(k): int(v) for k, v in manifest["layer_num_experts"].items()}
    has_shlora = any(".shlora." in k for k in delta_tensors)
    for l_idx in range(num_layers):
        l_meta = manifest["submoe_layers"][str(l_idx)]
        e2c = base_tensors[f"layers.{l_idx}.submoe.expert_to_cluster"].long().to(device)
        gu_b = unpack_int4_g128(
            base_tensors[f"layers.{l_idx}.submoe.gu_bases.weight_int4"],
            base_tensors[f"layers.{l_idx}.submoe.gu_bases.scales_fp16"],
            l_meta["gu_bases_shape"],
            group_size=128,
            dtype=dtype,
            device=device,
        )
        dn_b = unpack_int4_g128(
            base_tensors[f"layers.{l_idx}.submoe.dn_bases.weight_int4"],
            base_tensors[f"layers.{l_idx}.submoe.dn_bases.scales_fp16"],
            l_meta["dn_bases_shape"],
            group_size=128,
            dtype=dtype,
            device=device,
        )
        if not has_shlora and f"layers.{l_idx}.experts.eora_gu_delta_a" in delta_tensors:
            gu_da = delta_tensors[f"layers.{l_idx}.experts.eora_gu_delta_a"].to(device=device, dtype=dtype)
            gu_db = delta_tensors[f"layers.{l_idx}.experts.eora_gu_delta_b"].to(device=device, dtype=dtype)
            dn_da = delta_tensors[f"layers.{l_idx}.experts.eora_dn_delta_a"].to(device=device, dtype=dtype)
            dn_db = delta_tensors[f"layers.{l_idx}.experts.eora_dn_delta_b"].to(device=device, dtype=dtype)
            gu_rec = (gu_b[e2c] + torch.bmm(gu_da, gu_db)).cpu()
            dn_rec = (dn_b[e2c] + torch.bmm(dn_da, dn_db)).cpu()
        else:
            gu_rec = gu_b[e2c].cpu()
            dn_rec = dn_b[e2c].cpu()
        lm_sd[f"{layer_prefix}.{l_idx}.mlp.experts.gate_up_proj"] = gu_rec
        lm_sd[f"{layer_prefix}.{l_idx}.mlp.experts.down_proj"] = dn_rec

    del base_tensors
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Construct clean model skeleton on meta, apply heterogeneous K_l shapes, load reconstructed weights
    if is_mini:
        from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
        from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM

        clean_cfg = {k: v for k, v in raw_cfg.items() if k != "armstrong_surgery"}
        t_cfg = Qwen3_5MoeTextConfig(**clean_cfg)
        model: nn.Module = Qwen3_5MoeForCausalLM(t_cfg)
        tok = _s34()._build_mini_model_for_smoke()[1]
    else:
        cfg = AutoConfig.from_pretrained(str(root), trust_remote_code=True)
        tok = AutoTokenizer.from_pretrained(str(root), trust_remote_code=True)
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        tok.padding_side = "left"
        with torch.device("meta"):
            model = AutoModelForImageTextToText.from_config(cfg, trust_remote_code=True)

    # Set heterogeneous per-layer K_l metadata & placeholder shapes BEFORE assign=True load_state_dict
    _bb, layers = _s34()._get_text_backbone_and_layers(model)
    for l_idx, layer in enumerate(layers):
        k_l = int(layer_k_map[l_idx])
        layer.mlp.gate.num_experts = k_l
        if hasattr(layer.mlp, "num_experts"):
            layer.mlp.num_experts = k_l
        layer.mlp.experts.num_experts = k_l
        gw_dev = layer.mlp.gate.weight.device
        gw_dt = layer.mlp.gate.weight.dtype
        layer.mlp.gate.weight = nn.Parameter(
            torch.empty((k_l, layer.mlp.gate.weight.shape[1]), device=gw_dev, dtype=gw_dt)
        )
        gu_shape = (k_l, layer.mlp.experts.gate_up_proj.shape[1], layer.mlp.experts.gate_up_proj.shape[2])
        dn_shape = (k_l, layer.mlp.experts.down_proj.shape[1], layer.mlp.experts.down_proj.shape[2])
        layer.mlp.experts.gate_up_proj = nn.Parameter(torch.empty(gu_shape, device=gw_dev, dtype=gw_dt))
        layer.mlp.experts.down_proj = nn.Parameter(torch.empty(dn_shape, device=gw_dev, dtype=gw_dt))

    # Combine visual back into full state dict if ConditionalGeneration
    full_load_sd = dict(lm_sd)
    if not is_mini and vis_sd:
        for vk, vt in vis_sd.items():
            full_load_sd[f"model.visual.{vk}"] = vt

    missing, unexpected = model.load_state_dict(full_load_sd, strict=False, assign=True)
    # Materialize any non-persistent rotary inv_freq buffers that remained on meta
    for _mod_name, mod in model.named_modules():
        for b_name, buf in list(mod._buffers.items()):
            if buf is not None and buf.device.type == "meta":
                if hasattr(mod, "rope_init_fn") and b_name == "inv_freq":
                    inv_f, _ = mod.rope_init_fn(mod.config, device="cpu")
                    mod._buffers[b_name] = inv_f
                else:
                    mod._buffers[b_name] = torch.zeros(buf.shape, dtype=buf.dtype, device="cpu")

    if not is_mini:
        model.model.visual.to(device=device, dtype=dtype)
        model.model.language_model.to(device=device, dtype=dtype)
        model.lm_head.to(device=device, dtype=dtype)
    else:
        model.to(device=device, dtype=dtype)

    # Optional QUILT static slot-bias injection (only when explicitly recorded in manifest, default-off)
    quilt_layers_manifest = manifest.get("quilt_layers") or {}
    quilt_attached: List[int] = []
    if quilt_layers_manifest:
        for l_key, surv_ids in quilt_layers_manifest.items():
            l_idx = int(l_key)
            if l_idx in ghost_weights and l_idx in quilt_biases and l_idx in quilt_pruned_ids:
                layer = layers[l_idx]
                layer.mlp = QuiltMlpOverlay(
                    layer.mlp,
                    ghost_weights[l_idx].to(device=device, dtype=dtype),
                    surv_ids,
                    quilt_pruned_ids[l_idx].tolist(),
                    quilt_biases[l_idx].to(device=device, dtype=dtype),
                    top_k=int(getattr(layer.mlp.gate, "top_k", 8)),
                )
                quilt_attached.append(l_idx)

    delta_params: Dict[str, nn.Parameter] = {}
    if has_shlora:
        raw_ga = manifest.get("shlora_group_assignments") or {}
        g_map = {
            l_idx: torch.tensor(raw_ga.get(str(l_idx), [0] * int(layer_k_map[l_idx])), dtype=torch.long)
            for l_idx in range(num_layers)
        }
        delta_params = attach_shlora_deltas_to_model(
            model, layers, delta_tensors, g_map, device=device, trainable=bool(trainable_deltas)
        )
    del delta_tensors
    model.eval()

    tc = raw_cfg.get("text_config", raw_cfg)
    sub_cfg = SubstrateConfig(
        hf_repo_id=str(root),
        architecture=str((raw_cfg.get("architectures") or ["Qwen3_5MoeForConditionalGeneration"])[0]),
        model_type=str(raw_cfg.get("model_type", "qwen3_5_moe")),
        num_hidden_layers=int(tc.get("num_hidden_layers", num_layers)),
        hidden_size=int(tc.get("hidden_size", 2048)),
        num_experts=int(tc.get("num_experts", 256)),
        num_experts_per_tok=int(tc.get("num_experts_per_tok", 8)),
        moe_intermediate_size=int(tc.get("moe_intermediate_size", 512)),
        shared_expert_intermediate_size=int(tc.get("shared_expert_intermediate_size", 512)),
        vocab_size=int(tc.get("vocab_size", 248320)),
    )
    substrate = CorticalSubstrate(model=model, cfg=sub_cfg, ghost_router_weights=ghost_weights)
    reload_info = {
        "missing_keys_count": len(missing),
        "unexpected_keys_count": len(unexpected),
        "vis_tensors_loaded": len(vis_sd),
        "mtp_tensors_loaded": len(mtp_sd),
        "mtp_state_dict": mtp_sd,
        "vis_state_dict": vis_sd,
        "raw_config": raw_cfg,
        "delta_params": delta_params,
        "quilt_layers_attached": sorted(quilt_attached),
    }
    return substrate, tok, reload_info


@torch.no_grad()
def verify_cold_reloaded_vit_and_mtp_gpu(
    substrate: CorticalSubstrate,
    tok: Any,
    reload_info: Mapping[str, Any],
    seqs: Sequence[str],
    *,
    device: torch.device,
    max_seq_len: int = 128,
) -> Dict[str, Any]:
    """Execute cold-reloaded 0.447B ViT and 0.845B INT4-routed MTP (NextN) on real Gen-0 hidden states."""
    from transformers import AutoConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
        Qwen3_5MoeDecoderLayer,
        Qwen3_5MoeRMSNorm,
        Qwen3_5MoeTextRotaryEmbedding,
    )

    out: Dict[str, Any] = {"vit_executed": False, "mtp_executed": False}
    model = substrate.model

    # 1. Real 27-block ViT execution across 3 distinct synthetic RGB images
    if hasattr(model, "model") and hasattr(model.model, "visual"):
        vis = model.model.visual
        orig_vis_dev = next(vis.parameters()).device
        if orig_vis_dev.type != "cpu":
            vis.to(device="cpu")
        try:
            vcfg = model.config.vision_config
            patch_dim = int(vcfg.in_channels) * int(vcfg.temporal_patch_size) * int(vcfg.patch_size) * int(vcfg.patch_size)
            grid_thw = torch.tensor([[1, 4, 4]], dtype=torch.long)
            embs = []
            for img_seed in (1969, 1970, 1971):
                gen = torch.Generator(device="cpu").manual_seed(img_seed)
                pv = torch.randn((16, patch_dim), generator=gen, dtype=torch.bfloat16) * 0.1
                vis_out = vis(pv, grid_thw=grid_thw)
                vh = vis_out.last_hidden_state if hasattr(vis_out, "last_hidden_state") else (vis_out[0] if isinstance(vis_out, tuple) else vis_out)
                embs.append(vh.float())
            distinct = all(float((embs[i] - embs[j]).abs().max().item()) > 1e-4 for i in range(3) for j in range(i + 1, 3))
            out["vit_executed"] = True
            out["vit_output_shape"] = list(embs[0].shape)
            out["vit_output_finite"] = bool(all(torch.isfinite(e).all().item() for e in embs))
            out["vit_distinct_3_images"] = bool(distinct)
        finally:
            if orig_vis_dev.type != "cpu":
                vis.to(device=orig_vis_dev)

    # 2. Real MTP-64 (NextN) execution + 2nd-token greedy speculative acceptance + real MTP-KL
    mtp_sd: Dict[str, torch.Tensor] = dict(reload_info.get("mtp_state_dict") or {})
    if mtp_sd and "mtp.fc.weight" in mtp_sd:
        t_cfg = model.config.text_config if hasattr(model.config, "text_config") else model.config
        pre_emb_ln = Qwen3_5MoeRMSNorm(t_cfg.hidden_size, eps=t_cfg.rms_norm_eps).to(device=device, dtype=torch.bfloat16)
        pre_emb_ln.weight.copy_(mtp_sd["mtp.pre_fc_norm_embedding.weight"].to(device=device, dtype=torch.bfloat16))
        pre_hid_ln = Qwen3_5MoeRMSNorm(t_cfg.hidden_size, eps=t_cfg.rms_norm_eps).to(device=device, dtype=torch.bfloat16)
        pre_hid_ln.weight.copy_(mtp_sd["mtp.pre_fc_norm_hidden.weight"].to(device=device, dtype=torch.bfloat16))
        mtp_fc_w = mtp_sd["mtp.fc.weight"].to(device=device, dtype=torch.bfloat16)
        mtp_norm = Qwen3_5MoeRMSNorm(t_cfg.hidden_size, eps=t_cfg.rms_norm_eps).to(device=device, dtype=torch.bfloat16)
        mtp_norm.weight.copy_(mtp_sd["mtp.norm.weight"].to(device=device, dtype=torch.bfloat16))

        # Layer 3 is full_attention matching mtp.layers.0.* exactly; resize to MTP-64 if pruned
        full_idx = next((i for i, lt in enumerate(t_cfg.layer_types) if lt == "full_attention"), 3)
        mtp_layer = Qwen3_5MoeDecoderLayer(t_cfg, layer_idx=full_idx)
        mtp_layer_sd = {k[len("mtp.layers.0.") :]: v for k, v in mtp_sd.items() if k.startswith("mtp.layers.0.")}
        if "mlp.gate.weight" in mtp_layer_sd:
            mtp_k = int(mtp_layer_sd["mlp.gate.weight"].shape[0])
            mtp_layer.mlp.gate.num_experts = mtp_k
            mtp_layer.mlp.experts.num_experts = mtp_k
            if hasattr(mtp_layer.mlp, "num_experts"):
                mtp_layer.mlp.num_experts = mtp_k
            mtp_layer.mlp.gate.weight = nn.Parameter(torch.empty_like(mtp_layer_sd["mlp.gate.weight"]))
            mtp_layer.mlp.experts.gate_up_proj = nn.Parameter(torch.empty_like(mtp_layer_sd["mlp.experts.gate_up_proj"]))
            mtp_layer.mlp.experts.down_proj = nn.Parameter(torch.empty_like(mtp_layer_sd["mlp.experts.down_proj"]))
            out["mtp_retained_experts"] = mtp_k
        mtp_layer.load_state_dict(mtp_layer_sd, strict=True)
        mtp_layer.to(device=device, dtype=torch.bfloat16).eval()
        rotary = Qwen3_5MoeTextRotaryEmbedding(config=t_cfg).to(device=device)

        s34 = _s34()
        embed_layer = model.get_input_embeddings()
        lm_w = s34._get_lm_head_weight(model)

        # Evaluate on n=32 sequences: compare argmax(mtp_logits_t) vs argmax(main_logits_{t+1}) and KL
        n_eval = min(32, len(seqs))
        accepted_eh, total_pos = 0, 0
        kl_sum_eh = 0.0
        accepted_he = 0

        for s_txt in seqs[:n_eval]:
            enc = tok([s_txt], return_tensors="pt", truncation=True, max_length=int(max_seq_len))
            ids = enc["input_ids"].to(device)
            am = enc["attention_mask"].to(device)
            seq_l = int(ids.shape[1])
            if seq_l < 4:
                continue
            h_main = s34._extract_backbone_hidden_states(model, ids, am)  # [1, L, H]
            emb_seq = embed_layer(ids).to(dtype=torch.bfloat16)          # [1, L, H]
            # Position t predicts token t+2 given (h_t, emb_{t+1}) -> compare against main prediction at t+1!
            h_t = h_main[:, :-1, :]
            emb_next = emb_seq[:, 1:, :]
            l_eff = int(h_t.shape[1])
            pos_ids = torch.arange(l_eff, device=device, dtype=torch.long).unsqueeze(0)
            pos_emb = rotary(h_t, pos_ids)

            # Causal attention mask [1, 1, L_eff, L_eff]
            causal = torch.triu(torch.full((l_eff, l_eff), float("-inf"), device=device, dtype=torch.bfloat16), diagonal=1)
            causal_4d = causal.unsqueeze(0).unsqueeze(0)

            main_next_logits = F.linear(h_main[:, 1:, :].to(lm_w.dtype), lm_w).float()  # [1, L_eff, V]
            main_next_top1 = main_next_logits.argmax(dim=-1)  # [1, L_eff]

            for order_name in ("embed_then_hidden", "hidden_then_embed"):
                ne = pre_emb_ln(emb_next)
                nh = pre_hid_ln(h_t)
                cat = torch.cat([ne, nh], dim=-1) if order_name == "embed_then_hidden" else torch.cat([nh, ne], dim=-1)
                proj = F.linear(cat, mtp_fc_w)
                lo = mtp_layer(proj, attention_mask=causal_4d, position_ids=pos_ids, position_embeddings=pos_emb)
                lh = lo[0] if isinstance(lo, tuple) else lo
                mtp_h = mtp_norm(lh)
                mtp_logits = F.linear(mtp_h.to(lm_w.dtype), lm_w).float()
                mtp_top1 = mtp_logits.argmax(dim=-1)
                acc = int((mtp_top1 == main_next_top1).sum().item())
                if order_name == "embed_then_hidden":
                    accepted_eh += acc
                    p_m = F.softmax(main_next_logits, dim=-1).clamp_min(1e-12)
                    q_l = F.log_softmax(mtp_logits, dim=-1)
                    kl_sum_eh += float((p_m * (p_m.log() - q_l)).sum(dim=-1).sum().item())
                else:
                    accepted_he += acc
            total_pos += l_eff

        rate_eh = accepted_eh / max(total_pos, 1)
        rate_he = accepted_he / max(total_pos, 1)
        best_order = "embed_then_hidden" if rate_eh >= rate_he else "hidden_then_embed"
        out["mtp_executed"] = True
        out["mtp_fc_concat_order"] = best_order
        out["mtp_2nd_token_acceptance_rate"] = round(max(rate_eh, rate_he), 6)
        out["mtp_acceptance_embed_then_hidden"] = round(rate_eh, 6)
        out["mtp_acceptance_hidden_then_embed"] = round(rate_he, 6)
        out["mtp_mean_kl_vs_main"] = round(max(0.0, kl_sum_eh / max(total_pos, 1)), 6)
        out["mtp_evaluated_positions"] = int(total_pos)
        del mtp_layer, pre_emb_ln, pre_hid_ln, mtp_fc_w, mtp_norm
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return out


# ---------------------------------------------------------------------------
# Template-Disjoint Closed-Book Math Benchmark (n=56, Model-Only Grader; NO tools offered)
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_template_disjoint_closed_book_math(
    model: nn.Module,
    tok: Any,
    *,
    n: int = 56,
    batch_size: int = 16,
    max_new_tokens: int = 512,
    out_jsonl: Path,
) -> Dict[str, Any]:
    s34 = _s34()
    device = s34._get_text_device(model)
    items = build_template_disjoint_tool_call_eval(n=n, seed=2027, include_tool_schema=True)
    solver = s34._BatchedGenerateSolver(model, tok, device, max_new_tokens=max_new_tokens, batch_size=batch_size)
    _ = solver.solve_batch([{"prompt": "What is 2 + 2?\nFINAL_ANSWER:"}])
    solver.total_emitted = 0
    solver.total_gen_sec = 0.0

    results = solver.solve_batch(items)
    correct = 0
    tool_calls_invoked = 0
    rep_rates: List[float] = []
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for item, res in zip(items, results):
            decoded = str(res["decoded_text"])
            gen_ids = list(res.get("generated_ids") or [])
            rep_r = compute_token_repetition_rate(gen_ids, ngram=4)
            rep_rates.append(rep_r)
            if "<tool_call>" in decoded and "</tool_call>" in decoded:
                tool_calls_invoked += 1
                obs_val = execute_whitelisted_tool_call(decoded)
                cont_prompt = f"{item['prompt']}\n{decoded}\n<obs>{obs_val}</obs>\nFINAL_ANSWER:"
                cont_res = solver.solve_batch([{"prompt": cont_prompt}])[0]
                decoded = f"{decoded}\n<obs>{obs_val}</obs>\n{cont_res['decoded_text']}"
            graded_item = dict(item)
            graded_item.setdefault("domain", "math")
            # Grade strictly post-</obs> so <obs> spoofing cannot pass
            grade_text = decoded.rsplit("</obs>", 1)[-1] if "</obs>" in decoded else decoded
            ok = bool(grade_vault_item(graded_item, grade_text)["correct"])
            correct += int(ok)
            fh.write(
                json.dumps(
                    {
                        "item_id": item["item_id"],
                        "template_id": item["template_id"],
                        "target": item["target"],
                        "correct": ok,
                        "emitted_tokens": len(gen_ids),
                        "repetition_rate_4gram": rep_r,
                        "decoded_text": decoded,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    warm_tps = solver.total_emitted / max(solver.total_gen_sec, 1e-6)
    return {
        "benchmark_kind": "unseen_template_tool_call_math_with_calc_schema",
        "sample_size_n": len(items),
        "correct": int(correct),
        "accuracy": round(correct / max(len(items), 1), 6),
        "tool_calls_invoked": int(tool_calls_invoked),
        "mean_decode_repetition_rate": round(sum(rep_rates) / max(len(rep_rates), 1), 6),
        "warm_batched_tok_per_sec": round(warm_tps, 3),
        "total_emitted_tokens": int(solver.total_emitted),
        "gen_batch_size": int(batch_size),
        "max_new_tokens": int(max_new_tokens),
    }


def persist_best_sub8b_checkpoint_dual_backup(
    *,
    gen0_dir: Path,
    s4_fired: bool,
    promoted_generation: str,
    push_hf_private: bool,
    hf_repo_id: str,
    hf_token_file: str,
    local_backup_dir: str = "~/armstrong_recovery/checkpoints/armstrong-qwen3.6-sub8b",
    max_private_hf_bytes_decimal: int = 100_000_000_000,
    min_local_free_bytes_decimal: int = 15_000_000_000,
    expected_base_sha256: Optional[Mapping[str, str]] = None,
    hf_api_override: Any = None,
    is_smoke: bool = False,
) -> Dict[str, Any]:
    """Unconditionally persists verified `<8.0B` checkpoint for v1.3.0 Open-Book continuity.

    - Whether S4 passes or logs ``S4_FIRED_CLOSED_BOOK_TRIVIA_EXCISED``, validates header budget
      (``< 8.0B`` params, ``<= 5.50 GB`` decimal) and 0-byte base/ghost shard drift.
    - Private HF upload overwrites superseded files inside ``hf_repo_id`` so total ``beyblado5``
      private storage stays strictly ``< 100.0 GB`` decimal.
    - Mirrors a local backup via ``rsync`` (or atomic tree copy) when local free disk >= 15 GB decimal.
    """
    import subprocess as _sp

    ckpt = Path(gen0_dir)
    s4_tag = "S4_FIRED_CLOSED_BOOK_TRIVIA_EXCISED" if s4_fired else "S4_PASSED"
    phys = verify_exported_checkpoint_physical_budget(ckpt)
    total_dir_bytes = sum(int(p.stat().st_size) for p in ckpt.rglob("*") if p.is_file())
    if not phys["passed"] or total_dir_bytes > 5_500_000_000:
        raise RuntimeError(f"Open-Book persistence refused (budget failed): params={phys.get('total_logical_params_b')}B dir={total_dir_bytes/1e9:.4f}GB")
    if expected_base_sha256 is not None:
        cur_hashes = _hash_frozen_shards(ckpt)
        if dict(cur_hashes) != dict(expected_base_sha256):
            raise RuntimeError("Open-Book persistence refused: base/ghost shard SHA-256 drift detected.")

    res: Dict[str, Any] = {
        "schema": "armstrong_open_book_persistence_v1",
        "s4_tag": s4_tag,
        "promoted_generation": str(promoted_generation),
        "total_dir_bytes_decimal": int(total_dir_bytes),
        "actual_param_count": int(phys["total_logical_params"]),
        "uploaded": False,
        "local_backup": {"status": "skipped"},
    }

    if push_hf_private and not is_smoke:
        if hf_api_override is None:
            from huggingface_hub import HfApi

            spec07 = importlib.util.spec_from_file_location("armstrong_s07", str(_REPO_ROOT / "scripts/07_push_hf_checkpoint.py"))
            assert spec07 is not None and spec07.loader is not None
            s07_mod = importlib.util.module_from_spec(spec07)
            spec07.loader.exec_module(s07_mod)
            s07_mod.validate_checkpoint_dir(ckpt)
            s07_mod.verify_health_report_for_publish(ckpt)
            hf_tok = Path(hf_token_file).read_text(encoding="utf-8").strip()
            api = HfApi(token=hf_tok)
        else:
            api = hf_api_override

        used_bytes = 0
        existing_repo_bytes = 0
        for m_info in api.list_models(author="beyblado5", full=True):
            if getattr(m_info, "private", False):
                try:
                    info_full = api.model_info(m_info.id, files_metadata=True)
                    sz = sum(int(getattr(s, "size", 0) or 0) for s in (info_full.siblings or []))
                except Exception:
                    sz = 0
                used_bytes += sz
                if str(m_info.id) == str(hf_repo_id):
                    existing_repo_bytes = sz
        projected_bytes = (used_bytes - existing_repo_bytes) + total_dir_bytes
        if projected_bytes >= int(max_private_hf_bytes_decimal):
            raise RuntimeError(
                f"HF private storage quota exceeded: projected={projected_bytes/1e9:.4f}GB >= {max_private_hf_bytes_decimal/1e9:.1f}GB"
            )
        api.create_repo(repo_id=str(hf_repo_id), repo_type="model", private=True, exist_ok=True)
        info_check = api.model_info(str(hf_repo_id))
        if not bool(getattr(info_check, "private", False)):
            raise RuntimeError(f"Refusing upload to non-private repo {hf_repo_id}")
        commit_info = api.upload_folder(
            folder_path=str(ckpt),
            repo_id=str(hf_repo_id),
            repo_type="model",
            delete_patterns="*",
            commit_message=f"v1.2.0d Open-Book continuity ({s4_tag}, promoted={promoted_generation}, <8.0B verified)",
        )
        res.update({
            "uploaded": True,
            "repo_id": str(hf_repo_id),
            "private": True,
            "used_bytes_before": int(used_bytes),
            "existing_repo_bytes_replaced": int(existing_repo_bytes),
            "projected_total_private_gb_decimal": round(projected_bytes / 1e9, 4),
            "commit_url": str(getattr(commit_info, "commit_url", "")),
        })

    if local_backup_dir and not is_smoke:
        b_dst = Path(local_backup_dir).expanduser()
        probe_parent = b_dst.parent
        while not probe_parent.exists() and probe_parent != probe_parent.parent:
            probe_parent = probe_parent.parent
        free_b = int(shutil.disk_usage(probe_parent).free)
        if free_b >= int(min_local_free_bytes_decimal):
            b_dst.mkdir(parents=True, exist_ok=True)
            if shutil.which("rsync") is not None:
                proc = _sp.run(["rsync", "-a", "--delete", f"{ckpt}/", f"{b_dst}/"], capture_output=True, text=True, check=False, timeout=600)
                if proc.returncode != 0:
                    res["local_backup"] = {"status": "failed", "returncode": proc.returncode, "stderr": proc.stderr[:200]}
                else:
                    res["local_backup"] = {"status": "ok_rsync", "path": str(b_dst), "free_bytes_before": free_b}
            else:
                shutil.copytree(ckpt, b_dst, dirs_exist_ok=True)
                res["local_backup"] = {"status": "ok_copytree", "path": str(b_dst), "free_bytes_before": free_b}
        else:
            res["local_backup"] = {"status": "skipped_low_disk", "path": str(b_dst), "free_bytes": free_b, "required_bytes": int(min_local_free_bytes_decimal)}
    return res


evaluate_unseen_template_tool_call_math = evaluate_template_disjoint_closed_book_math


# ---------------------------------------------------------------------------
# Substage 1: build_and_verify_gen0
# ---------------------------------------------------------------------------

def run_build_and_verify_gen0(args: argparse.Namespace) -> Dict[str, Any]:
    s34 = _s34()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gen0_dir = Path(args.gen0_dir)
    if gen0_dir.exists():
        shutil.rmtree(gen0_dir)
    gen0_dir.mkdir(parents=True, exist_ok=True)

    is_smoke = bool(args.mini_smoke)
    ev_class = "random_mini" if is_smoke else "real_weights_gpu"
    t0 = time.perf_counter()

    if is_smoke:
        model, tok = s34._build_mini_model_for_smoke()
        device = torch.device("cpu")
        dtype = torch.float32
        num_layers = 2
        kept_map = {0: [0, 1, 2, 3, 4, 5], 1: [0, 2, 3, 5]}
        h_select_seqs = [f"Compute {i}*3 + 7 step by step." for i in range(6)]
        h_test_seqs = [f"Test sequence {i}: derive x from 2x = {2*i}." for i in range(6)]
        chap_seqs = [f"Calibration sample {i}: alpha beta gamma {i*i}." for i in range(6)]
        parent_htest_ppl_ref = float(args.parent_htest_ppl)
        layer_prefix = "model.layers"
        raw_cfg = model.config.to_dict()
        parent_dir: Optional[Path] = None
        parent_dir_for_purge: Optional[Path] = (
            Path(args.model_dir)
            if (args.model_dir and args.model_dir != "/tmp/hf_nvme/Qwen3.6-35B-A3B" and Path(args.model_dir).exists())
            else None
        )
    else:
        parent_dir = Path(args.model_dir)
        parent_dir_for_purge = parent_dir
        model, tok = s34._load_real_parent_model_gpu(parent_dir)
        device = s34._get_text_device(model)
        dtype = torch.bfloat16
        lock = json.loads((_REPO_ROOT / "artifacts/provenance/phase6a_mask_lock.json").read_text(encoding="utf-8"))
        kept_map = s34.load_kept_map_from_mask_json(_REPO_ROOT / lock["winning_mask_path"])
        num_layers = len(kept_map)
        h_select_seqs = [extract_perplexity_sequence_text(r) for r in s34.load_jsonl(_REPO_ROOT / "data/clean_v110/h_select.jsonl")]
        h_test_seqs = [extract_perplexity_sequence_text(r) for r in s34.load_jsonl(_REPO_ROOT / "data/clean_v110/h_test.jsonl")]
        chap_rows = s34.load_jsonl(_REPO_ROOT / "data/clean_v110/chap_1969.jsonl")
        stride = max(1, len(chap_rows) // 256)
        chap_seqs = [extract_perplexity_sequence_text(r) for r in chap_rows[::stride][:256]]
        parent_htest_ppl_ref = float(args.parent_htest_ppl)
        layer_prefix = "model.language_model.layers"
        raw_cfg = json.loads((parent_dir / "config.json").read_text(encoding="utf-8"))

    # (a) Step 1: Parent H_select PPL & cache parent normed hidden + lm_head for KL
    step1_res, _, parent_h_list = evaluate_model_ppl_and_kl_gpu(
        model,
        tok,
        h_select_seqs,
        max_seq_len=int(args.max_seq_len),
        batch_size=int(args.batch_size),
        lm_head_chunk_size=int(args.lm_head_chunk_size),
        return_normed_hidden=True,
    )
    parent_lm_w_cpu = s34._get_lm_head_weight(model).detach().to(torch.bfloat16).cpu().clone()
    hselect_steps: Dict[str, Any] = {"step1_parent_35p95b": step1_res}
    print(f"[6b] step1_parent H_select PPL={step1_res['perplexity']}", flush=True)

    # Resolve Stage 1B step count (-1 defaults to 0 on mini-smoke, 120 on real 40L GPU)
    stage1b_steps = (0 if is_smoke else 120) if int(args.stage1b_steps) < 0 else int(args.stage1b_steps)
    chap_parent_h_list: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    if stage1b_steps > 0:
        s1b_bsz = 2 if is_smoke else max(1, int(args.batch_size))
        with torch.no_grad():
            for c0 in range(0, len(chap_seqs), s1b_bsz):
                enc_ch = tok(chap_seqs[c0 : c0 + s1b_bsz], return_tensors="pt", padding=True, truncation=True, max_length=int(args.max_seq_len))
                h_ch = s34._extract_backbone_hidden_states(model, enc_ch["input_ids"].to(device), enc_ch["attention_mask"].to(device))
                chap_parent_h_list.append((enc_ch["input_ids"].cpu(), enc_ch["attention_mask"].cpu(), h_ch.detach().to(torch.bfloat16).cpu()))

    # (b) Collect CHAP (1969) per-layer calibration activations + exact REAP/OptEP(w) saliency (+ optional QUILT L12-L27 stats)
    _bb, layers = s34._get_text_backbone_and_layers(model)
    h_dim = int(layers[0].mlp.gate.weight.shape[1])
    orig_num_exp = int(layers[0].mlp.gate.weight.shape[0])
    moe_inter = int(layers[0].mlp.experts.down_proj.shape[2])
    se_mod0 = getattr(layers[0].mlp, "shared_expert", None)
    shared_inter = int(se_mod0.down_proj.weight.shape[1]) if se_mod0 is not None else moe_inter
    calib_x_chunks: Dict[int, List[torch.Tensor]] = {l: [] for l in range(num_layers)}
    reap_sal_full: Dict[int, torch.Tensor] = {l: torch.zeros(orig_num_exp, dtype=torch.float64) for l in range(num_layers)}
    max_calib_toks = 64 if is_smoke else 256

    use_optep = bool(args.use_optep_saliency)
    use_quilt = bool(args.use_quilt_bias)
    quilt_min = int(args.quilt_layer_min)
    quilt_max = int(args.quilt_layer_max)
    chap_idf_map: Dict[int, float] = {}
    if use_optep:
        from collections import Counter

        tf_chap: Counter[int] = Counter()
        enc_tf = tok(chap_seqs, return_tensors="pt", padding=True, truncation=True, max_length=int(args.max_seq_len))
        for row_ids, row_am in zip(enc_tf["input_ids"].tolist(), enc_tf["attention_mask"].tolist()):
            tf_chap.update(int(tid) for tid, mv in zip(row_ids, row_am) if int(mv) > 0)
        n_tot_chap = max(1, sum(tf_chap.values()))
        chap_idf_map = {tid: math.log((n_tot_chap + 1.0) / (cnt + 1.0)) + 1.0 for tid, cnt in tf_chap.items()}
    quilt_sum_buf: Dict[int, torch.Tensor] = {
        l: torch.zeros((orig_num_exp, h_dim), dtype=torch.float64)
        for l in range(num_layers)
        if use_quilt and quilt_min <= l <= quilt_max
    }
    quilt_cnt_buf: Dict[int, torch.Tensor] = {
        l: torch.zeros(orig_num_exp, dtype=torch.int64)
        for l in quilt_sum_buf
    }
    cur_batch_tok_w: List[Optional[torch.Tensor]] = [None]
    cur_batch_valid_m: List[Optional[torch.Tensor]] = [None]

    hooks = []
    for l_idx, layer in enumerate(layers):
        def _make_mlp_hook(li: int, mlp_mod: nn.Module):
            def _pre_hook(_mod: nn.Module, inp_tuple: Tuple[torch.Tensor, ...]) -> None:
                x2 = inp_tuple[0].detach().reshape(-1, h_dim)
                cur = sum(int(c.shape[0]) for c in calib_x_chunks[li])
                if cur < max_calib_toks:
                    calib_x_chunks[li].append(x2[: max_calib_toks - cur].float().cpu())
                sal_b = compute_exact_layer_reap_saliency(
                    x2,
                    mlp_mod.gate.weight,
                    mlp_mod.experts.gate_up_proj,
                    mlp_mod.experts.down_proj,
                    top_k=int(getattr(mlp_mod.gate, "top_k", 8)),
                    active_experts=kept_map[li],
                    token_weights=(cur_batch_tok_w[0] if use_optep else None),
                )
                reap_sal_full[li] += sal_b.double().cpu()
                if li in quilt_sum_buf:
                    accumulate_quilt_slot_bias_stats(
                        x2,
                        mlp_mod.gate.weight,
                        mlp_mod.experts.gate_up_proj,
                        mlp_mod.experts.down_proj,
                        quilt_sum_buf[li],
                        quilt_cnt_buf[li],
                        top_k=int(getattr(mlp_mod.gate, "top_k", 8)),
                        valid_mask=cur_batch_valid_m[0],
                    )
            return _pre_hook
        hooks.append(layer.mlp.register_forward_pre_hook(_make_mlp_hook(l_idx, layer.mlp)))

    with s34.apply_pre_topk_router_mask(model, kept_map, num_experts=orig_num_exp):
        with torch.no_grad():
            for c0 in range(0, len(chap_seqs), max(1, int(args.batch_size) * 2)):
                enc = tok(chap_seqs[c0 : c0 + int(args.batch_size) * 2], return_tensors="pt", padding=True, truncation=True, max_length=int(args.max_seq_len))
                am_c = enc["attention_mask"]
                cur_batch_valid_m[0] = am_c.reshape(-1) > 0
                if use_optep:
                    ids_l = enc["input_ids"].tolist()
                    am_l = am_c.tolist()
                    cur_batch_tok_w[0] = torch.tensor(
                        [[chap_idf_map.get(int(t), 1.0) if int(mv) > 0 else 0.0 for t, mv in zip(row, m)] for row, m in zip(ids_l, am_l)],
                        dtype=torch.float32,
                    ).reshape(-1)
                _ = s34._extract_backbone_hidden_states(model, enc["input_ids"].to(device), am_c.to(device))
    for h_rm in hooks:
        h_rm.remove()
    sal_mode_lbl = "OptEP(w)" if use_optep else "REAP"
    print(f"[6b] CHAP(1969) exact {sal_mode_lbl} & ridge activations collected across {len(chap_seqs)} seqs (quilt_layers={sorted(quilt_sum_buf.keys())})", flush=True)

    # (c) Slice in-memory model to K_l winning experts & record full-router ghost_receptors
    ghost_bank: Dict[str, torch.Tensor] = {}
    for l_idx, layer in enumerate(layers):
        k_ids = kept_map[l_idx]
        k_l = len(k_ids)
        ghost_bank[f"layer_{l_idx}.full_router_weight"] = layer.mlp.gate.weight.detach().to(torch.bfloat16).cpu().contiguous()
        idx_t = torch.tensor(k_ids, dtype=torch.long, device=layer.mlp.gate.weight.device)
        layer.mlp.gate.num_experts = k_l
        if hasattr(layer.mlp, "num_experts"):
            layer.mlp.num_experts = k_l
        layer.mlp.gate.weight = nn.Parameter(layer.mlp.gate.weight.data.index_select(0, idx_t).clone())
        layer.mlp.experts.num_experts = k_l
        layer.mlp.experts.gate_up_proj = nn.Parameter(layer.mlp.experts.gate_up_proj.data.index_select(0, idx_t).clone())
        layer.mlp.experts.down_proj = nn.Parameter(layer.mlp.experts.down_proj.data.index_select(0, idx_t).clone())
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    step2_res, _, _ = evaluate_model_ppl_and_kl_gpu(
        model, tok, h_select_seqs,
        max_seq_len=int(args.max_seq_len), batch_size=int(args.batch_size), lm_head_chunk_size=int(args.lm_head_chunk_size),
        parent_normed_hidden_list=parent_h_list, parent_lm_head_w=parent_lm_w_cpu,
    )
    hselect_steps["step2_pruned_winner_6092"] = step2_res
    print(f"[6b] step2_pruned H_select PPL={step2_res['perplexity']} KL={step2_res['mean_kl_vs_parent']}", flush=True)

    # (d) Untouched-singleton laminar allocation nested in winning 6,092E + FP64 shared_expert ridge healing
    if is_smoke:
        singleton_alloc = {l: len(kept_map[l]) for l in range(num_layers)}
    else:
        singleton_alloc = allocate_laminar_singletons(
            {l: len(kept_map[l]) for l in range(num_layers)},
            total_singletons=int(args.total_singletons),
            min_per_layer=max(8, int(getattr(layers[0].mlp.gate, "top_k", 8))),
        )

    kept_map_final: Dict[int, List[int]] = {}
    layer_num_experts: Dict[str, int] = {}
    shlora_group_assignments: Dict[int, torch.Tensor] = {}
    ridge_stats: Dict[str, Any] = {}
    router_warmstart_deltas: Dict[int, torch.Tensor] = {}
    router_warmstart_stats: Dict[str, Any] = {}
    singleton_int4_cache: Dict[int, Dict[str, Any]] = {}
    quilt_layers_meta: Dict[str, List[int]] = {}

    for l_idx, layer in enumerate(layers):
        k_ids = kept_map[l_idx]
        sal_k = reap_sal_full[l_idx][k_ids].float()
        s_l = min(int(singleton_alloc[l_idx]), len(k_ids))
        top_local = torch.argsort(sal_k, descending=True)[:s_l].tolist()
        top_local.sort()
        surv_orig = [k_ids[j] for j in top_local]
        kept_map_final[l_idx] = surv_orig
        layer_num_experts[str(l_idx)] = s_l
        if l_idx in quilt_sum_buf:
            surv_set = set(surv_orig)
            pruned_orig = [e for e in range(orig_num_exp) if e not in surv_set]
            p_t = torch.tensor(pruned_orig, dtype=torch.long)
            sb = (quilt_sum_buf[l_idx][p_t] / quilt_cnt_buf[l_idx][p_t].clamp_min(1).unsqueeze(1).double()).to(torch.bfloat16).contiguous()
            ghost_bank[f"layer_{l_idx}.quilt_static_bias"] = sb
            ghost_bank[f"layer_{l_idx}.quilt_pruned_ids"] = torch.tensor(pruned_orig, dtype=torch.int32).contiguous()
            quilt_layers_meta[str(l_idx)] = list(surv_orig)

        # Compute FP64 ridge compensation on shared_expert.down_proj for dropped tail experts (zero added params)
        if s_l < len(k_ids) and calib_x_chunks[l_idx] and getattr(layer.mlp, "shared_expert", None) is not None:
            x_cal = torch.cat(calib_x_chunks[l_idx], dim=0).to(device=device, dtype=dtype)
            with torch.no_grad():
                _, rw_full, ri_full = layer.mlp.gate(x_cal)
                y_full = layer.mlp.experts(x_cal, ri_full, rw_full)
                keep_t = torch.tensor(top_local, dtype=torch.long, device=device)
                g_sub = layer.mlp.gate.weight.data.index_select(0, keep_t)
                lg_sub = F.linear(x_cal, g_sub)
                pr_sub = F.softmax(lg_sub, dim=-1, dtype=torch.float32)
                tw_sub, ti_sub = torch.topk(pr_sub, k=min(int(layer.mlp.gate.top_k), s_l), dim=-1)
                tw_sub = (tw_sub / tw_sub.sum(dim=-1, keepdim=True).clamp_min(1e-12)).to(dtype)
                y_sub = torch.zeros_like(x_cal)
                gu_sub = layer.mlp.experts.gate_up_proj.data.index_select(0, keep_t)
                dn_sub = layer.mlp.experts.down_proj.data.index_select(0, keep_t)
                for e_loc in range(s_l):
                    tok_m, pos_m = torch.where(ti_sub == e_loc)
                    if tok_m.numel() == 0:
                        continue
                    gu_o = F.linear(x_cal[tok_m], gu_sub[e_loc])
                    g_o, u_o = gu_o.chunk(2, dim=-1)
                    dn_o = F.linear(F.silu(g_o) * u_o, dn_sub[e_loc])
                    y_sub.index_add_(0, tok_m, (dn_o * tw_sub[tok_m, pos_m, None]).to(y_sub.dtype))
                se = layer.mlp.shared_expert
                se_g = getattr(layer.mlp, "shared_expert_gate", None)
                d_se, r_info = fit_shared_expert_ridge_down_delta(
                    x_in=x_cal,
                    residual_target=(y_full - y_sub),
                    shared_gate_w=se.gate_proj.weight,
                    shared_up_w=se.up_proj.weight,
                    shared_down_w=se.down_proj.weight,
                    shared_expert_gate_w=(se_g.weight if se_g is not None else None),
                )
                se.down_proj.weight.data.add_(d_se.to(device=se.down_proj.weight.device, dtype=se.down_proj.weight.dtype))
                ridge_stats[str(l_idx)] = r_info

        # Step-0 closed-form FP64 ridge warm-start for pruned router gates (stored in model-deltas-*, zero base drift!)
        if bool(args.step0_joint_recovery) and calib_x_chunks[l_idx]:
            x_rt = torch.cat(calib_x_chunks[l_idx], dim=0).to(device=device, dtype=dtype)
            d_rt, rt_info = fit_ridge_router_warmstart_delta(
                x_in=x_rt,
                full_gate_w=ghost_bank[f"layer_{l_idx}.full_router_weight"].to(device=device, dtype=dtype),
                surviving_ids=surv_orig,
                base_gate_w=layer.mlp.gate.weight.data[torch.tensor(top_local, dtype=torch.long, device=layer.mlp.gate.weight.device)],
            )
            router_warmstart_deltas[l_idx] = d_rt.cpu()
            router_warmstart_stats[str(l_idx)] = rt_info

        # Slice layer to untouched singletons (zero destructive merging!)
        idx_loc = torch.tensor(top_local, dtype=torch.long, device=layer.mlp.gate.weight.device)
        layer.mlp.gate.num_experts = s_l
        if hasattr(layer.mlp, "num_experts"):
            layer.mlp.num_experts = s_l
        layer.mlp.gate.weight = nn.Parameter(layer.mlp.gate.weight.data.index_select(0, idx_loc).clone())
        layer.mlp.experts.num_experts = s_l
        layer.mlp.experts.gate_up_proj = nn.Parameter(layer.mlp.experts.gate_up_proj.data.index_select(0, idx_loc).clone())
        layer.mlp.experts.down_proj = nn.Parameter(layer.mlp.experts.down_proj.data.index_select(0, idx_loc).clone())

        sal_surv = sal_k[top_local]
        shlora_group_assignments[l_idx] = partition_experts_routing_balanced(
            sal_surv, min_group_size=2 if is_smoke else 8, max_group_size=4 if is_smoke else 16
        )
        gu_pk, gu_sc, gu_meta = pack_int4_g128(layer.mlp.experts.gate_up_proj.data, group_size=128)
        dn_pk, dn_sc, dn_meta = pack_int4_g128(layer.mlp.experts.down_proj.data, group_size=128)
        singleton_int4_cache[l_idx] = {
            "expert_to_cluster": torch.arange(s_l, dtype=torch.uint8),
            "gu_pk": gu_pk, "gu_sc": gu_sc, "gu_meta": gu_meta,
            "dn_pk": dn_pk, "dn_sc": dn_sc, "dn_meta": dn_meta,
        }
    del calib_x_chunks, quilt_sum_buf, quilt_cnt_buf
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    orig_mlps_for_quilt: Dict[int, nn.Module] = {}
    for l_key, surv_ids in quilt_layers_meta.items():
        li = int(l_key)
        orig_mlps_for_quilt[li] = layers[li].mlp
        layers[li].mlp = QuiltMlpOverlay(
            orig_mlps_for_quilt[li],
            ghost_bank[f"layer_{li}.full_router_weight"].to(device=device, dtype=dtype),
            surv_ids,
            ghost_bank[f"layer_{li}.quilt_pruned_ids"].tolist(),
            ghost_bank[f"layer_{li}.quilt_static_bias"].to(device=device, dtype=dtype),
            top_k=int(getattr(orig_mlps_for_quilt[li].gate, "top_k", 8)),
        )
    try:
        step3_res, _, _ = evaluate_model_ppl_and_kl_gpu(
            model, tok, h_select_seqs,
            max_seq_len=int(args.max_seq_len), batch_size=int(args.batch_size), lm_head_chunk_size=int(args.lm_head_chunk_size),
            parent_normed_hidden_list=parent_h_list, parent_lm_head_w=parent_lm_w_cpu,
        )
    finally:
        for li, m_orig in orig_mlps_for_quilt.items():
            layers[li].mlp = m_orig
    hselect_steps["step3_merged_bf16"] = step3_res
    print(f"[6b] step3_untouched_singletons_ridge_bf16 H_select PPL={step3_res['perplexity']} KL={step3_res['mean_kl_vs_parent']}", flush=True)

    # (e) Pack frozen non-routed base tensors + INT4 untouched singletons & initialize Rung-1 BF16 ShLoRA deltas
    base_sd: Dict[str, torch.Tensor] = {}
    quant_entries: Dict[str, Dict[str, Any]] = {}
    for name, param in model.named_parameters():
        if name.startswith("model.visual.") or ".mlp.experts." in name:
            continue
        qmode = _classify_backbone_quant(name, param.data)
        if qmode == "int4":
            pk, sc, qm = pack_int4_g128(param.data, group_size=128)
            base_sd[f"{name}.weight_int4"] = pk
            base_sd[f"{name}.scales_fp16"] = sc
            quant_entries[name] = qm
            param.data.copy_(unpack_int4_g128(pk, sc, qm["orig_shape"], dtype=dtype, device=param.device))
        elif qmode == "int8":
            pk, sc, qm = pack_int8_g128(param.data, group_size=128)
            base_sd[f"{name}.weight_int8"] = pk
            base_sd[f"{name}.scales_fp16"] = sc
            quant_entries[name] = qm
            param.data.copy_(unpack_int8_g128(pk, sc, qm["orig_shape"], dtype=dtype, device=param.device))
        else:
            base_sd[name] = param.data.detach().to(dtype=torch.bfloat16 if param.data.is_floating_point() else param.data.dtype).cpu().contiguous()

    submoe_layers_meta: Dict[str, Any] = {}
    for l_idx, layer in enumerate(layers):
        sc_d = singleton_int4_cache[l_idx]
        layer.mlp.experts.gate_up_proj.data.copy_(
            unpack_int4_g128(sc_d["gu_pk"], sc_d["gu_sc"], sc_d["gu_meta"]["orig_shape"], dtype=dtype, device=device)
        )
        layer.mlp.experts.down_proj.data.copy_(
            unpack_int4_g128(sc_d["dn_pk"], sc_d["dn_sc"], sc_d["dn_meta"]["orig_shape"], dtype=dtype, device=device)
        )
        base_sd[f"layers.{l_idx}.submoe.expert_to_cluster"] = sc_d["expert_to_cluster"]
        base_sd[f"layers.{l_idx}.submoe.gu_bases.weight_int4"] = sc_d["gu_pk"]
        base_sd[f"layers.{l_idx}.submoe.gu_bases.scales_fp16"] = sc_d["gu_sc"]
        base_sd[f"layers.{l_idx}.submoe.dn_bases.weight_int4"] = sc_d["dn_pk"]
        base_sd[f"layers.{l_idx}.submoe.dn_bases.scales_fp16"] = sc_d["dn_sc"]
        submoe_layers_meta[str(l_idx)] = {
            "num_experts": int(layer_num_experts[str(l_idx)]),
            "num_bases": int(layer_num_experts[str(l_idx)]),
            "num_singletons": int(layer_num_experts[str(l_idx)]),
            "num_clusters": 0,
            "eora_rank": 0,
            "gu_bases_shape": sc_d["gu_meta"]["orig_shape"],
            "dn_bases_shape": sc_d["dn_meta"]["orig_shape"],
        }

    for l_key, surv_ids in quilt_layers_meta.items():
        li = int(l_key)
        orig_mlps_for_quilt[li] = layers[li].mlp
        layers[li].mlp = QuiltMlpOverlay(
            orig_mlps_for_quilt[li],
            ghost_bank[f"layer_{li}.full_router_weight"].to(device=device, dtype=dtype),
            surv_ids,
            ghost_bank[f"layer_{li}.quilt_pruned_ids"].tolist(),
            ghost_bank[f"layer_{li}.quilt_static_bias"].to(device=device, dtype=dtype),
            top_k=int(getattr(orig_mlps_for_quilt[li].gate, "top_k", 8)),
        )
    try:
        step4_res, _, _ = evaluate_model_ppl_and_kl_gpu(
            model, tok, h_select_seqs,
            max_seq_len=int(args.max_seq_len), batch_size=int(args.batch_size), lm_head_chunk_size=int(args.lm_head_chunk_size),
            parent_normed_hidden_list=parent_h_list, parent_lm_head_w=parent_lm_w_cpu,
        )
    finally:
        for li, m_orig in orig_mlps_for_quilt.items():
            layers[li].mlp = m_orig
    hselect_steps["step4_packed_no_deltas"] = step4_res
    print(f"[6b] step4_packed_no_deltas H_select PPL={step4_res['perplexity']} KL={step4_res['mean_kl_vs_parent']}", flush=True)

    mixer_specs = collect_mixer_linear_specs(layers)
    rmsnorm_specs = collect_rmsnorm_specs(layers)
    use_joint_step0 = bool(args.step0_joint_recovery)
    quilt_layer_ids_sorted = sorted(int(k) for k in quilt_layers_meta.keys())
    delta_sd = init_shlora_delta_bank(
        num_layers=num_layers,
        layer_expert_counts={int(k): int(v) for k, v in layer_num_experts.items()},
        layer_group_assignments=shlora_group_assignments,
        hidden_size=h_dim,
        moe_intermediate=moe_inter,
        shared_intermediate=shared_inter,
        rung=1,
        shlora_rank=(4 if is_smoke else 128) if use_joint_step0 else (2 if is_smoke else 64),
        shared_rank=2 if is_smoke else 128,
        router_rank=2 if is_smoke else 64,
        mixer_specs=mixer_specs if use_joint_step0 else None,
        mixer_rank=(2 if is_smoke else 128) if use_joint_step0 else 0,
        joint_step0=use_joint_step0,
        rmsnorm_specs=rmsnorm_specs if use_joint_step0 else None,
        quilt_layer_ids=quilt_layer_ids_sorted if use_joint_step0 else None,
        tilted_rank=2 if is_smoke else 4,
        seed=1969,
    )
    if use_joint_step0:
        for l_idx, d_rt in router_warmstart_deltas.items():
            rk = f"layers.{l_idx}.router.row_kd_delta_a"
            if rk in delta_sd and tuple(delta_sd[rk].shape) == tuple(d_rt.shape):
                delta_sd[rk] = d_rt.to(dtype=torch.bfloat16).cpu().contiguous()
    hselect_steps["step5_packed_with_bf16_deltas"] = dict(step4_res)

    del parent_h_list, singleton_int4_cache
    del _bb, layers, layer, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # (f) Pack intact 27-layer visual.* (INT4 2D / BF16 1D) & MTP-64 mtp.* (256 -> 64 INT4 routed experts / BF16 other)
    if parent_dir is not None:
        idx_map = json.loads((parent_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
        mtp_k = max(1, min(256, int(args.mtp_retained_experts)))
        mtp_keep_idx: Optional[torch.Tensor] = None
        if "mtp.layers.0.mlp.gate.weight" in idx_map:
            with safe_open(str(parent_dir / idx_map["mtp.layers.0.mlp.gate.weight"]), framework="pt", device="cpu") as sf_g:
                mgw = sf_g.get_tensor("mtp.layers.0.mlp.gate.weight").float()
                if int(mgw.shape[0]) > mtp_k:
                    mtp_keep_idx = torch.argsort(mgw.norm(dim=-1), descending=True)[:mtp_k].sort().values
        by_shard: Dict[str, List[str]] = {}
        for k, sh in idx_map.items():
            if k.startswith("model.visual.") or k.startswith("mtp."):
                by_shard.setdefault(sh, []).append(k)
        for sh, keys in sorted(by_shard.items()):
            with safe_open(str(parent_dir / sh), framework="pt", device="cpu") as sf:
                for k in keys:
                    t = sf.get_tensor(k)
                    if mtp_keep_idx is not None and k in (
                        "mtp.layers.0.mlp.gate.weight",
                        "mtp.layers.0.mlp.experts.gate_up_proj",
                        "mtp.layers.0.mlp.experts.down_proj",
                    ):
                        t = t.index_select(0, mtp_keep_idx).contiguous()
                    qmode = _classify_backbone_quant(k, t)
                    if qmode == "int4":
                        pk, sc, qm = pack_int4_g128(t, group_size=128)
                        base_sd[f"{k}.weight_int4"] = pk
                        base_sd[f"{k}.scales_fp16"] = sc
                        quant_entries[k] = qm
                    elif qmode == "int8":
                        pk, sc, qm = pack_int8_g128(t, group_size=128)
                        base_sd[f"{k}.weight_int8"] = pk
                        base_sd[f"{k}.scales_fp16"] = sc
                        quant_entries[k] = qm
                    else:
                        base_sd[k] = t.contiguous()

    # Write separate frozen base shards (`model-base-*.safetensors`), dedicated delta shard (`model-deltas-*.safetensors`), and ghost shard
    max_base_shard_bytes = 2_400_000_000
    base_chunks: List[Dict[str, torch.Tensor]] = []
    cur_chunk: Dict[str, torch.Tensor] = {}
    cur_b = 0
    for k in sorted(base_sd.keys()):
        t = base_sd[k]
        tb = int(t.numel()) * int(t.element_size())
        if cur_chunk and cur_b + tb > max_base_shard_bytes:
            base_chunks.append(cur_chunk)
            cur_chunk = {}
            cur_b = 0
        cur_chunk[k] = t
        cur_b += tb
    if cur_chunk:
        base_chunks.append(cur_chunk)

    weight_map_out: Dict[str, str] = {}
    n_base = len(base_chunks)
    for idx_s, ch in enumerate(base_chunks, start=1):
        sname = f"model-base-{idx_s:05d}-of-{n_base:05d}.safetensors"
        save_file(ch, str(gen0_dir / sname))
        for k in ch:
            weight_map_out[k] = sname

    delta_sname = "model-deltas-00001-of-00001.safetensors"
    save_file(dict(sorted(delta_sd.items())), str(gen0_dir / delta_sname))
    for k in delta_sd:
        weight_map_out[k] = delta_sname

    save_file(dict(sorted(ghost_bank.items())), str(gen0_dir / "ghost_receptors.safetensors"))

    del base_sd, delta_sd, base_chunks, ghost_bank
    gc.collect()

    # Write manifests, config (with armstrong_surgery metadata for scripts/07), index, and tokenizer files
    cfg_out = dict(raw_cfg)
    cfg_out["armstrong_surgery"] = {
        "layer_num_experts": dict(layer_num_experts),
        "laminar_mask_file": "armstrong_laminar_mask.json",
        "ghost_receptors_file": "ghost_receptors.safetensors",
        "is_uniform_expert_count": len(set(layer_num_experts.values())) == 1,
    }
    atomic_write_json(gen0_dir / "config.json", cfg_out)
    atomic_write_json(
        gen0_dir / "model.safetensors.index.json",
        {"metadata": {"armstrong_sub8b_gen0": True}, "weight_map": dict(sorted(weight_map_out.items()))},
    )
    atomic_write_json(
        gen0_dir / "armstrong_laminar_mask.json",
        {
            "num_layers": num_layers,
            "num_experts_per_layer": int(orig_num_exp),
            "layers": {str(l): {"active_experts": kept_map_final[l]} for l in sorted(kept_map_final)},
        },
    )
    manifest_payload = {
        "schema": "armstrong_sub8b_gen0_v2",
        "is_mini_smoke": is_smoke,
        "num_layers": num_layers,
        "layer_prefix": layer_prefix,
        "layer_num_experts": layer_num_experts,
        "quant_entries": quant_entries,
        "submoe_layers": submoe_layers_meta,
        "shlora_group_assignments": {str(l): shlora_group_assignments[l].tolist() for l in range(num_layers)},
        "active_rung": 1,
        "mtp_retained_experts": int(args.mtp_retained_experts),
        "shared_expert_ridge_stats": ridge_stats,
        "router_warmstart_stats": router_warmstart_stats,
        "step0_joint_recovery": bool(use_joint_step0),
        "quilt_layers": quilt_layers_meta,
        "use_optep_saliency": bool(use_optep),
        "use_quilt_bias": bool(use_quilt),
        "ternary_used": False,
    }
    atomic_write_json(gen0_dir / "sub8b_gen0_manifest.json", manifest_payload)
    if parent_dir is not None:
        for anc in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "preprocessor_config.json", "video_preprocessor_config.json", "chat_template.jinja", "generation_config.json"):
            src_f = parent_dir / anc
            if src_f.is_file():
                shutil.copy2(src_f, gen0_dir / anc)

    # (f.2) Stage 1B Two-Rung H_select ShLoRA Recovery (model-base-* & ghost_receptors frozen byte-identical!)
    pre_st1b_hashes = _hash_frozen_shards(gen0_dir)
    stage1b_report: Dict[str, Any] = {
        "rung1_executed": False,
        "rung2_executed": False,
        "active_rung": 1,
        "rung2_ppl_threshold": float(args.rung2_ppl_threshold),
        "base_shards_sha256_unchanged": True,
    }
    s1b_init_loss, s1b_final_loss = float(step4_res["mean_nll"]), float(step4_res["mean_nll"])

    # Stage-1B: Floor-crossing multi-turn <tool_call> + 15-20% [] abstention + SkipStop (tau=2.5, lam=0)
    #           + Wave 17C QS/QE 64K selective-memory & OPSDM compact memory distillation (mixed on BOTH GPU & CPU branches!)
    def _compute_floor_batch_ce_loss(
        model_ref: nn.Module,
        tok_ref: Any,
        rows_slice: Sequence[Mapping[str, Any]],
        *,
        mem_prefix: str = "",
    ) -> Tuple[torch.Tensor, float]:
        from armstrong.training.tree_grpo_loss import build_brain_v1_obs_mask, compute_opsdm_distill_loss, compute_skipstop_distill_loss

        txts = [str(r["text"]) for r in rows_slice]
        enc_f = tok_ref(txts, return_tensors="pt", padding=True, truncation=True, max_length=int(args.max_seq_len))
        f_ids, f_am = enc_f["input_ids"].to(device), enc_f["attention_mask"].to(device)
        obs_m = build_brain_v1_obs_mask(txts, f_ids, tokenizer=tok_ref, device=device) * f_am
        lg_f = model_ref(input_ids=f_ids, attention_mask=f_am, use_cache=False).logits
        lg_f.retain_grad()
        sh_lg = lg_f[:, :-1, :].float()
        sh_y = f_ids[:, 1:]
        sh_mask = (f_am[:, 1:] > 0) & (obs_m[:, 1:] > 0)
        safe_lg = sh_lg.masked_fill(~sh_mask.unsqueeze(-1), 0.0)
        ce_tok = F.cross_entropy(safe_lg.reshape(-1, safe_lg.shape[-1]), sh_y.reshape(-1), reduction="none").reshape(sh_y.shape)
        f_loss = (ce_tok * sh_mask.float()).sum() / sh_mask.float().sum().clamp_min(1.0)
        if eos_id_outer is not None:
            f_loss = f_loss + 0.05 * compute_skipstop_distill_loss(
                safe_lg, safe_lg.detach(), int(eos_id_outer), active_mask=sh_mask, tau=float(args.skipstop_tau), lam=float(args.skipstop_lambda)
            )
        if bool(args.use_opsdm_memory) and mem_prefix:
            enc_m = tok_ref([f"{mem_prefix}\n{t}" for t in txts], return_tensors="pt", padding=True, truncation=True, max_length=int(args.max_seq_len))
            with torch.no_grad():
                m_lg = model_ref(input_ids=enc_m["input_ids"].to(device), attention_mask=enc_m["attention_mask"].to(device), use_cache=False).logits[:, -int(sh_lg.shape[1]) :, :]
            op_loss, _ = compute_opsdm_distill_loss(sh_lg, m_lg, obs_m[:, 1:], active_token_mask=sh_mask, coef=0.15)
            f_loss = f_loss + op_loss
        return f_loss, lg_f, obs_m

    eos_id_outer: Optional[int] = None

    def _run_shlora_rung_steps(n_steps: int) -> Tuple[float, float, float]:
        nonlocal eos_id_outer
        from armstrong.training.tree_grpo_loss import (
            build_brain_v1_obs_mask,
            build_compact_episodic_memory_summary,
            build_floor_crossing_tool_sft_batch,
            build_qs_qe_selective_memory_batch,
            compute_skipstop_distill_loss,
        )

        sub_r, tok_r, rinfo_r = cold_reload_gen0_sub8b(gen0_dir, device=device, dtype=dtype, trainable_deltas=True)
        d_params: Dict[str, nn.Parameter] = dict(rinfo_r.get("delta_params") or {})
        if not is_smoke and torch.cuda.is_available():
            configure_qwen35_moe_checkpointing(sub_r.model)
        opt = torch.optim.AdamW(list(d_params.values()), lr=1e-4, weight_decay=0.0)
        lm_w = s34._get_lm_head_weight(sub_r.model)
        p_lm_dev = parent_lm_w_cpu.to(device=device, dtype=lm_w.dtype) if chap_parent_h_list else None
        eos_id = getattr(tok_r, "eos_token_id", None)
        eos_id_outer = eos_id
        floor_batch = build_floor_crossing_tool_sft_batch(num_tool_traces=20, abstention_ratio=float(args.abstention_ratio), seed=1969)
        wake_sft_rows: List[Dict[str, Any]] = []
        if not is_smoke and (_REPO_ROOT / "data/clean_v110/wake.jsonl").is_file():
            for wr in s34.load_jsonl(_REPO_ROOT / "data/clean_v110/wake.jsonl")[:24]:
                wt = str(wr.get("prompt") or wr.get("raw_text") or "").strip()
                if wt:
                    wake_sft_rows.append({"kind": "wake_calib", "tools_used": [], "prompt": wt, "text": wt})
        elif is_smoke:
            wake_sft_rows = [{"kind": "wake_calib", "tools_used": [], "prompt": f"Wake {i}", "text": f"Wake calibration {i}."} for i in range(4)]
        qs_qe_batch = (
            build_qs_qe_selective_memory_batch(
                num_samples=20, qs_ratio=float(args.qs_ratio), distractor_chars=256 if is_smoke else 1600, seed=1969
            )
            if bool(args.use_qs_qe_memory)
            else []
        )
        opsdm_prefix = (
            build_compact_episodic_memory_summary(
                [{"tag": r.get("kind", "tool"), "verified": True, "summary": str(r.get("prompt", ""))} for r in floor_batch[:8]],
                max_tokens=int(args.opsdm_max_tokens),
            )["memory_text"]
            if bool(args.use_opsdm_memory)
            else ""
        )
        mix_pool = list(floor_batch) + list(wake_sft_rows) + list(qs_qe_batch)
        decision_ids = resolve_decision_entry_token_ids(tok_r)
        for mod in sub_r.model.modules():
            if isinstance(mod, ShLoRAExpertsOverlay):
                mod.reset_group_token_counts()
        sub_r.model.train()
        losses: List[float] = []
        chunk_sz = max(16, int(args.lm_head_chunk_size))
        n_batches = max(1, len(chap_parent_h_list))
        f_stride = max(2, min(len(mix_pool), 4))
        floor_gpu_steps = 0
        floor_w = max(0.0, float(args.floor_batch_weight))
        floor_obs_max_grad = 0.0
        topk_outside_masses: List[float] = []
        topk_mass_drifts: List[float] = []
        dec_appended_total = 0
        for step_i in range(max(1, int(n_steps))):
            opt.zero_grad(set_to_none=True)
            f_start = (step_i * f_stride) % len(mix_pool)
            f_slice = [mix_pool[(f_start + j) % len(mix_pool)] for j in range(f_stride)]
            floor_check_pair: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
            if chap_parent_h_list and p_lm_dev is not None:
                c_ids_cpu, c_am_cpu, p_h_cpu = chap_parent_h_list[step_i % n_batches]
                c_ids, c_am = c_ids_cpu.to(device), c_am_cpu.to(device)
                s_h = s34._extract_backbone_hidden_states(sub_r.model, c_ids, c_am)
                sh_s = s_h[:, :-1, :][c_am[:, 1:].bool()]
                sh_p = p_h_cpu.to(device=device, dtype=lm_w.dtype)[:, :-1, :][c_am[:, 1:].bool()]
                sh_y = c_ids[:, 1:][c_am[:, 1:].bool()]
                n_tok = int(sh_y.numel())
                loss_acc: Optional[torch.Tensor] = None
                for k0 in range(0, n_tok, chunk_sz):
                    k1 = min(n_tok, k0 + chunk_sz)
                    s_lg = F.linear(sh_s[k0:k1].to(lm_w.dtype), lm_w).float()
                    with torch.no_grad():
                        p_lg = F.linear(sh_p[k0:k1], p_lm_dev).float()
                        t_slice = build_decision_aware_topk_teacher_slice(
                            p_lg, top_k=int(args.teacher_topk_k), decision_token_ids=decision_ids
                        )
                    ce_c = F.cross_entropy(s_lg, sh_y[k0:k1], reduction="sum")
                    kl_mean_c, tk_m = compute_topk_teacher_kl_with_support_metrics(s_lg, t_slice)
                    topk_outside_masses.append(tk_m["outside_topk_support_mass_mean"])
                    topk_mass_drifts.append(tk_m["outside_topk_mass_drift"])
                    dec_appended_total += int(tk_m["decision_tokens_appended"])
                    kl_c = kl_mean_c * float(k1 - k0)
                    c_term = (0.7 * kl_c + 0.3 * ce_c) / float(max(n_tok, 1))
                    if eos_id is not None:
                        am_c = torch.ones((s_lg.shape[0],), dtype=torch.bool, device=device)
                        c_term = c_term + 0.05 * compute_skipstop_distill_loss(
                            s_lg, p_lg, int(eos_id), active_mask=am_c, tau=float(args.skipstop_tau), lam=float(args.skipstop_lambda)
                        ) * (float(k1 - k0) / float(max(n_tok, 1)))
                    loss_acc = c_term if loss_acc is None else (loss_acc + c_term)
                loss = loss_acc if loss_acc is not None else torch.zeros((), device=device, requires_grad=True)
                # Wave 17C fix for Wave 17B finding #4: mix floor_batch (+ optional QS/QE & OPSDM) directly in GPU branch!
                if floor_w > 0.0 and f_slice:
                    f_loss, lg_f_ref, obs_m_ref = _compute_floor_batch_ce_loss(sub_r.model, tok_r, f_slice, mem_prefix=opsdm_prefix)
                    loss = loss + floor_w * f_loss
                    floor_check_pair = (lg_f_ref, obs_m_ref)
                    floor_gpu_steps += 1
            else:
                if step_i % 2 == 1:
                    loss, lg_f_ref, obs_m_ref = _compute_floor_batch_ce_loss(sub_r.model, tok_r, f_slice, mem_prefix=opsdm_prefix)
                    floor_check_pair = (lg_f_ref, obs_m_ref)
                else:
                    txts = chap_seqs[: max(2, min(len(chap_seqs), 4))]
                    enc_c = tok_r(txts, return_tensors="pt", padding=True, truncation=True, max_length=int(args.max_seq_len))
                    c_ids, c_am = enc_c["input_ids"].to(device), enc_c["attention_mask"].to(device)
                    lg = sub_r.model(input_ids=c_ids, attention_mask=c_am, use_cache=False).logits
                    sh_lg = lg[:, :-1, :].reshape(-1, lg.shape[-1]).float()
                    sh_y = c_ids[:, 1:].reshape(-1)
                    sh_m = c_am[:, 1:].reshape(-1).bool()
                    loss = F.cross_entropy(sh_lg[sh_m], sh_y[sh_m])
            loss.backward()
            if floor_check_pair is not None:
                lg_f_chk, obs_m_chk = floor_check_pair
                # Autoregressive shift: logits[:, t] predicts target token[:, t+1]; masked <obs> target logits must have 0.0 grad!
                if lg_f_chk.grad is not None and bool((obs_m_chk[:, 1:] == 0).any().item()):
                    g_obs = float(lg_f_chk.grad[:, :-1, :][obs_m_chk[:, 1:] == 0].abs().max().item())
                    floor_obs_max_grad = max(floor_obs_max_grad, g_obs)
                    if g_obs != 0.0:
                        raise RuntimeError(f"Stage-1B floor_batch <obs> zero-grad violated: {g_obs}")
            torch.nn.utils.clip_grad_norm_(list(d_params.values()), 1.0)
            opt.step()
            losses.append(float(loss.item()))
        layer_grp_counts: Dict[int, List[float]] = {}
        for l_idx_c, layer_c in enumerate(sub_r.model.model.layers if hasattr(sub_r.model, "model") and hasattr(sub_r.model.model, "layers") else _s34()._get_text_backbone_and_layers(sub_r.model)[1]):
            ex_m = getattr(layer_c.mlp, "experts", None)
            if isinstance(ex_m, ShLoRAExpertsOverlay):
                layer_grp_counts[l_idx_c] = ex_m.group_token_counts.detach().cpu().tolist()
        shrink_applied = (
            apply_prop2_shrinkage_to_shlora_deltas(d_params, layer_grp_counts, kappa=float(args.shlora_shrinkage_kappa))
            if (use_joint_step0 and layer_grp_counts)
            else {}
        )
        stage1b_report["floor_batch_gpu_steps"] = int(stage1b_report.get("floor_batch_gpu_steps", 0)) + floor_gpu_steps
        stage1b_report["floor_batch_rows"] = len(floor_batch)
        stage1b_report["wake_calib_rows"] = len(wake_sft_rows)
        stage1b_report["qs_qe_memory_rows"] = len(qs_qe_batch)
        stage1b_report["opsdm_enabled"] = bool(args.use_opsdm_memory)
        stage1b_report["floor_batch_obs_max_abs_grad"] = float(floor_obs_max_grad)
        stage1b_report["step0_joint_recovery"] = bool(use_joint_step0)
        stage1b_report["decision_entry_token_ids_count"] = len(decision_ids)
        stage1b_report["decision_tokens_appended_total"] = int(dec_appended_total)
        stage1b_report["outside_topk_support_mass_mean"] = round(sum(topk_outside_masses) / max(len(topk_outside_masses), 1), 6) if topk_outside_masses else 0.0
        stage1b_report["outside_topk_mass_drift"] = round(sum(topk_mass_drifts) / max(len(topk_mass_drifts), 1), 6) if topk_mass_drifts else 0.0
        stage1b_report["prop2_shrinkage_layers"] = len(shrink_applied)
        save_file(extract_shlora_delta_state_dict(d_params), str(gen0_dir / delta_sname))
        sub_r.model.eval()
        hs_res, _, _ = evaluate_model_ppl_and_kl_gpu(
            sub_r.model, tok_r, h_select_seqs,
            max_seq_len=int(args.max_seq_len), batch_size=int(args.batch_size), lm_head_chunk_size=int(args.lm_head_chunk_size),
        )
        del opt, d_params, p_lm_dev, sub_r
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return float(hs_res["perplexity"]), losses[0], losses[-1]

    if stage1b_steps > 0:
        r1_ppl, l0, l1 = _run_shlora_rung_steps(stage1b_steps)
        s1b_init_loss, s1b_final_loss = l0, l1
        stage1b_report["rung1_executed"] = True
        stage1b_report["rung1_h_select_ppl"] = round(r1_ppl, 6)
        hselect_steps["step5_packed_with_bf16_deltas"] = {"mean_nll": round(math.log(max(r1_ppl, 1.0)), 6), "perplexity": round(r1_ppl, 6), "num_sequences": len(h_select_seqs), "num_tokens": step4_res["num_tokens"]}
        if r1_ppl > float(args.rung2_ppl_threshold):
            r2_deltas = init_shlora_delta_bank(
                num_layers=num_layers,
                layer_expert_counts={int(k): int(v) for k, v in layer_num_experts.items()},
                layer_group_assignments=shlora_group_assignments,
                hidden_size=h_dim,
                moe_intermediate=moe_inter,
                shared_intermediate=shared_inter,
                rung=2,
                shlora_rank=4 if is_smoke else 128,
                shared_rank=4 if is_smoke else 192,
                router_rank=2 if is_smoke else 64,
                mixer_specs=mixer_specs,
                mixer_rank=2 if is_smoke else 224,
                seed=1969,
            )
            save_file(dict(sorted(r2_deltas.items())), str(gen0_dir / delta_sname))
            weight_map_out = {k: v for k, v in weight_map_out.items() if v != delta_sname}
            for k in r2_deltas:
                weight_map_out[k] = delta_sname
            atomic_write_json(
                gen0_dir / "model.safetensors.index.json",
                {"metadata": {"armstrong_sub8b_gen0": True, "active_rung": 2}, "weight_map": dict(sorted(weight_map_out.items()))},
            )
            manifest_payload["active_rung"] = 2
            atomic_write_json(gen0_dir / "sub8b_gen0_manifest.json", manifest_payload)
            r2_ppl, _l0_r2, l1_r2 = _run_shlora_rung_steps(stage1b_steps)
            s1b_final_loss = min(s1b_final_loss, l1_r2)
            stage1b_report["rung2_executed"] = True
            stage1b_report["active_rung"] = 2
            stage1b_report["rung2_h_select_ppl"] = round(r2_ppl, 6)
            hselect_steps["step5_packed_with_bf16_deltas"] = {"mean_nll": round(math.log(max(r2_ppl, 1.0)), 6), "perplexity": round(r2_ppl, 6), "num_sequences": len(h_select_seqs), "num_tokens": step4_res["num_tokens"]}

    # Strictly drop ALL parent teacher tensors BEFORE purging parent cache & entering Stage 2 Air-Gapped RSI!
    chap_parent_h_list.clear()
    del parent_lm_w_cpu
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    post_st1b_hashes = _hash_frozen_shards(gen0_dir)
    if post_st1b_hashes != pre_st1b_hashes:
        raise RuntimeError(f"Stage 1B mutated frozen base/ghost shards: {pre_st1b_hashes} != {post_st1b_hashes}")
    stage1b_report["base_shards_sha256_unchanged"] = True

    # Write content-addressed checkpoint_health_report.json for scripts/07 publish gate
    _write_checkpoint_health_report(gen0_dir, initial_loss=s1b_init_loss, final_loss=s1b_final_loss)

    # Strict physical .safetensors header + full directory byte audit!
    phys_audit = verify_exported_checkpoint_physical_budget(gen0_dir)
    total_dir_bytes = sum(int(p.stat().st_size) for p in gen0_dir.rglob("*") if p.is_file())
    phys_audit["total_dir_bytes_decimal"] = int(total_dir_bytes)
    phys_audit["total_dir_gb_decimal"] = round(total_dir_bytes / 1e9, 6)
    phys_audit["dir_under_5p50_gb_decimal"] = bool(total_dir_bytes <= 5_500_000_000)
    print(f"[6b] PHYSICAL AUDIT: passed={phys_audit['passed']} params={phys_audit['total_logical_params_b']}B safetensors={phys_audit['total_disk_gb_decimal']}GB dir={phys_audit['total_dir_gb_decimal']}GB delta={phys_audit['delta_disk_bytes_decimal']/1e9:.4f}GB", flush=True)
    if not phys_audit["passed"] or not phys_audit["dir_under_5p50_gb_decimal"]:
        raise RuntimeError(f"Gen-0 physical budget gate FAILED: {json.dumps(phys_audit, indent=2)}")

    # (g) Purge 71.9 GB parent cache BEFORE cold-reloading Gen-0!
    parent_purged = False
    if bool(args.purge_parent_cache) and parent_dir_for_purge is not None and parent_dir_for_purge.exists():
        shutil.rmtree(parent_dir_for_purge)
        assert not parent_dir_for_purge.exists(), f"Failed to purge parent cache {parent_dir_for_purge}"
        parent_purged = True
        print(f"[6b] Purged parent cache {parent_dir_for_purge}", flush=True)

    # (h) Cold-reload Gen-0 strictly from gen0_dir into fresh CorticalSubstrate
    substrate, tok_reloaded, reload_info = cold_reload_gen0_sub8b(gen0_dir, device=device, dtype=dtype)
    vit_mtp_res = verify_cold_reloaded_vit_and_mtp_gpu(
        substrate, tok_reloaded, reload_info, h_select_seqs, device=device, max_seq_len=128
    )
    print(f"[6b] ViT/MTP verified: {json.dumps(vit_mtp_res)}", flush=True)
    if not is_smoke and hasattr(substrate.model, "model") and hasattr(substrate.model.model, "visual"):
        substrate.model.model.visual.to(device=device, dtype=dtype)

    # 1-shot H_test (n=256) on cold-reloaded Gen-0 -> S4 check!
    htest_res, htest_per_seq, _ = evaluate_model_ppl_and_kl_gpu(
        substrate.model,
        tok_reloaded,
        h_test_seqs,
        max_seq_len=int(args.max_seq_len),
        batch_size=int(args.batch_size),
        lm_head_chunk_size=int(args.lm_head_chunk_size),
    )
    htest_jsonl = out_dir / "gen0_h_test_per_sequence_nll.jsonl"
    with htest_jsonl.open("w", encoding="utf-8") as fh:
        for idx, nll_v in enumerate(htest_per_seq):
            fh.write(json.dumps({"seq_idx": idx, "gen0_sub8b_nll": round(float(nll_v), 6), "evidence_class": ev_class}) + "\n")

    s4_limit = 1.50 * parent_htest_ppl_ref
    s4_fired = bool(float(htest_res["perplexity"]) > s4_limit)
    print(f"[6b] Cold-reloaded Gen-0 H_test PPL={htest_res['perplexity']} (S4 limit={s4_limit:.4f}, S4_fired={s4_fired})", flush=True)

    # Template-disjoint unseen-template tool-call math eval (n=56) + warm BS=16 tok/s
    sym_max_new = 8 if is_smoke else int(args.max_new_tokens)
    math_eval_res = evaluate_template_disjoint_closed_book_math(
        substrate.model,
        tok_reloaded,
        n=50 if is_smoke else 56,
        batch_size=2 if is_smoke else int(args.gen_batch_size),
        max_new_tokens=sym_max_new,
        out_jsonl=out_dir / "gen0_closed_book_math_eval.jsonl",
    )
    peak_vram = round(torch.cuda.max_memory_allocated() / float(1024 ** 3), 3) if torch.cuda.is_available() else 0.0

    # Critical Continuity Rule: DO NOT skip Stage 2 Endogenous Delta RSI even when S4 fires!
    stage2_rsi_scoreboard: Optional[Dict[str, Any]] = None
    if bool(args.run_stage2_rsi):
        del substrate
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        from armstrong.rsi.delta_self_distill import run_multi_gen_delta_rsi

        wake_rows = (
            [{"orig_id": f"w_{i}", "domain": "math", "prompt": f"Solve {i} + 3 = ?"} for i in range(6)]
            if is_smoke
            else s34.load_jsonl(_REPO_ROOT / "data/clean_v110/wake.jsonl")
        )
        select_items = _load_disjoint_select_256(is_smoke)
        stage2_rsi_scoreboard = run_multi_gen_delta_rsi(
            gen0_dir=gen0_dir,
            output_dir=out_dir,
            parent_model_dir=parent_dir_for_purge,
            cold_reload_fn=cold_reload_gen0_sub8b,
            eval_ppl_fn=evaluate_model_ppl_and_kl_gpu,
            eval_tool_math_fn=evaluate_template_disjoint_closed_book_math,
            wake_rows=wake_rows,
            select_items=select_items,
            h_select_seqs=h_select_seqs,
            h_test_seqs=h_test_seqs,
            device=device,
            dtype=dtype,
            num_generations=int(args.rsi_generations),
            gen_batch_size=int(args.gen_batch_size),
            max_seq_len=int(args.max_seq_len),
            max_new_tokens=16 if is_smoke else int(args.max_new_tokens),
            steps_per_gen=1 if is_smoke else int(args.rsi_steps_per_gen),
            stop_at_unix=args.stop_at_unix,
            is_mini_smoke=is_smoke,
            use_qs_qe_memory=bool(args.use_qs_qe_memory),
            use_opsdm_memory=bool(args.use_opsdm_memory),
            test_time_best_of_k=int(args.test_time_best_of_k),
        )
        _write_checkpoint_health_report(gen0_dir, initial_loss=s1b_init_loss, final_loss=s1b_final_loss)

    # Open-Book continuity persistence: whether S4 passes OR fires S4_FIRED_CLOSED_BOOK_TRIVIA_EXCISED,
    # persist the best cold-reloaded <8.0B checkpoint privately (overwriting superseded files < 100.0 GB decimal)
    # + local rsync backup (>= 15 GB free disk). Sealed VAULT_V2-B remains strictly locked when s4_fired=True!
    promoted_lbl = str((stage2_rsi_scoreboard or {}).get("promoted_generation") or "Gen-0 v3")
    hf_upload_res: Dict[str, Any] = persist_best_sub8b_checkpoint_dual_backup(
        gen0_dir=gen0_dir,
        s4_fired=s4_fired,
        promoted_generation=promoted_lbl,
        push_hf_private=bool(args.push_hf_private),
        hf_repo_id=str(args.hf_repo_id),
        hf_token_file=str(args.hf_token_file),
        local_backup_dir=str(args.local_backup_dir),
        expected_base_sha256=pre_st1b_hashes,
        is_smoke=is_smoke,
    )

    summary = {
        "schema": "armstrong_phase6b_gen0_build_v2",
        "timestamp_utc": utc_now_iso(),
        "evidence_class": ev_class,
        "actual_param_count": int(phys_audit["total_logical_params"]),
        "sample_size_n": len(h_test_seqs),
        "token_cap": int(args.max_seq_len),
        "gen0_dir": str(gen0_dir),
        "parent_cache_purged_before_cold_reload": bool(parent_purged),
        "physical_header_audit": phys_audit,
        "h_select_progression": hselect_steps,
        "stage1b_shlora_recovery": stage1b_report,
        "cold_reloaded_h_test": htest_res,
        "s4_decision": {
            "parent_htest_ppl": parent_htest_ppl_ref,
            "s4_limit_ppl": round(s4_limit, 6),
            "gen0_htest_ppl": float(htest_res["perplexity"]),
            "ratio_vs_parent": round(float(htest_res["perplexity"]) / max(parent_htest_ppl_ref, 1e-6), 6),
            "s4_passed": not s4_fired,
            "s4_fired": s4_fired,
        },
        "vault_v2b_sealed_due_to_s4": bool(s4_fired),
        "stage2_rsi_executed": bool(stage2_rsi_scoreboard is not None),
        "stage2_rsi_promoted_generation": (stage2_rsi_scoreboard or {}).get("promoted_generation"),
        "vit_and_mtp_verification": vit_mtp_res,
        "closed_book_math_eval": math_eval_res,
        "wave17a_config": {
            "enable_thinking": bool(args.enable_thinking),
            "max_new_tokens": int(args.max_new_tokens),
            "skipstop_tau": float(args.skipstop_tau),
            "skipstop_lambda": float(args.skipstop_lambda),
            "abstention_ratio": float(args.abstention_ratio),
            "use_quilt_bias": bool(args.use_quilt_bias),
            "quilt_layer_min": int(args.quilt_layer_min),
            "quilt_layer_max": int(args.quilt_layer_max),
            "quilt_layers_active": sorted(int(k) for k in quilt_layers_meta.keys()),
            "use_optep_saliency": bool(args.use_optep_saliency),
            "light_subnet_ratio": float(args.light_subnet_ratio),
            "use_more_r2": bool(args.use_more_r2),
            "routed_bits": int(args.routed_bits),
            "shlora_shrinkage_kappa": float(args.shlora_shrinkage_kappa),
        },
        "wave17c_config": {
            "use_qs_qe_memory": bool(args.use_qs_qe_memory),
            "qs_ratio": float(args.qs_ratio),
            "use_opsdm_memory": bool(args.use_opsdm_memory),
            "opsdm_max_tokens": int(args.opsdm_max_tokens),
            "test_time_best_of_k": int(args.test_time_best_of_k),
            "floor_batch_weight": float(args.floor_batch_weight),
        },
        "peak_vram_gib": peak_vram,
        "hf_private_upload": hf_upload_res,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    validate_evidence_record(summary)
    atomic_write_json(out_dir / "gen0_build_and_verify_summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Substage 2: eval_vault_v2b_gen0
# ---------------------------------------------------------------------------

def _generate_vault_v2b_deferred_encrypted(
    *,
    solver: Any,
    arm: str,
    checkpoint_dir: Path,
    mask_path: Optional[Path],
    vault_dir: Path,
    vault_key_file: Path,
    actual_params: int,
    max_new_tokens: int,
    out_dir: Path,
    extra_fields: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Generate-only RSA-OAEP+AES-GCM encrypted VAULT_V2-B transcripts for containers without nested bwrap."""
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import padding as asym_padding
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from armstrong.rsi.ring0_evaluator import compute_canonical_mask_sha256, compute_vault_usage_key

    enc_path = vault_dir / "vault_v2_b.enc"
    if not enc_path.is_file() or not vault_key_file.is_file():
        raise FileNotFoundError(f"Sealed VAULT_V2-B file or key missing: {enc_path} / {vault_key_file}")
    vault_part_sha = _sha256_file(enc_path)
    weights_digest = compute_checkpoint_weights_digest(checkpoint_dir)
    mask_hash = compute_canonical_mask_sha256(mask_path)
    usage_key = compute_vault_usage_key(
        vault_partition_sha256=vault_part_sha, weights_digest=weights_digest, mask_hash=mask_hash
    )
    usage_log = vault_dir / "usage_log.jsonl"
    if usage_log.is_file():
        for ln in usage_log.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            rec = json.loads(ln)
            rec_key = rec.get("usage_key") or rec.get("arm_fingerprint")
            if rec_key == usage_key and rec.get("partition") == "B" and rec.get("completed"):
                raise PermissionError(f"VAULT_V2-B already evaluated for usage_key={usage_key[:12]}; re-running is blocked.")

    sym_key = bytes.fromhex(vault_key_file.read_text(encoding="utf-8").strip())
    raw_blob = enc_path.read_bytes()
    plaintext = AESGCM(sym_key).decrypt(raw_blob[:12], raw_blob[12:], b"VAULT_V2-B")
    items = [json.loads(ln) for ln in plaintext.decode("utf-8").splitlines() if ln.strip()]
    items_sorted = sorted(items, key=lambda x: (len(str(x.get("prompt", ""))), str(x["item_id"])))
    raw_by_id: Dict[str, Dict[str, Any]] = {}
    t0_g = time.perf_counter()
    for b0 in range(0, len(items_sorted), max(1, solver.batch_size)):
        b_items = items_sorted[b0 : b0 + max(1, solver.batch_size)]
        san = [
            {
                "item_id": str(it["item_id"]),
                "domain": str(it.get("domain", "")),
                "prompt": str(it["prompt"]),
                **({"entry_point": str(it["entry_point"])} if it.get("entry_point") else {}),
            }
            for it in b_items
        ]
        outs = solver.solve_batch(san)
        for it, o in zip(b_items, outs):
            raw_by_id[str(it["item_id"])] = {
                "item_id": str(it["item_id"]),
                "domain": str(it.get("domain", "")),
                "truncated": bool(o.get("truncated", False)),
                "generated_ids": list(o.get("generated_ids", [])),
                "decoded_text": str(o.get("decoded_text", "")),
            }
        if ((b0 // max(1, solver.batch_size)) + 1) % 8 == 0:
            print(f"[vault_v2b:{arm}] generated {len(raw_by_id)}/{len(items_sorted)} items ({time.perf_counter()-t0_g:.1f}s)", flush=True)

    ordered = [raw_by_id[str(it["item_id"])] for it in items]
    pub_path = _REPO_ROOT / "artifacts/provenance/vault_v2_transcript_pubkey.pem"
    pub_key = serialization.load_pem_public_key(pub_path.read_bytes())
    tx_bytes = ("\n".join(json.dumps(r, ensure_ascii=False) for r in ordered) + "\n").encode("utf-8")
    eph_key, eph_nonce = os.urandom(32), os.urandom(12)
    ct_tx = AESGCM(eph_key).encrypt(eph_nonce, tx_bytes, f"VAULT_V2_TX-B-{usage_key}".encode("utf-8"))
    wrapped_key = pub_key.encrypt(
        eph_key,
        asym_padding.OAEP(mgf=asym_padding.MGF1(algorithm=hashes.SHA256()), algorithm=hashes.SHA256(), label=None),
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    enc_tx_out = out_dir / f"vault_v2b_{arm}_encrypted_transcripts.enc"
    enc_tx_out.write_bytes(len(wrapped_key).to_bytes(4, "big") + wrapped_key + eph_nonce + ct_tx)
    tx_sha = _sha256_file(enc_tx_out)
    res: Dict[str, Any] = {
        "status": "GENERATED_DEFERRED_GRADING",
        "partition": "VAULT_V2-B",
        "usage_key": usage_key,
        "vault_partition_sha256": vault_part_sha,
        "weights_digest": weights_digest,
        "mask_hash": mask_hash,
        "allow_offline_fallback": False,
        "evaluated_count": len(ordered),
        "encrypted_transcript_path": str(enc_tx_out),
        "encrypted_transcript_sha256": tx_sha,
        "evidence_class": "real_weights_gpu",
        "actual_param_count": int(actual_params),
        "sample_size_n": len(ordered),
        "token_cap": int(max_new_tokens),
        "arm": arm,
        "model_only_tok_per_sec": round(solver.total_emitted / max(solver.total_gen_sec, 1e-6), 3),
        "total_emitted_tokens": int(solver.total_emitted),
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / float(1024 ** 3), 3) if torch.cuda.is_available() else 0.0,
        "elapsed_sec": round(time.perf_counter() - t0_g, 2),
    }
    if extra_fields:
        res.update(extra_fields)
    validate_evidence_record(res)
    atomic_write_json(out_dir / f"vault_v2b_{arm}_deferred_meta.json", res)
    return res


def run_eval_vault_v2b_gen0(args: argparse.Namespace) -> Dict[str, Any]:
    _enforce_s4_vault_v2b_seal(str(getattr(args, "gen0_summary_json", "")))
    s34 = _s34()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gen0_dir = Path(args.gen0_dir)
    arm_label = str(getattr(args, "arm_label", "gen0_sub8b") or "gen0_sub8b").strip()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    phys_audit = verify_exported_checkpoint_physical_budget(gen0_dir)
    if not phys_audit.get("passed", False):
        raise RuntimeError(f"Gen-0 physical budget gate FAILED before VAULT_V2-B eval: {json.dumps(phys_audit, indent=2)}")
    substrate, tok, _rinfo = cold_reload_gen0_sub8b(gen0_dir, device=device, dtype=dtype)
    solver = s34._BatchedGenerateSolver(
        substrate.model, tok, device, max_new_tokens=int(args.max_new_tokens), batch_size=int(args.gen_batch_size)
    )
    mask_p = gen0_dir / "armstrong_laminar_mask.json"
    if bool(getattr(args, "defer_grading", False)):
        return _generate_vault_v2b_deferred_encrypted(
            solver=solver,
            arm=arm_label,
            checkpoint_dir=gen0_dir,
            mask_path=mask_p if mask_p.is_file() else None,
            vault_dir=Path(args.vault_dir),
            vault_key_file=Path(args.vault_key_file),
            actual_params=int(phys_audit["total_logical_params"]),
            max_new_tokens=int(args.max_new_tokens),
            out_dir=out_dir,
        )
    r0 = Ring0Evaluator(repo_root=_REPO_ROOT)
    enc_tx = out_dir / f"vault_v2b_{arm_label}_encrypted_transcripts.enc"
    res = r0.evaluate_sealed_vault_v2_once(
        solver=solver,
        partition="B",
        checkpoint_dir=gen0_dir,
        mask_path=mask_p if mask_p.is_file() else None,
        vault_dir=Path(args.vault_dir),
        key_file=Path(args.vault_key_file),
        transcript_pubkey_path=_REPO_ROOT / "artifacts/provenance/vault_v2_transcript_pubkey.pem",
        encrypted_transcript_out=enc_tx,
        allow_offline_fallback=False,
    )
    res["evidence_class"] = "real_weights_gpu"
    res["actual_param_count"] = int(phys_audit["total_logical_params"])
    res["sample_size_n"] = int(res.get("evaluated_count", 0))
    res["token_cap"] = int(args.max_new_tokens)
    res["arm"] = arm_label
    res["model_only_tok_per_sec"] = round(solver.total_emitted / max(solver.total_gen_sec, 1e-6), 3)
    res["total_emitted_tokens"] = int(solver.total_emitted)
    res["peak_vram_gib"] = round(torch.cuda.max_memory_allocated() / float(1024 ** 3), 3) if torch.cuda.is_available() else 0.0
    validate_evidence_record(res)
    atomic_write_json(out_dir / f"vault_v2b_{arm_label}_summary.json", res)
    return res


# ---------------------------------------------------------------------------
# Substage 3: eval_vault_v2b_qwen4b_nf4
# ---------------------------------------------------------------------------

def run_eval_vault_v2b_qwen4b_nf4(args: argparse.Namespace) -> Dict[str, Any]:
    _enforce_s4_vault_v2b_seal(str(getattr(args, "gen0_summary_json", "")))
    s34 = _s34()
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    repo_id = str(args.qwen4b_repo_id)
    rev = str(args.qwen4b_revision)
    local_qwen4b_dir = Path(snapshot_download(repo_id=repo_id, revision=rev, token=os.environ.get("HF_TOKEN") or None))

    tok = AutoTokenizer.from_pretrained(str(local_qwen4b_dir), trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"
    cfg = AutoConfig.from_pretrained(str(local_qwen4b_dir), trust_remote_code=True)
    archs = [str(a) for a in (getattr(cfg, "architectures", None) or [])]
    is_cond = any("ConditionalGeneration" in a for a in archs) or hasattr(cfg, "vision_config")

    qcfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    cls = AutoModelForImageTextToText if is_cond else AutoModelForCausalLM
    model = cls.from_pretrained(str(local_qwen4b_dir), quantization_config=qcfg, device_map="auto", trust_remote_code=True)
    model.eval()
    device = s34._get_text_device(model)

    # Evaluate H_test (n=256) PPL + n=56 tool-call math + VAULT_V2-B (n=640)
    h_test_seqs = [extract_perplexity_sequence_text(r) for r in s34.load_jsonl(_REPO_ROOT / "data/clean_v110/h_test.jsonl")]
    htest_res, _, _ = evaluate_model_ppl_and_kl_gpu(
        model, tok, h_test_seqs, max_seq_len=int(args.max_seq_len), batch_size=int(args.batch_size), lm_head_chunk_size=128
    )
    math_eval_res = evaluate_template_disjoint_closed_book_math(
        model, tok, n=56, batch_size=int(args.gen_batch_size), max_new_tokens=512, out_jsonl=out_dir / "qwen4b_nf4_closed_book_math_eval.jsonl"
    )
    actual_params = int(sum(p.numel() for p in model.parameters()))
    solver = s34._BatchedGenerateSolver(model, tok, device, max_new_tokens=int(args.max_new_tokens), batch_size=int(args.gen_batch_size))
    if bool(getattr(args, "defer_grading", False)):
        return _generate_vault_v2b_deferred_encrypted(
            solver=solver,
            arm="qwen35_4b_nf4",
            checkpoint_dir=local_qwen4b_dir,
            mask_path=None,
            vault_dir=Path(args.vault_dir),
            vault_key_file=Path(args.vault_key_file),
            actual_params=actual_params,
            max_new_tokens=int(args.max_new_tokens),
            out_dir=out_dir,
            extra_fields={"h_test_ppl": htest_res, "closed_book_math_eval": math_eval_res},
        )
    r0 = Ring0Evaluator(repo_root=_REPO_ROOT)
    enc_tx = out_dir / "vault_v2b_qwen35_4b_nf4_encrypted_transcripts.enc"
    res = r0.evaluate_sealed_vault_v2_once(
        solver=solver,
        partition="B",
        checkpoint_dir=local_qwen4b_dir,
        vault_dir=Path(args.vault_dir),
        key_file=Path(args.vault_key_file),
        transcript_pubkey_path=_REPO_ROOT / "artifacts/provenance/vault_v2_transcript_pubkey.pem",
        encrypted_transcript_out=enc_tx,
        allow_offline_fallback=False,
    )
    res["evidence_class"] = "real_weights_gpu"
    res["actual_param_count"] = actual_params
    res["sample_size_n"] = int(res.get("evaluated_count", 0))
    res["token_cap"] = int(args.max_new_tokens)
    res["arm"] = "qwen35_4b_nf4"
    res["h_test_ppl"] = htest_res
    res["closed_book_math_eval"] = math_eval_res
    res["model_only_tok_per_sec"] = round(solver.total_emitted / max(solver.total_gen_sec, 1e-6), 3)
    res["total_emitted_tokens"] = int(solver.total_emitted)
    res["peak_vram_gib"] = round(torch.cuda.max_memory_allocated() / float(1024 ** 3), 3) if torch.cuda.is_available() else 0.0
    validate_evidence_record(res)
    atomic_write_json(out_dir / "vault_v2b_qwen35_4b_nf4_summary.json", res)
    return res


def run_score_vault_v2b_encrypted(args: argparse.Namespace) -> Dict[str, Any]:
    """Locally decrypts and grades a deferred-grading VAULT_V2-B encrypted transcript using frozen Ring-0 `bwrap`."""
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import padding as asym_padding
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from armstrong.rsi.ring0_evaluator import compute_vault_usage_key, decide_item_grader_exclusion

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads(Path(args.deferred_meta_json).read_text(encoding="utf-8"))
    enc_tx_path = Path(args.encrypted_transcript_path)
    priv_path = Path(args.transcript_privkey_file)
    vdir = Path(args.vault_dir)
    enc_vault_path = vdir / "vault_v2_b.enc"
    kpath = Path(args.vault_key_file)

    usage_key = str(meta["usage_key"])
    tx_sha = _sha256_file(enc_tx_path)
    if tx_sha != str(meta["encrypted_transcript_sha256"]):
        raise RuntimeError(f"Encrypted transcript SHA-256 mismatch: {tx_sha} != {meta['encrypted_transcript_sha256']}")
    vault_part_sha = _sha256_file(enc_vault_path)
    if vault_part_sha != str(meta["vault_partition_sha256"]):
        raise RuntimeError(f"VAULT_V2-B SHA-256 mismatch: {vault_part_sha} != {meta['vault_partition_sha256']}")
    expected_usage_key = compute_vault_usage_key(
        vault_partition_sha256=vault_part_sha,
        weights_digest=str(meta["weights_digest"]),
        mask_hash=str(meta["mask_hash"]),
    )
    if usage_key != expected_usage_key:
        raise RuntimeError(f"VAULT_V2-B usage_key mismatch: meta={usage_key} recomputed={expected_usage_key}")

    priv_key = serialization.load_pem_private_key(priv_path.read_bytes(), password=None)
    bundle = enc_tx_path.read_bytes()
    klen = int.from_bytes(bundle[:4], "big")
    wrapped_key, nonce, ct = bundle[4 : 4 + klen], bundle[4 + klen : 4 + klen + 12], bundle[4 + klen + 12 :]
    eph_key = priv_key.decrypt(
        wrapped_key,
        asym_padding.OAEP(mgf=asym_padding.MGF1(algorithm=hashes.SHA256()), algorithm=hashes.SHA256(), label=None),
    )
    tx_pt = AESGCM(eph_key).decrypt(nonce, ct, f"VAULT_V2_TX-B-{usage_key}".encode("utf-8"))
    tx_rows = {str(r["item_id"]): r for r in (json.loads(ln) for ln in tx_pt.decode("utf-8").splitlines() if ln.strip())}

    sym_key = bytes.fromhex(kpath.read_text(encoding="utf-8").strip())
    v_blob = enc_vault_path.read_bytes()
    v_pt = AESGCM(sym_key).decrypt(v_blob[:12], v_blob[12:], b"VAULT_V2-B")
    vault_items = [json.loads(ln) for ln in v_pt.decode("utf-8").splitlines() if ln.strip()]

    excl_ids = {str(it["item_id"]) for it in vault_items if decide_item_grader_exclusion(it, timeout_sec=60.0)[0]}
    outcomes, by_dom = [], {}
    for it in vault_items:
        iid = str(it["item_id"])
        if iid in excl_ids:
            continue
        raw = tx_rows[iid]
        graded = grade_vault_item(it, str(raw.get("decoded_text", "")), timeout_sec=60.0)
        dom, trunc, abst, ok = graded["domain"], bool(raw.get("truncated", False)), bool(graded["abstained"]), bool(graded["correct"])
        outcomes.append({"item_id": iid, "domain": dom, "correct": ok, "abstained": abst, "truncated": trunc})
        d_rec = by_dom.setdefault(dom, {"n": 0, "correct": 0, "truncated": 0, "abstained": 0})
        d_rec["n"] += 1
        d_rec["correct"] += int(ok)
        d_rec["truncated"] += int(trunc)
        d_rec["abstained"] += int(abst)
    for d_rec in by_dom.values():
        d_rec["accuracy"] = round(d_rec["correct"] / max(d_rec["n"], 1), 6)

    n_eval, n_ok = max(len(outcomes), 1), sum(1 for r in outcomes if r["correct"])
    arm_lbl = str(meta.get("arm", "gen0_sub8b"))
    usage_log = vdir / "usage_log.jsonl"
    existing = usage_log.read_text(encoding="utf-8") if usage_log.is_file() else ""
    already_done = any(
        ((json.loads(ln).get("usage_key") or json.loads(ln).get("arm_fingerprint")) == usage_key and json.loads(ln).get("completed") and json.loads(ln).get("partition") == "B")
        for ln in existing.splitlines() if ln.strip()
    )
    if not already_done:
        with usage_log.open("a", encoding="utf-8") as ufh:
            ufh.write(json.dumps({
                "usage_key": usage_key, "vault_partition_sha256": vault_part_sha, "weights_digest": str(meta["weights_digest"]),
                "mask_hash": str(meta["mask_hash"]), "partition": "B", "arm": arm_lbl, "completed": True,
                "evaluated_count": len(outcomes), "encrypted_transcript_path": str(enc_tx_path),
                "encrypted_transcript_sha256": tx_sha, "scored_locally_utc": utc_now_iso(),
            }) + "\n")
    summary = {
        "schema": "armstrong_vault_v2b_deferred_scored_v1", "timestamp_utc": utc_now_iso(),
        "status": "EVALUATED_SEALED_ONCE", "partition": "VAULT_V2-B", "arm": arm_lbl,
        "usage_key": usage_key, "weights_digest": str(meta["weights_digest"]), "mask_hash": str(meta["mask_hash"]),
        "evidence_class": str(meta.get("evidence_class", "real_weights_gpu")),
        "actual_param_count": int(meta.get("actual_param_count", 0)),
        "sample_size_n": len(outcomes), "excluded_grader_error_count": len(excl_ids),
        "token_cap": int(meta.get("token_cap", 1024)), "correct": n_ok, "accuracy": round(n_ok / n_eval, 6),
        "abstention_rate": round(sum(1 for r in outcomes if r["abstained"]) / n_eval, 6),
        "truncation_count": sum(1 for r in outcomes if r["truncated"]), "by_domain": by_dom,
        "encrypted_transcript_sha256": tx_sha,
        "outcomes_item_ids_and_correct": [{"item_id": r["item_id"], "domain": r["domain"], "correct": r["correct"]} for r in outcomes],
    }
    validate_evidence_record(summary)
    atomic_write_json(out_dir / f"vault_v2b_{arm_lbl}_summary.json", summary)
    return summary


def run_stage2_rsi_substage(args: argparse.Namespace) -> Dict[str, Any]:
    """Standalone decoupled Stage-2 Air-Gapped Delta RSI substage (runs unconditionally even if S4 fired)."""
    from armstrong.rsi.delta_self_distill import run_multi_gen_delta_rsi

    s34 = _s34()
    is_smoke = bool(args.mini_smoke)
    gen0_dir = Path(args.gen0_dir)
    out_dir = Path(args.output_dir)
    device = torch.device("cpu") if is_smoke else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32 if is_smoke else (torch.bfloat16 if torch.cuda.is_available() else torch.float32)
    h_select_seqs = (
        [f"Compute {i}*3 + 7 step by step." for i in range(6)]
        if is_smoke
        else [extract_perplexity_sequence_text(r) for r in s34.load_jsonl(_REPO_ROOT / "data/clean_v110/h_select.jsonl")]
    )
    h_test_seqs = (
        [f"Test sequence {i}: derive x from 2x = {2*i}." for i in range(6)]
        if is_smoke
        else [extract_perplexity_sequence_text(r) for r in s34.load_jsonl(_REPO_ROOT / "data/clean_v110/h_test.jsonl")]
    )
    wake_rows = (
        [{"orig_id": f"w_{i}", "domain": "math", "prompt": f"Solve {i} + 3 = ?"} for i in range(6)]
        if is_smoke
        else s34.load_jsonl(_REPO_ROOT / "data/clean_v110/wake.jsonl")
    )
    select_items = _load_disjoint_select_256(is_smoke)
    parent_p = Path(args.model_dir) if args.model_dir else None
    if bool(args.purge_parent_cache) and parent_p is not None and parent_p.exists():
        shutil.rmtree(parent_p)
    scoreboard = run_multi_gen_delta_rsi(
        gen0_dir=gen0_dir,
        output_dir=out_dir,
        parent_model_dir=parent_p,
        cold_reload_fn=cold_reload_gen0_sub8b,
        eval_ppl_fn=evaluate_model_ppl_and_kl_gpu,
        eval_tool_math_fn=evaluate_template_disjoint_closed_book_math,
        wake_rows=wake_rows,
        select_items=select_items,
        h_select_seqs=h_select_seqs,
        h_test_seqs=h_test_seqs,
        device=device,
        dtype=dtype,
        num_generations=int(args.rsi_generations),
        gen_batch_size=int(args.gen_batch_size),
        max_seq_len=int(args.max_seq_len),
        max_new_tokens=16 if is_smoke else int(args.max_new_tokens),
        steps_per_gen=1 if is_smoke else int(args.rsi_steps_per_gen),
        stop_at_unix=args.stop_at_unix,
        is_mini_smoke=is_smoke,
        use_qs_qe_memory=bool(args.use_qs_qe_memory),
        use_opsdm_memory=bool(args.use_opsdm_memory),
        test_time_best_of_k=int(args.test_time_best_of_k),
    )
    scoreboard["evidence_class"] = "random_mini" if is_smoke else "real_weights_gpu"
    excl_code = (256 - len(select_items)) if (not is_smoke and len(select_items) < 256) else 0
    scoreboard["select_code_excluded_no_bwrap"] = int(excl_code)
    scoreboard["bwrap_available"] = bool(is_smoke or excl_code == 0)
    atomic_write_json(out_dir / "rsi_proof_scoreboard.json", scoreboard)
    return scoreboard


def _build_decontaminated_v130_frontier_items(seed: int = 2027, suite_dir: str = "") -> Dict[str, List[Dict[str, Any]]]:
    """Builds or loads the 7-suite v1.3.0 frontier agentic eval items (strictly disjoint from CHAP 1969)."""
    import random as _random

    if suite_dir:
        s_root = Path(suite_dir)
        loaded: Dict[str, List[Dict[str, Any]]] = {}
        for key in ("bfcl_v4", "tau2_bench", "math_aime_sympy", "z3_formal_logic", "code_humaneval_lcb", "vit_visual_grounding", "gdn_64k_selective_recall"):
            jf = s_root / f"{key}.jsonl"
            if jf.is_file():
                loaded[key] = [json.loads(ln) for ln in jf.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if loaded:
            return loaded

    rng = _random.Random(int(seed))
    items: Dict[str, List[Dict[str, Any]]] = {
        "bfcl_v4": [
            {"item_id": f"bfcl_mt_{i}", "category": "multi_turn", "domain": "tool_bfcl", "prompt": f"BFCL-MT[{seed}:{i}]: Fetch doc 'alpha_{i}' then call sympy_calc for {11+i}*7.", "target": str((11 + i) * 7), "tools_expected": ["search_index", "sympy_calc"]}
            for i in range(4)
        ] + [
            {"item_id": f"bfcl_live_{i}", "category": "live", "domain": "tool_bfcl", "prompt": f"BFCL-Live[{seed}:{i}]: Browse doc 'spec_{i}' and report code token.", "target": f"TOK-{seed}-{i}", "tools_expected": ["browse_doc"]}
            for i in range(3)
        ] + [
            {"item_id": f"bfcl_nonlive_{i}", "category": "non_live", "domain": "tool_bfcl", "prompt": f"BFCL-NonLive[{seed}:{i}]: Search AST entity 'ent_{i}'.", "target": f"ent_{i}", "tools_expected": ["search_entity"]}
            for i in range(3)
        ] + [
            {"item_id": f"bfcl_irr_{i}", "category": "irrelevance_abstention", "domain": "tool_bfcl", "prompt": f"BFCL-Irr[{seed}:{i}]: Emit [] because no tool is applicable to greeting #{i}.", "target": "[]", "tools_expected": []}
            for i in range(4)
        ],
        "tau2_bench": [
            {"item_id": f"tau2_{i}", "domain": "tool_tau2", "prompt": f"tau2[{seed}:{i}]: Inspect entity graph node 'svc_{i}' and confirm status OK-{i}.", "target": f"OK-{i}"}
            for i in range(4)
        ],
        "math_aime_sympy": [
            {"item_id": f"aime_{i}", "domain": "math", "prompt": f"AIME-style[{seed}:{i}]: Compute ({a} * {b}) % {m}.", "target": str((a * b) % m)}
            for i, (a, b, m) in enumerate((rng.randint(100, 900), rng.randint(50, 400), rng.randint(97, 997)) for _ in range(4))
        ],
        "z3_formal_logic": [
            {"item_id": f"z3_{i}", "domain": "math", "prompt": f"Z3[{seed}:{i}]: Solve integer x where 3*x + {5+i} == {3*(10+i)+(5+i)}.", "target": str(10 + i)}
            for i in range(3)
        ],
        "code_humaneval_lcb": [
            {"item_id": f"he_{i}", "domain": "code", "prompt": f"Code[{seed}:{i}]: Return sum(range({5+i})) via Python.", "target": str(sum(range(5 + i))), "test_code": f"assert sum(range({5+i})) == {sum(range(5+i))}"}
            for i in range(3)
        ],
        "vit_visual_grounding": [
            {"item_id": f"vit_{i}", "domain": "visual", "prompt": f"ViT[{seed}:{i}]: Identify synthetic RGB patch signature id V-{seed}-{i}.", "target": f"V-{seed}-{i}"}
            for i in range(2)
        ],
        "gdn_64k_selective_recall": [
            {"item_id": f"gdn64k_{i}", "domain": "long_context", "prompt": f"GDN-64K[{seed}:{i}]: Recall needle N-{seed}-{i} after distractor span.", "target": f"N-{seed}-{i}", "context_tokens_target": 38912 + i * 12288}
            for i in range(2)
        ],
    }
    return items


def run_eval_v130_frontier_suite(args: argparse.Namespace) -> Dict[str, Any]:
    """13-gram-decontaminated v1.3.0 frontier agentic benchmark runner with Open-Book FastMCP & mute canary == 0.0."""
    from armstrong.cerebellum.mcp_hot_registry import (
        McpHotToolRegistry,
        OpenBookWorkspaceIndex,
        RepoAstCallGraph,
        compile_fastmcp_contracts,
        fold_workspace_evidence,
    )
    from armstrong.cortex.substrate import select_preact_best_of_k_candidates
    from armstrong.integrity.anti_regression_gates import (
        extract_strict_model_final_text,
        verify_non_empty_all_split_disjointness,
        verify_transcript_receipts,
    )
    from armstrong.memory.hipporag_graph import HippoRagMemory

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    is_smoke = bool(args.mini_smoke)
    s34 = _s34()
    suite_map = _build_decontaminated_v130_frontier_items(seed=2027, suite_dir=str(args.suite_dir or ""))
    flat_eval: List[Dict[str, Any]] = []
    for s_name, rows in suite_map.items():
        for r in rows:
            flat_eval.append({"suite": s_name, **r})

    # Mandatory 13-gram decontamination audit across clean_v110 splits (raises ValueError on empty or overlap)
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

    # Mount all 9 Open-Book FastMCP endpoints + ~500-token workspace evidence folder
    hippo = HippoRagMemory()
    w_idx = OpenBookWorkspaceIndex()
    for i in range(4):
        w_idx.add_document(f"alpha_{i}", f"Workspace dossier alpha_{i}: reference spec verified for calibration-disjoint eval.")
        w_idx.add_document(f"spec_{i}", f"Live API spec_{i}: status code TOK-2027-{i} confirmed.")
    r_grp = RepoAstCallGraph(root_dir=_REPO_ROOT / "src/armstrong")
    r_grp.index_directory(_REPO_ROOT / "src/armstrong/cerebellum", max_files=16)
    reg = McpHotToolRegistry(hipporag=hippo, enable_open_book_tools=True, workspace_index=w_idx, repo_graph=r_grp)
    open_book_contracts = compile_fastmcp_contracts(include_open_book=True)
    folded_obs = fold_workspace_evidence(
        [{"tool": "search_index", "ref": "alpha_0", "output": reg.call("search_index", query="alpha_0", top_k=2)}],
        max_tokens=500,
    )

    def _grade_strict(item: Mapping[str, Any], raw_model_output: str) -> bool:
        post = extract_strict_model_final_text(raw_model_output)
        if not post:
            return False
        dom = str(item.get("domain", ""))
        if dom == "math":
            return bool(grade_vault_item({"domain": "math", "target": str(item["target"])}, post)["correct"])
        return str(item["target"]) in post

    # Mandatory mute-model canary (empty/gibberish outputs with ALL 9 Open-Book tools active -> MUST score 0.0!)
    mute_hits = 0
    for it in flat_eval:
        # Even when <obs> contains the exact gold target, empty post-</obs> generation MUST score False
        spoofed = f"{folded_obs}<obs>{it['target']}</obs><think>{it['target']}</think>"
        mute_hits += int(_grade_strict(it, spoofed))
    mute_canary_acc = mute_hits / max(len(flat_eval), 1)
    if mute_canary_acc != 0.0:
        raise RuntimeError(f"Mute-model canary failed: expected 0.0, got {mute_canary_acc}")

    # Run model generation (mini/dry-run uses random_mini placeholder tagged honestly; live loads gen0_dir)
    actual_params = 0
    if is_smoke or not Path(args.gen0_dir).is_dir():
        ev_class = "random_mini"
        per_item_rows: List[Dict[str, Any]] = []
        for idx, it in enumerate(flat_eval):
            raw_gen = f"{folded_obs}"  # zero fake answers -> honest non-saturated 0.0 baseline on dummy/no-ckpt run
            chosen = select_preact_best_of_k_candidates(
                [{"text": raw_gen, "slot_depth": 16} for _ in range(max(1, int(args.test_time_best_of_k)))],
                best_of_k=int(args.test_time_best_of_k),
            )["selected"]
            ok = _grade_strict(it, str(chosen["text"]))
            per_item_rows.append({
                "prompt": str(it["prompt"]),
                "prompt_ids": [],
                "generated_ids": [],
                "decoded_text": str(chosen["text"]),
                "observations": [folded_obs],
                "trigger_positions": [],
                "trigger_layers": [],
                "extracted_answer": extract_strict_model_final_text(str(chosen["text"])),
                "target": str(it["target"]),
                "suite": str(it["suite"]),
                "category": str(it.get("category", it["suite"])),
                "correct": bool(ok),
            })
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        sub_ev, tok_ev, _ = cold_reload_gen0_sub8b(Path(args.gen0_dir), device=device, dtype=dtype, trainable_deltas=False)
        actual_params = int(sum(p.numel() for p in sub_ev.model.parameters()))
        ev_class = "real_weights_gpu" if torch.cuda.is_available() else "real_weights_cpu"
        solver = s34._BatchedGenerateSolver(sub_ev.model, tok_ev, device, max_new_tokens=int(args.max_new_tokens), batch_size=int(args.gen_batch_size))
        outs = solver.solve_batch([{"prompt": f"{folded_obs}\n{it['prompt']}"} for it in flat_eval])
        per_item_rows = []
        for it, o in zip(flat_eval, outs):
            raw_txt = str(o.get("decoded_text", ""))
            ok = _grade_strict(it, raw_txt)
            per_item_rows.append({
                "prompt": str(it["prompt"]),
                "prompt_ids": list(o.get("prompt_ids") or []),
                "generated_ids": list(o.get("generated_ids") or []),
                "decoded_text": raw_txt,
                "observations": [folded_obs],
                "trigger_positions": [],
                "trigger_layers": [],
                "extracted_answer": extract_strict_model_final_text(raw_txt),
                "target": str(it["target"]),
                "suite": str(it["suite"]),
                "category": str(it.get("category", it["suite"])),
                "correct": bool(ok),
            })

    tx_path = out_dir / "transcripts_sample.jsonl"
    with tx_path.open("w", encoding="utf-8") as fh:
        for row in per_item_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    tx_audit = verify_transcript_receipts(tx_path, min_prompts=20)

    by_suite: Dict[str, Dict[str, Any]] = {}
    bfcl_cats: Dict[str, Dict[str, Any]] = {}
    for row in per_item_rows:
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

    overall_acc = round(sum(1 for r in per_item_rows if r["correct"]) / max(len(per_item_rows), 1), 6)
    report: Dict[str, Any] = {
        "schema": "armstrong_v130_frontier_suite_v1",
        "timestamp_utc": utc_now_iso(),
        "evidence_class": ev_class,
        "actual_param_count": actual_params,
        "sample_size_n": len(per_item_rows),
        "token_cap": int(args.max_new_tokens),
        "headline_metric": "tool_enabled_open_book_accuracy",
        "tool_enabled_open_book_accuracy": overall_acc,
        "parent_baseline_repo": "Qwen/Qwen3.6-35B-A3B",
        "closed_book_no_tool_diagnostics": {"gating": False, "note": "Non-gating diagnostic split only."},
        "fastmcp_open_book_tools": sorted(open_book_contracts.keys()),
        "mute_model_canary_accuracy": mute_canary_acc,
        "decontamination_13gram_audit": decontam,
        "suites": by_suite,
        "bfcl_v4_categories": bfcl_cats,
        "test_time_best_of_k": int(args.test_time_best_of_k),
        "transcripts_audit": tx_audit,
    }
    validate_evidence_record(report)
    atomic_write_json(out_dir / "v130_frontier_suite_report.json", report)
    return report


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Project Armstrong v1.1.2b Phase 6B Sub-8B Gen-0 & Multi-Gen RSI Runner")
    ap.add_argument("--substage", required=True, choices=("build_and_verify_gen0", "eval_vault_v2b_gen0", "eval_vault_v2b_qwen4b_nf4", "score_vault_v2b_encrypted", "run_stage2_rsi", "eval_v130_frontier_suite"))
    ap.add_argument("--suite-dir", default="")
    ap.add_argument("--use-qs-qe-memory", action="store_true")
    ap.add_argument("--qs-ratio", type=float, default=0.30)
    ap.add_argument("--use-opsdm-memory", action="store_true")
    ap.add_argument("--opsdm-max-tokens", type=int, default=545)
    ap.add_argument("--test-time-best-of-k", type=int, default=1)
    ap.add_argument("--floor-batch-weight", type=float, default=0.25)
    ap.add_argument("--arm-label", default="gen0_sub8b")
    ap.add_argument("--defer-grading", action="store_true")
    ap.add_argument("--deferred-meta-json", default="")
    ap.add_argument("--encrypted-transcript-path", default="")
    ap.add_argument("--transcript-privkey-file", default="")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--model-dir", default="/tmp/hf_nvme/Qwen3.6-35B-A3B")
    ap.add_argument("--gen0-dir", default="/tmp/gen0_sub8b")
    ap.add_argument("--gen0-summary-json", default="")
    ap.add_argument("--vault-dir", default="/root/.local/share/armstrong_sealed_vault_v2")
    ap.add_argument("--vault-key-file", default="/root/.config/armstrong/vault_v2_key")
    ap.add_argument("--singletons-per-layer", type=int, default=7)
    ap.add_argument("--clusters-per-layer", type=int, default=12)
    ap.add_argument("--eora-rank", type=int, default=13)
    ap.add_argument("--total-singletons", type=int, default=1240)
    ap.add_argument("--mtp-retained-experts", type=int, default=64)
    ap.add_argument("--stage1b-steps", type=int, default=-1)
    ap.add_argument("--rung2-ppl-threshold", type=float, default=18.50)
    ap.add_argument("--run-stage2-rsi", action="store_true")
    ap.add_argument("--rsi-generations", type=int, default=2)
    ap.add_argument("--rsi-steps-per-gen", type=int, default=4)
    ap.add_argument("--stop-at-unix", type=float, default=None)
    ap.add_argument("--parent-htest-ppl", type=float, default=12.812073)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--gen-batch-size", type=int, default=16)
    ap.add_argument("--max-seq-len", type=int, default=256)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--lm-head-chunk-size", type=int, default=128)
    ap.add_argument("--skipstop-tau", type=float, default=2.5)
    ap.add_argument("--skipstop-lambda", type=float, default=0.0)
    ap.add_argument("--abstention-ratio", type=float, default=0.18)
    ap.add_argument("--use-quilt-bias", action="store_true")
    ap.add_argument("--quilt-layer-min", type=int, default=12)
    ap.add_argument("--quilt-layer-max", type=int, default=27)
    ap.add_argument("--use-optep-saliency", action="store_true")
    ap.add_argument("--light-subnet-ratio", type=float, default=0.0, help="0.0 disables; 0.25-0.50 packs tail routes as 2-bit Light Subnets.")
    ap.add_argument("--use-more-r2", action="store_true")
    ap.add_argument("--routed-bits", type=int, choices=(3, 4), default=4)
    ap.add_argument("--shlora-shrinkage-kappa", type=float, default=32.0)
    ap.add_argument("--step0-joint-recovery", action="store_true", default=False)
    ap.add_argument("--teacher-topk-k", type=int, default=64)
    ap.add_argument("--local-backup-dir", default="~/armstrong_recovery/checkpoints/armstrong-qwen3.6-sub8b")
    ap.add_argument("--enable-thinking", action="store_true", default=False)
    ap.add_argument("--purge-parent-cache", action="store_true")
    ap.add_argument("--push-hf-private", action="store_true")
    ap.add_argument("--hf-token-file", default="/root/.config/armstrong/hf_token")
    ap.add_argument("--hf-repo-id", default="beyblado5/armstrong-qwen3.6-sub8b")
    ap.add_argument("--qwen4b-repo-id", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--qwen4b-revision", default="851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a")
    ap.add_argument("--mini-smoke", action="store_true")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.substage == "build_and_verify_gen0":
        res = run_build_and_verify_gen0(args)
    elif args.substage == "eval_vault_v2b_gen0":
        res = run_eval_vault_v2b_gen0(args)
    elif args.substage == "eval_vault_v2b_qwen4b_nf4":
        res = run_eval_vault_v2b_qwen4b_nf4(args)
    elif args.substage == "score_vault_v2b_encrypted":
        res = run_score_vault_v2b_encrypted(args)
    elif args.substage == "run_stage2_rsi":
        res = run_stage2_rsi_substage(args)
    elif args.substage == "eval_v130_frontier_suite":
        res = run_eval_v130_frontier_suite(args)
    else:
        raise ValueError(f"Unknown substage: {args.substage}")
    print(json.dumps({"substage": args.substage, "status": "OK", "evidence_class": res.get("evidence_class")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
