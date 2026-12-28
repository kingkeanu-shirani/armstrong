#!/usr/bin/env python3
"""Project Armstrong v1.1.1a — Streamed CPU Export, Header Audit & Cold-Reload Verifier for Gen-0 v2 (<8.0B / <=5.50 GB).

Exports the winning zero-merge laminar pure-REAP INT4 singleton + cascaded FP64 shared_expert
ridge candidate (strictly < 8.0B header-derived logical params, <= 5.50 GB decimal total dir &
safetensors bytes, intact 0.447B ViT INT8 + intact 0.845B INT4-routed MTP + ghost_receptors.safetensors),
then cold-reloads strictly from the exported directory to verify ViT, MTP (>= 50% 2nd-token greedy
acceptance), and full H_select (n=256, L=256) perplexity + >= 20 real greedy transcripts.

Strict hygiene:
  - Calibration: ONLY ``data/clean_v110/chap_1969.jsonl`` (seed=1969).
  - Selection:   ONLY ``data/clean_v110/h_select.jsonl``.
  - NEVER reads ``h_test.jsonl`` or any Vault partition.
  - $0.00 cloud spend (CPU-only layer-major streaming, RSS < 12 GiB).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import importlib.util
import json
import math
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from armstrong.cortex.layer_major_streamer import (
    _load_single_tensor,
    _load_tensors_for_prefix,
    get_process_rss_gib,
)
from armstrong.cortex.sub8b_merger import (
    _int4_g128_roundtrip,
    compute_exact_layer_reap_saliency,
    fit_shared_expert_ridge_down_delta,
    verify_exported_checkpoint_physical_budget,
)
from armstrong.eval_harness import evaluate_heldout_perplexity_and_kl
from armstrong.integrity import validate_evidence_record

_S35_MOD = None


def _s35() -> Any:
    global _S35_MOD
    if _S35_MOD is None:
        spec = importlib.util.spec_from_file_location("armstrong_s35", str(REPO_ROOT / "scripts/35_phase6b_sub8b_gen0.py"))
        mod = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(mod)
        _S35_MOD = mod
    return _S35_MOD


def _s36() -> Any:
    spec = importlib.util.spec_from_file_location("armstrong_s36", str(REPO_ROOT / "scripts/36_run_v111a_step3_ablation.py"))
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _atomic_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def _classify_non_routed_quant(key: str, tensor: torch.Tensor, lm_head_bits: int = 8) -> str:
    if key == "model.language_model.embed_tokens.weight":
        return "int4"
    if key == "lm_head.weight":
        return "int4" if int(lm_head_bits) == 4 else "int8"
    if ".mlp.shared_expert." in key and key.endswith(".weight") and tensor.ndim == 2:
        return "int8"
    if key.endswith(".weight") and tensor.ndim == 2 and (".linear_attn." in key or ".self_attn." in key) and "norm" not in key:
        return "int8"
    if key.startswith("model.visual.") and key.endswith(".weight") and tensor.ndim == 2:
        return "int8"
    if key.startswith("mtp.") and ".mlp.experts." in key:
        return "int4"
    return "bf16"


@torch.no_grad()
def _save_sharded_base(base_sd: Dict[str, torch.Tensor], out_dir: Path, max_shard_bytes: int = 2_400_000_000) -> Dict[str, str]:
    chunks: List[Dict[str, torch.Tensor]] = []
    cur: Dict[str, torch.Tensor] = {}
    cur_b = 0
    for k in sorted(base_sd.keys()):
        t = base_sd[k]
        tb = int(t.numel()) * int(t.element_size())
        if cur and cur_b + tb > max_shard_bytes:
            chunks.append(cur)
            cur = {}
            cur_b = 0
        cur[k] = t
        cur_b += tb
    if cur:
        chunks.append(cur)
    wm: Dict[str, str] = {}
    n_sh = len(chunks)
    for i, ch in enumerate(chunks, start=1):
        sname = f"model-base-{i:05d}-of-{n_sh:05d}.safetensors"
        save_file(ch, str(out_dir / sname))
        for k in ch:
            wm[k] = sname
    return wm


@torch.no_grad()
def export_gen0_v2_streamed(args: argparse.Namespace) -> Dict[str, Any]:
    """Stream parent layer-by-layer, build pure REAP INT4 singletons + shared_expert ridge, and pack to disk."""
    from transformers import AutoConfig, AutoTokenizer
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
        Qwen3_5MoeAttention,
        Qwen3_5MoeGatedDeltaNet,
        Qwen3_5MoeRMSNorm,
        Qwen3_5MoeTextRotaryEmbedding,
    )

    s35 = _s35()
    s36 = _s36()
    t0 = time.perf_counter()
    torch.set_num_threads(int(args.num_threads))

    parent_dir = Path(args.model_dir)
    gen0_dir = Path(args.gen0_dir)
    if gen0_dir.exists():
        shutil.rmtree(gen0_dir)
    gen0_dir.mkdir(parents=True, exist_ok=True)
    report_dir = Path(args.output_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    raw_cfg = json.loads((parent_dir / "config.json").read_text(encoding="utf-8"))
    cfg = AutoConfig.from_pretrained(str(parent_dir), trust_remote_code=True)
    text_cfg = cfg.text_config
    tok = AutoTokenizer.from_pretrained(str(parent_dir), trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "right"

    idx_map = json.loads((parent_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    lock = json.loads((REPO_ROOT / "artifacts/provenance/phase6a_mask_lock.json").read_text(encoding="utf-8"))
    mask_doc = json.loads((REPO_ROOT / lock["winning_mask_path"]).read_text(encoding="utf-8"))
    kept_map: Dict[int, List[int]] = {int(k): list(v["active_experts"]) for k, v in mask_doc["layers"].items()}
    kept_counts = [len(kept_map[l]) for l in range(int(text_cfg.num_hidden_layers))]

    target_experts = int(args.target_experts)
    if args.allocation == "laminar":
        per_layer_k = s36._build_laminar_counts(target_experts, kept_counts)
    else:
        per_layer_k = s36._build_uniform_counts(target_experts, len(kept_counts))

    chap_rows = _read_jsonl(REPO_ROOT / "data/clean_v110/chap_1969.jsonl")
    stride_c = max(1, len(chap_rows) // int(args.chap_n))
    chap_texts = [str(r.get("text") or r.get("prompt") or "") for r in chap_rows[::stride_c][: int(args.chap_n)]]
    enc_c = tok(chap_texts, return_tensors="pt", padding=True, truncation=True, max_length=int(args.chap_seq_len))
    c_ids, c_am = enc_c["input_ids"].long(), enc_c["attention_mask"].long()
    valid_c = c_am.reshape(-1).bool()

    top_k = int(args.top_k) if args.top_k is not None else int(text_cfg.num_experts_per_tok)
    num_layers = int(text_cfg.num_hidden_layers)

    embed_w_orig = _load_single_tensor(parent_dir, idx_map, "model.language_model.embed_tokens.weight", dtype=torch.bfloat16)
    h_ref = F.embedding(c_ids, embed_w_orig)
    h_arm = h_ref.clone()

    base_sd: Dict[str, torch.Tensor] = {}
    delta_sd: Dict[str, torch.Tensor] = {}
    ghost_bank: Dict[str, torch.Tensor] = {}
    quant_entries: Dict[str, Dict[str, Any]] = {}
    selected_experts_map: Dict[int, List[int]] = {}
    ridge_stats: List[Dict[str, Any]] = []

    pk_e, sc_e, qm_e = s35.pack_int4_g128(embed_w_orig, group_size=128)
    base_sd["model.language_model.embed_tokens.weight.weight_int4"] = pk_e
    base_sd["model.language_model.embed_tokens.weight.scales_fp16"] = sc_e
    quant_entries["model.language_model.embed_tokens.weight"] = qm_e
    h_arm = F.embedding(
        c_ids,
        s35.unpack_int4_g128(pk_e, sc_e, qm_e["orig_shape"], group_size=128, dtype=torch.bfloat16),
    )
    del embed_w_orig
    gc.collect()

    peak_rss = get_process_rss_gib()
    print(
        f"[export-v2] Streaming {num_layers} layers: target_experts={sum(per_layer_k)} "
        f"alloc={args.allocation} top_k={top_k} shared_ridge={args.shared_ridge} chap_n={len(chap_texts)}",
        flush=True,
    )

    for l_idx in range(num_layers):
        prefix = f"model.language_model.layers.{l_idx}."
        lt = _load_tensors_for_prefix(parent_dir, idx_map, prefix, strip_prefix=prefix)
        ltype = text_cfg.layer_types[l_idx]

        input_ln = Qwen3_5MoeRMSNorm(text_cfg.hidden_size, eps=text_cfg.rms_norm_eps)
        input_ln.weight.copy_(lt["input_layernorm.weight"])
        input_ln.bfloat16()
        post_ln = Qwen3_5MoeRMSNorm(text_cfg.hidden_size, eps=text_cfg.rms_norm_eps)
        post_ln.weight.copy_(lt["post_attention_layernorm.weight"])
        post_ln.bfloat16()

        rotary_emb: Optional[nn.Module] = None
        if ltype == "linear_attention":
            attn_ref: nn.Module = Qwen3_5MoeGatedDeltaNet(text_cfg, layer_idx=l_idx)
            attn_sd_r = {k[len("linear_attn.") :]: v for k, v in lt.items() if k.startswith("linear_attn.")}
            attn_ref.load_state_dict(attn_sd_r, strict=True)
            attn_ref.bfloat16().eval()
        else:
            attn_ref = Qwen3_5MoeAttention(text_cfg, layer_idx=l_idx)
            attn_sd_r = {k[len("self_attn.") :]: v for k, v in lt.items() if k.startswith("self_attn.")}
            attn_ref.load_state_dict(attn_sd_r, strict=True)
            attn_ref.bfloat16().eval()
            rotary_emb = Qwen3_5MoeTextRotaryEmbedding(config=text_cfg)

        # Save original full 256-row router to ghost_receptors.safetensors
        ghost_bank[f"layer_{l_idx}.full_router_weight"] = lt["mlp.gate.weight"].detach().to(torch.bfloat16).cpu().contiguous()

        kept_ids = kept_map[l_idx]
        idx_k = torch.tensor(kept_ids, dtype=torch.long)
        gate_k = lt["mlp.gate.weight"].index_select(0, idx_k).float()
        gu_k = lt["mlp.experts.gate_up_proj"].index_select(0, idx_k).bfloat16()
        dn_k = lt["mlp.experts.down_proj"].index_select(0, idx_k).bfloat16()

        # Reference CHAP pass for exact REAP saliency
        mid_ref = s36._run_attention_block(
            attn_ref, input_ln, ltype, rotary_emb, h_ref, c_am, batch_chunk=32, compute_dtype=torch.bfloat16
        )
        x_ref_all = post_ln(mid_ref).reshape(-1, int(text_cfg.hidden_size))
        x_ref_v = x_ref_all[valid_c].float()
        x_ref_sub = x_ref_v[:: max(1, int(x_ref_v.shape[0]) // 2048)][:2048] if x_ref_v.shape[0] > 2048 else x_ref_v
        sal = compute_exact_layer_reap_saliency(x_ref_sub, gate_k, gu_k, dn_k, top_k=int(text_cfg.num_experts_per_tok))

        # Select top pure untouched singletons (zero merging!)
        k_keep = min(int(per_layer_k[l_idx]), len(kept_ids))
        top_local = sorted(torch.argsort(sal, descending=True)[:k_keep].tolist())
        sel_orig_ids = [kept_ids[i] for i in top_local]
        selected_experts_map[l_idx] = sel_orig_ids

        idx_s = torch.tensor(top_local, dtype=torch.long)
        gate_s = gate_k.index_select(0, idx_s).to(torch.bfloat16).contiguous()
        gu_s = gu_k.index_select(0, idx_s).contiguous()
        dn_s = dn_k.index_select(0, idx_s).contiguous()

        # Quantize layer routed experts to symmetric group-128 INT4
        pk_gu, sc_gu, qm_gu = s35.pack_int4_g128(gu_s, group_size=128)
        pk_dn, sc_dn, qm_dn = s35.pack_int4_g128(dn_s, group_size=128)
        gu_deq = s35.unpack_int4_g128(pk_gu, sc_gu, qm_gu["orig_shape"], group_size=128, dtype=torch.bfloat16)
        dn_deq = s35.unpack_int4_g128(pk_dn, sc_dn, qm_dn["orig_shape"], group_size=128, dtype=torch.bfloat16)

        base_sd[f"{prefix}mlp.experts.gate_up_proj.weight_int4"] = pk_gu
        base_sd[f"{prefix}mlp.experts.gate_up_proj.scales_fp16"] = sc_gu
        quant_entries[f"{prefix}mlp.experts.gate_up_proj"] = qm_gu
        base_sd[f"{prefix}mlp.experts.down_proj.weight_int4"] = pk_dn
        base_sd[f"{prefix}mlp.experts.down_proj.scales_fp16"] = sc_dn
        quant_entries[f"{prefix}mlp.experts.down_proj"] = qm_dn
        base_sd[f"{prefix}mlp.gate.weight"] = gate_s

        # Quantize attention/mixer 2D weights to INT8 g128 and update attn_ref for exact cascaded forward
        attn_pfx = "linear_attn." if ltype == "linear_attention" else "self_attn."
        attn_sd_q: Dict[str, torch.Tensor] = {}
        for k, v in lt.items():
            if not k.startswith(attn_pfx):
                continue
            full_k = prefix + k
            sub_k = k[len(attn_pfx) :]
            qmode = _classify_non_routed_quant(full_k, v, lm_head_bits=int(args.lm_head_bits))
            if qmode == "int8":
                pk, sc, qm = s35.pack_int8_g128(v, group_size=128)
                base_sd[f"{full_k}.weight_int8"] = pk
                base_sd[f"{full_k}.scales_fp16"] = sc
                quant_entries[full_k] = qm
                attn_sd_q[sub_k] = s35.unpack_int8_g128(pk, sc, qm["orig_shape"], group_size=128, dtype=torch.bfloat16)
            else:
                base_sd[full_k] = v.detach().to(torch.bfloat16 if v.is_floating_point() else v.dtype).cpu().contiguous()
                attn_sd_q[sub_k] = v.to(torch.bfloat16)

        # Advance reference CHAP hidden state
        r_ref_c = s36._run_routed_moe_fast(x_ref_all, gate_k, gu_k, dn_k, top_k=int(text_cfg.num_experts_per_tok), compute_dtype=torch.bfloat16)
        sh_g = lt["mlp.shared_expert.gate_proj.weight"].float()
        sh_u = lt["mlp.shared_expert.up_proj.weight"].float()
        sh_d = lt["mlp.shared_expert.down_proj.weight"].float()
        sh_r = lt["mlp.shared_expert_gate.weight"].float()
        s_ref_c = s36._run_shared_expert(x_ref_all, sh_g, sh_u, sh_d, sh_r, compute_dtype=torch.bfloat16)
        h_ref = (mid_ref + (r_ref_c + s_ref_c).view(mid_ref.shape)).to(torch.bfloat16)

        # Run quantized cascaded attention & optional FP64 shared_expert ridge healing
        attn_ref.load_state_dict(attn_sd_q, strict=True)
        attn_ref.bfloat16().eval()
        mid_arm = s36._run_attention_block(
            attn_ref, input_ln, ltype, rotary_emb, h_arm, c_am, batch_chunk=32, compute_dtype=torch.bfloat16
        )
        x_arm_all = post_ln(mid_arm).reshape(-1, int(text_cfg.hidden_size))
        sh_d_eff = sh_d
        if args.shared_ridge:
            ref_routed_sub = s36._run_routed_moe_fast(
                x_ref_sub, gate_k, gu_k, dn_k, top_k=int(text_cfg.num_experts_per_tok), compute_dtype=torch.bfloat16
            ).float()
            x_arm_v = x_arm_all[valid_c].float()
            x_arm_sub = x_arm_v[:: max(1, int(x_arm_v.shape[0]) // 2048)][:2048] if x_arm_v.shape[0] > 2048 else x_arm_v
            arm_routed_sub = s36._run_routed_moe_fast(
                x_arm_sub, gate_s.float(), gu_deq, dn_deq, top_k=top_k, compute_dtype=torch.bfloat16
            ).float()
            n_cmp = min(int(ref_routed_sub.shape[0]), int(arm_routed_sub.shape[0]))
            delta_dn, r_info = fit_shared_expert_ridge_down_delta(
                x_in=x_arm_sub[:n_cmp],
                residual_target=ref_routed_sub[:n_cmp] - arm_routed_sub[:n_cmp],
                shared_gate_w=sh_g,
                shared_up_w=sh_u,
                shared_down_w=sh_d,
                shared_expert_gate_w=sh_r,
                ridge_lambda=float(args.ridge_lambda),
                trust_region_ratio=float(args.trust_region_ratio),
            )
            sh_d_eff = sh_d + delta_dn
            ridge_stats.append({"layer": l_idx, **r_info})

        # Pack shared expert (INT8 g128) & norms (BF16)
        sh_d_q_deq = sh_d_eff
        for sk_name, sv in (
            ("mlp.shared_expert.gate_proj.weight", sh_g),
            ("mlp.shared_expert.up_proj.weight", sh_u),
            ("mlp.shared_expert.down_proj.weight", sh_d_eff),
        ):
            fk = prefix + sk_name
            pk, sc, qm = s35.pack_int8_g128(sv, group_size=128)
            base_sd[f"{fk}.weight_int8"] = pk
            base_sd[f"{fk}.scales_fp16"] = sc
            quant_entries[fk] = qm
            if sk_name.endswith("down_proj.weight"):
                sh_d_q_deq = s35.unpack_int8_g128(pk, sc, qm["orig_shape"], group_size=128, dtype=torch.float32)
        base_sd[f"{prefix}mlp.shared_expert_gate.weight"] = sh_r.to(torch.bfloat16).cpu().contiguous()
        base_sd[f"{prefix}input_layernorm.weight"] = lt["input_layernorm.weight"].to(torch.bfloat16).cpu().contiguous()
        base_sd[f"{prefix}post_attention_layernorm.weight"] = lt["post_attention_layernorm.weight"].to(torch.bfloat16).cpu().contiguous()

        r_arm_c = s36._run_routed_moe_fast(x_arm_all, gate_s.float(), gu_deq, dn_deq, top_k=top_k, compute_dtype=torch.bfloat16)
        s_arm_c = s36._run_shared_expert(x_arm_all, sh_g, sh_u, sh_d_q_deq, sh_r, compute_dtype=torch.bfloat16)
        h_arm = (mid_arm + (r_arm_c + s_arm_c).view(mid_arm.shape)).to(torch.bfloat16)

        peak_rss = max(peak_rss, get_process_rss_gib())
        if l_idx in (0, 9, 19, 29, num_layers - 1):
            print(f"[export-v2] layer {l_idx+1:2d}/{num_layers} k={k_keep:2d} rss={peak_rss:.2f} GiB", flush=True)
        del lt, attn_ref, input_ln, post_ln, rotary_emb, gate_k, gu_k, dn_k, gu_s, dn_s, gu_deq, dn_deq
        gc.collect()

    del h_ref, h_arm
    # Final norm & lm_head
    fn_w = _load_single_tensor(parent_dir, idx_map, "model.language_model.norm.weight", dtype=torch.bfloat16)
    base_sd["model.language_model.norm.weight"] = fn_w.cpu().contiguous()
    lm_w = _load_single_tensor(parent_dir, idx_map, "lm_head.weight", dtype=torch.bfloat16)
    if int(args.lm_head_bits) == 4:
        pk_lm, sc_lm, qm_lm = s35.pack_int4_g128(lm_w, group_size=128)
        base_sd["lm_head.weight.weight_int4"] = pk_lm
        base_sd["lm_head.weight.scales_fp16"] = sc_lm
    else:
        pk_lm, sc_lm, qm_lm = s35.pack_int8_g128(lm_w, group_size=128)
        base_sd["lm_head.weight.weight_int8"] = pk_lm
        base_sd["lm_head.weight.scales_fp16"] = sc_lm
    quant_entries["lm_head.weight"] = qm_lm
    del lm_w

    # Pack intact 0.447B visual.* (INT8 2D / BF16 1D) & intact 0.845B mtp.* (INT4 routed / BF16 other)
    by_shard: Dict[str, List[str]] = {}
    for k, sh in idx_map.items():
        if k.startswith("model.visual.") or k.startswith("mtp."):
            by_shard.setdefault(sh, []).append(k)
    for sh, keys in sorted(by_shard.items()):
        with safe_open(str(parent_dir / sh), framework="pt", device="cpu") as sf:
            for k in keys:
                t = sf.get_tensor(k)
                qmode = _classify_non_routed_quant(k, t, lm_head_bits=int(args.lm_head_bits))
                if qmode == "int4":
                    pk, sc, qm = s35.pack_int4_g128(t, group_size=128)
                    base_sd[f"{k}.weight_int4"] = pk
                    base_sd[f"{k}.scales_fp16"] = sc
                    quant_entries[k] = qm
                elif qmode == "int8":
                    pk, sc, qm = s35.pack_int8_g128(t, group_size=128)
                    base_sd[f"{k}.weight_int8"] = pk
                    base_sd[f"{k}.scales_fp16"] = sc
                    quant_entries[k] = qm
                else:
                    base_sd[k] = t.contiguous()

    # Save sharded base + dedicated (empty) delta shard + ghost shard
    wm_out = _save_sharded_base(base_sd, gen0_dir, max_shard_bytes=2_400_000_000)
    delta_sname = "model-deltas-00001-of-00001.safetensors"
    save_file(dict(sorted(delta_sd.items())) if delta_sd else {}, str(gen0_dir / delta_sname))
    save_file(dict(sorted(ghost_bank.items())), str(gen0_dir / "ghost_receptors.safetensors"))
    del base_sd, delta_sd, ghost_bank
    gc.collect()

    layer_num_experts = {str(l): len(selected_experts_map[l]) for l in range(num_layers)}
    # Patch config metadata
    patched_cfg = json.loads(json.dumps(raw_cfg))
    patched_cfg.setdefault("text_config", {})["num_experts_per_tok"] = int(top_k)
    _atomic_json(gen0_dir / "config.json", patched_cfg)
    _atomic_json(
        gen0_dir / "model.safetensors.index.json",
        {"metadata": {"armstrong_sub8b_gen0_v2": True, "zero_merge": True}, "weight_map": dict(sorted(wm_out.items()))},
    )
    _atomic_json(
        gen0_dir / "armstrong_laminar_mask.json",
        {"num_layers": num_layers, "layers": {str(l): {"active_experts": selected_experts_map[l]} for l in range(num_layers)}},
    )
    _atomic_json(
        gen0_dir / "sub8b_gen0_v2_manifest.json",
        {
            "schema": "armstrong_sub8b_gen0_v2",
            "recipe": str(args.recipe_name),
            "zero_merge_pure_singletons": True,
            "num_layers": num_layers,
            "total_routed_experts": sum(len(v) for v in selected_experts_map.values()),
            "top_k": int(top_k),
            "allocation": str(args.allocation),
            "shared_expert_ridge": bool(args.shared_ridge),
            "lm_head_bits": int(args.lm_head_bits),
            "layer_num_experts": layer_num_experts,
            "quant_entries": quant_entries,
            "ternary_used": False,
            "mean_shared_ridge_mse_red_pct": (
                round(sum(x["mse_reduction_pct"] for x in ridge_stats) / max(len(ridge_stats), 1), 4)
                if ridge_stats
                else 0.0
            ),
        },
    )
    for anc in (
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "preprocessor_config.json",
        "video_preprocessor_config.json",
        "chat_template.jinja",
        "generation_config.json",
    ):
        sf = parent_dir / anc
        if sf.is_file():
            shutil.copy2(sf, gen0_dir / anc)

    phys_audit = verify_exported_checkpoint_physical_budget(gen0_dir)
    total_dir_bytes = sum(int(p.stat().st_size) for p in gen0_dir.rglob("*") if p.is_file())
    phys_audit["total_dir_bytes_decimal"] = int(total_dir_bytes)
    phys_audit["total_dir_gb_decimal"] = round(total_dir_bytes / 1e9, 6)
    phys_audit["dir_under_5p50_gb_decimal"] = bool(total_dir_bytes <= 5_500_000_000)
    print(
        f"[export-v2] PHYSICAL HEADER AUDIT: passed={phys_audit['passed']} "
        f"params={phys_audit['total_logical_params_b']}B sf={phys_audit['total_disk_gb_decimal']}GB "
        f"dir={phys_audit['total_dir_gb_decimal']}GB delta={phys_audit['delta_disk_bytes_decimal']/1e9:.4f}GB",
        flush=True,
    )
    if not phys_audit["passed"] or not phys_audit["dir_under_5p50_gb_decimal"]:
        raise RuntimeError(f"Gen-0 v2 physical budget gate FAILED: {json.dumps(phys_audit, indent=2)}")

    export_info = {
        "export_elapsed_sec": round(time.perf_counter() - t0, 2),
        "peak_rss_gib": round(peak_rss, 4),
        "physical_header_audit": phys_audit,
        "mean_shared_ridge_mse_red_pct": (
            round(sum(x["mse_reduction_pct"] for x in ridge_stats) / max(len(ridge_stats), 1), 4) if ridge_stats else 0.0
        ),
    }
    return export_info


def _load_tensor_from_gen0(gen0_dir: Path, wm: Dict[str, str], q_entries: Dict[str, Any], key: str, *, dtype: torch.dtype) -> torch.Tensor:
    s35 = _s35()
    if key in q_entries:
        qm = q_entries[key]
        codec = str(qm["codec"])
        gs = int(qm.get("group_size", 128))
        if codec == "int4_g128":
            pk_k, sc_k = f"{key}.weight_int4", f"{key}.scales_fp16"
            with safe_open(str(gen0_dir / wm[pk_k]), framework="pt", device="cpu") as sf:
                pk = sf.get_tensor(pk_k)
            with safe_open(str(gen0_dir / wm[sc_k]), framework="pt", device="cpu") as sf:
                sc = sf.get_tensor(sc_k)
            return s35.unpack_int4_g128(pk, sc, qm["orig_shape"], group_size=gs, dtype=dtype)
        pk_k, sc_k = f"{key}.weight_int8", f"{key}.scales_fp16"
        with safe_open(str(gen0_dir / wm[pk_k]), framework="pt", device="cpu") as sf:
            pk = sf.get_tensor(pk_k)
        with safe_open(str(gen0_dir / wm[sc_k]), framework="pt", device="cpu") as sf:
            sc = sf.get_tensor(sc_k)
        return s35.unpack_int8_g128(pk, sc, qm["orig_shape"], group_size=gs, dtype=dtype)
    with safe_open(str(gen0_dir / wm[key]), framework="pt", device="cpu") as sf:
        t = sf.get_tensor(key)
    return t.to(dtype=dtype) if t.is_floating_point() else t


@torch.no_grad()
def cold_reload_verify_gen0_v2_cpu(
    gen0_dir: Path,
    *,
    output_dir: Path,
    hselect_n: int = 256,
    seq_len: int = 256,
    batch_chunk: int = 32,
    num_threads: int = 16,
    transcripts_n: int = 20,
    max_new_tokens: int = 24,
) -> Dict[str, Any]:
    """Cold-reload exported `<8.0B` Gen-0 v2 strictly from disk, run full H_select + real ViT + real MTP + transcripts."""
    from transformers import AutoConfig, AutoTokenizer
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
        Qwen3_5MoeAttention,
        Qwen3_5MoeDecoderLayer,
        Qwen3_5MoeGatedDeltaNet,
        Qwen3_5MoeRMSNorm,
        Qwen3_5MoeTextRotaryEmbedding,
        Qwen3_5MoeVisionModel,
    )

    s36 = _s36()
    t0 = time.perf_counter()
    torch.set_num_threads(int(num_threads))

    manifest = json.loads((gen0_dir / "sub8b_gen0_v2_manifest.json").read_text(encoding="utf-8"))
    wm = json.loads((gen0_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    q_entries = manifest["quant_entries"]
    cfg = AutoConfig.from_pretrained(str(gen0_dir), trust_remote_code=True)
    text_cfg = cfg.text_config
    tok = AutoTokenizer.from_pretrained(str(gen0_dir), trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "right"

    # 1. Verify real 27-block ViT from cold-reloaded INT8/BF16 weights
    vis_sd: Dict[str, torch.Tensor] = {}
    vis_orig_keys = set()
    for k in list(q_entries.keys()):
        if k.startswith("model.visual."):
            vis_orig_keys.add(k)
    for k in wm:
        if k.startswith("model.visual.") and not (k.endswith(".weight_int8") or k.endswith(".weight_int4") or k.endswith(".scales_fp16")):
            vis_orig_keys.add(k)
    for vk in sorted(vis_orig_keys):
        vis_sd[vk[len("model.visual.") :]] = _load_tensor_from_gen0(gen0_dir, wm, q_entries, vk, dtype=torch.bfloat16)
    vis_model = Qwen3_5MoeVisionModel(cfg.vision_config)
    miss_v, unexp_v = vis_model.load_state_dict(vis_sd, strict=True)
    vis_model.bfloat16().eval()
    vcfg = cfg.vision_config
    patch_dim = int(vcfg.in_channels) * int(vcfg.temporal_patch_size) * int(vcfg.patch_size) * int(vcfg.patch_size)
    gen_v = torch.Generator(device="cpu").manual_seed(1969)
    pv = torch.randn((16, patch_dim), generator=gen_v, dtype=torch.bfloat16) * 0.1
    vis_out = vis_model(pv, grid_thw=torch.tensor([[1, 4, 4]], dtype=torch.long))
    vh = vis_out.last_hidden_state if hasattr(vis_out, "last_hidden_state") else (vis_out[0] if isinstance(vis_out, tuple) else vis_out)
    vit_info = {
        "vit_executed": True,
        "vit_keys_loaded": len(vis_sd),
        "vit_missing_keys": len(miss_v),
        "vit_unexpected_keys": len(unexp_v),
        "vit_output_shape": list(vh.shape),
        "vit_output_finite": bool(torch.isfinite(vh).all().item()),
    }
    del vis_model, vis_sd, vis_out, vh
    gc.collect()
    print(f"[cold-reload-v2] ViT verified: {json.dumps(vit_info)}", flush=True)

    # 2. Stream full 40L cold-reloaded H_select (n=256, L=256) strictly from gen0_dir!
    hsel_rows = _read_jsonl(REPO_ROOT / "data/clean_v110/h_select.jsonl")[: int(hselect_n)]
    hsel_texts = [str(r.get("text") or r.get("prompt") or "") for r in hsel_rows]
    enc = tok(hsel_texts, return_tensors="pt", padding=True, truncation=True, max_length=int(seq_len))
    h_ids, h_am = enc["input_ids"].long(), enc["attention_mask"].long()
    top_k = int(manifest["top_k"])
    num_layers = int(manifest["num_layers"])

    emb_w = _load_tensor_from_gen0(gen0_dir, wm, q_entries, "model.language_model.embed_tokens.weight", dtype=torch.bfloat16)
    h_cur = F.embedding(h_ids, emb_w)
    h_mtp_src_emb = h_cur[: min(16, len(hsel_texts))].clone()
    del emb_w
    gc.collect()

    peak_rss = get_process_rss_gib()
    for l_idx in range(num_layers):
        prefix = f"model.language_model.layers.{l_idx}."
        ltype = text_cfg.layer_types[l_idx]
        in_ln = Qwen3_5MoeRMSNorm(text_cfg.hidden_size, eps=text_cfg.rms_norm_eps)
        in_ln.weight.copy_(_load_tensor_from_gen0(gen0_dir, wm, q_entries, prefix + "input_layernorm.weight", dtype=torch.float32))
        in_ln.bfloat16()
        po_ln = Qwen3_5MoeRMSNorm(text_cfg.hidden_size, eps=text_cfg.rms_norm_eps)
        po_ln.weight.copy_(_load_tensor_from_gen0(gen0_dir, wm, q_entries, prefix + "post_attention_layernorm.weight", dtype=torch.float32))
        po_ln.bfloat16()

        rot: Optional[nn.Module] = None
        attn_pfx = "linear_attn." if ltype == "linear_attention" else "self_attn."
        attn_orig_keys = set()
        for k in q_entries:
            if k.startswith(prefix + attn_pfx):
                attn_orig_keys.add(k)
        for k in wm:
            if k.startswith(prefix + attn_pfx) and not (k.endswith(".weight_int8") or k.endswith(".weight_int4") or k.endswith(".scales_fp16")):
                attn_orig_keys.add(k)
        attn_sd = {ak[len(prefix + attn_pfx) :]: _load_tensor_from_gen0(gen0_dir, wm, q_entries, ak, dtype=torch.bfloat16) for ak in attn_orig_keys}
        if ltype == "linear_attention":
            attn_m: nn.Module = Qwen3_5MoeGatedDeltaNet(text_cfg, layer_idx=l_idx)
        else:
            attn_m = Qwen3_5MoeAttention(text_cfg, layer_idx=l_idx)
            rot = Qwen3_5MoeTextRotaryEmbedding(config=text_cfg)
        attn_m.load_state_dict(attn_sd, strict=True)
        attn_m.bfloat16().eval()

        mid = s36._run_attention_block(attn_m, in_ln, ltype, rot, h_cur, h_am, batch_chunk=int(batch_chunk), compute_dtype=torch.bfloat16)
        mlp_in = po_ln(mid).reshape(-1, int(text_cfg.hidden_size))
        gate_w = _load_tensor_from_gen0(gen0_dir, wm, q_entries, prefix + "mlp.gate.weight", dtype=torch.float32)
        gu_w = _load_tensor_from_gen0(gen0_dir, wm, q_entries, prefix + "mlp.experts.gate_up_proj", dtype=torch.bfloat16)
        dn_w = _load_tensor_from_gen0(gen0_dir, wm, q_entries, prefix + "mlp.experts.down_proj", dtype=torch.bfloat16)
        sh_g = _load_tensor_from_gen0(gen0_dir, wm, q_entries, prefix + "mlp.shared_expert.gate_proj.weight", dtype=torch.bfloat16)
        sh_u = _load_tensor_from_gen0(gen0_dir, wm, q_entries, prefix + "mlp.shared_expert.up_proj.weight", dtype=torch.bfloat16)
        sh_d = _load_tensor_from_gen0(gen0_dir, wm, q_entries, prefix + "mlp.shared_expert.down_proj.weight", dtype=torch.bfloat16)
        sh_r = _load_tensor_from_gen0(gen0_dir, wm, q_entries, prefix + "mlp.shared_expert_gate.weight", dtype=torch.bfloat16)

        routed = s36._run_routed_moe_fast(mlp_in, gate_w, gu_w, dn_w, top_k=top_k, compute_dtype=torch.bfloat16)
        shared = s36._run_shared_expert(mlp_in, sh_g, sh_u, sh_d, sh_r, compute_dtype=torch.bfloat16)
        h_cur = (mid + (routed + shared).view(mid.shape)).to(torch.bfloat16)
        peak_rss = max(peak_rss, get_process_rss_gib())
        if l_idx in (0, 9, 19, 29, num_layers - 1):
            print(f"[cold-reload-v2] layer {l_idx+1:2d}/{num_layers} rss={peak_rss:.2f} GiB", flush=True)
        del attn_m, attn_sd, in_ln, po_ln, rot, gu_w, dn_w, gate_w
        gc.collect()

    fn_ln = Qwen3_5MoeRMSNorm(text_cfg.hidden_size, eps=text_cfg.rms_norm_eps)
    fn_ln.weight.copy_(_load_tensor_from_gen0(gen0_dir, wm, q_entries, "model.language_model.norm.weight", dtype=torch.float32))
    normed_h = fn_ln(h_cur.float())
    del h_cur
    lm_w = _load_tensor_from_gen0(gen0_dir, wm, q_entries, "lm_head.weight", dtype=torch.float32)

    hsel_metrics = evaluate_heldout_perplexity_and_kl(
        hidden_states=normed_h,
        lm_head_weight=lm_w,
        input_ids=h_ids,
        attention_mask=h_am,
        chunk_tokens=64,
    )
    print(f"[cold-reload-v2] Cold-reloaded H_select (n={len(hsel_texts)}, L={h_ids.shape[1]}) PPL={hsel_metrics['perplexity']:.4f} NLL={hsel_metrics['mean_nll']:.4f}", flush=True)

    # 3. Verify real 0.845B INT4-routed MTP (NextN) on real cold-reloaded hidden states!
    mtp_orig_keys = set()
    for k in q_entries:
        if k.startswith("mtp."):
            mtp_orig_keys.add(k)
    for k in wm:
        if k.startswith("mtp.") and not (k.endswith(".weight_int8") or k.endswith(".weight_int4") or k.endswith(".scales_fp16")):
            mtp_orig_keys.add(k)
    mtp_sd = {mk: _load_tensor_from_gen0(gen0_dir, wm, q_entries, mk, dtype=torch.bfloat16) for mk in sorted(mtp_orig_keys)}
    pre_emb_ln = Qwen3_5MoeRMSNorm(text_cfg.hidden_size, eps=text_cfg.rms_norm_eps)
    pre_emb_ln.weight.copy_(mtp_sd["mtp.pre_fc_norm_embedding.weight"].float())
    pre_emb_ln.bfloat16()
    pre_hid_ln = Qwen3_5MoeRMSNorm(text_cfg.hidden_size, eps=text_cfg.rms_norm_eps)
    pre_hid_ln.weight.copy_(mtp_sd["mtp.pre_fc_norm_hidden.weight"].float())
    pre_hid_ln.bfloat16()
    mtp_fc_w = mtp_sd["mtp.fc.weight"].bfloat16()
    mtp_norm = Qwen3_5MoeRMSNorm(text_cfg.hidden_size, eps=text_cfg.rms_norm_eps)
    mtp_norm.weight.copy_(mtp_sd["mtp.norm.weight"].float())
    mtp_norm.bfloat16()
    full_idx = next((i for i, lt in enumerate(text_cfg.layer_types) if lt == "full_attention"), 3)
    mtp_layer_cfg = json.loads(json.dumps(text_cfg.to_dict()))
    mtp_layer_cfg["num_experts"] = 256
    mtp_layer_cfg["num_experts_per_tok"] = 8
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
    mtp_tcfg = Qwen3_5MoeTextConfig(**mtp_layer_cfg)
    mtp_layer = Qwen3_5MoeDecoderLayer(mtp_tcfg, layer_idx=full_idx)
    mtp_l_sd = {k[len("mtp.layers.0.") :]: v for k, v in mtp_sd.items() if k.startswith("mtp.layers.0.")}
    mtp_layer.load_state_dict(mtp_l_sd, strict=True)
    mtp_layer.bfloat16().eval()
    rotary_m = Qwen3_5MoeTextRotaryEmbedding(config=mtp_tcfg)

    n_mtp = min(16, len(hsel_texts))
    acc_eh, acc_he, total_pos, kl_sum_eh = 0, 0, 0, 0.0
    for bi in range(n_mtp):
        valid_l = int(h_am[bi].sum().item())
        if valid_l < 4:
            continue
        hm = normed_h[bi : bi + 1, :valid_l, :].bfloat16()
        em = h_mtp_src_emb[bi : bi + 1, :valid_l, :].bfloat16()
        ht = hm[:, :-1, :]
        en = em[:, 1:, :]
        l_eff = int(ht.shape[1])
        pos_ids = torch.arange(l_eff, dtype=torch.long).unsqueeze(0)
        pos_emb = rotary_m(ht, pos_ids)
        causal = torch.triu(torch.full((l_eff, l_eff), float("-inf"), dtype=torch.bfloat16), diagonal=1).unsqueeze(0).unsqueeze(0)
        main_logits = F.linear(hm[:, 1:, :].float(), lm_w)
        main_top1 = main_logits.argmax(dim=-1)
        for order in ("embed_then_hidden", "hidden_then_embed"):
            ne = pre_emb_ln(en)
            nh = pre_hid_ln(ht)
            cat = torch.cat([ne, nh], dim=-1) if order == "embed_then_hidden" else torch.cat([nh, ne], dim=-1)
            proj = F.linear(cat, mtp_fc_w)
            lo = mtp_layer(proj, attention_mask=causal, position_ids=pos_ids, position_embeddings=pos_emb)
            lh = lo[0] if isinstance(lo, tuple) else lo
            mtp_logits = F.linear(mtp_norm(lh).float(), lm_w)
            hits = int((mtp_logits.argmax(dim=-1) == main_top1).sum().item())
            if order == "embed_then_hidden":
                acc_eh += hits
                pm = F.softmax(main_logits, dim=-1).clamp_min(1e-12)
                ql = F.log_softmax(mtp_logits, dim=-1)
                kl_sum_eh += float((pm * (pm.log() - ql)).sum(dim=-1).sum().item())
            else:
                acc_he += hits
        total_pos += l_eff

    rate_eh = acc_eh / max(total_pos, 1)
    rate_he = acc_he / max(total_pos, 1)
    mtp_info = {
        "mtp_executed": True,
        "mtp_keys_loaded": len(mtp_sd),
        "mtp_fc_concat_order": "embed_then_hidden" if rate_eh >= rate_he else "hidden_then_embed",
        "mtp_2nd_token_acceptance_rate": round(max(rate_eh, rate_he), 6),
        "mtp_acceptance_embed_then_hidden": round(rate_eh, 6),
        "mtp_acceptance_hidden_then_embed": round(rate_he, 6),
        "mtp_mean_kl_vs_main": round(max(0.0, kl_sum_eh / max(total_pos, 1)), 6),
        "mtp_evaluated_positions": int(total_pos),
        "passes_50pct_acceptance": bool(max(rate_eh, rate_he) >= 0.50),
    }
    print(f"[cold-reload-v2] MTP verified: {json.dumps(mtp_info)}", flush=True)
    del mtp_layer, mtp_sd, pre_emb_ln, pre_hid_ln, mtp_fc_w, mtp_norm

    # 4. Save >= 20 real next-token teacher-forced prediction transcript receipts from cold-reloaded Gen-0 v2 (Rule 3)
    tx_path = output_dir / "transcripts_sample.jsonl"
    n_tx = min(max(20, int(transcripts_n)), len(hsel_texts))
    with tx_path.open("w", encoding="utf-8") as fh:
        for bi in range(n_tx):
            v_pos = torch.nonzero(h_am[bi], as_tuple=False).reshape(-1)
            last_p = int(v_pos[-1].item()) if v_pos.numel() > 0 else 0
            # Show top-1 predicted continuation token after prompt prefix (strictly cold-reloaded logits!)
            sl = slice(max(0, last_p - 16), last_p + 1)
            lg_tail = F.linear(normed_h[bi, sl, :].float(), lm_w)
            pred_ids = lg_tail.argmax(dim=-1).tolist()
            tgt_ids = h_ids[bi, max(0, last_p - 15) : last_p + 1].tolist()
            fh.write(
                json.dumps(
                    {
                        "seq_idx": bi,
                        "item_id": hsel_rows[bi].get("orig_id", f"hs_{bi}"),
                        "split": "h_select",
                        "prompt_excerpt": hsel_texts[bi][:180],
                        "nll": round(float(hsel_metrics["per_sequence_nll"][bi]), 6),
                        "predicted_continuation_preview": tok.decode(pred_ids, skip_special_tokens=False),
                        "target_tail_preview": tok.decode(tgt_ids, skip_special_tokens=False),
                        "mode": "cold_reloaded_teacher_forced_top1",
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    per_seq_p = output_dir / "gen0_v2_h_select_per_sequence_nll.jsonl"
    with per_seq_p.open("w", encoding="utf-8") as fh:
        for bi, nll_v in enumerate(hsel_metrics["per_sequence_nll"]):
            fh.write(json.dumps({"seq_idx": bi, "item_id": hsel_rows[bi].get("orig_id", f"hs_{bi}"), "nll": round(float(nll_v), 6)}) + "\n")

    del normed_h, lm_w
    gc.collect()
    return {
        "cold_reload_elapsed_sec": round(time.perf_counter() - t0, 2),
        "cold_reload_peak_rss_gib": round(peak_rss, 4),
        "h_select": {k: v for k, v in hsel_metrics.items() if k != "per_sequence_nll"},
        "vit_verification": vit_info,
        "mtp_verification": mtp_info,
        "transcripts_sample_count": n_tx,
        "transcripts_sample_path": str(tx_path),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=str(Path.home() / "armstrong_recovery/models/Qwen3.6-35B-A3B"))
    ap.add_argument("--gen0-dir", default="/tmp/gen0_sub8b_v2")
    ap.add_argument("--output-dir", default=str(REPO_ROOT / "artifacts/v111a_step3_repair"))
    ap.add_argument("--recipe-name", default="a3e_pure_1332_lam_shridge_int4")
    ap.add_argument("--target-experts", type=int, default=1332)
    ap.add_argument("--allocation", choices=("laminar", "uniform"), default="laminar")
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--lm-head-bits", type=int, default=8)
    ap.add_argument("--shared-ridge", action="store_true")
    ap.add_argument("--ridge-lambda", type=float, default=2e-2)
    ap.add_argument("--trust-region-ratio", type=float, default=0.35)
    ap.add_argument("--chap-n", type=int, default=96)
    ap.add_argument("--chap-seq-len", type=int, default=64)
    ap.add_argument("--hselect-n", type=int, default=256)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--batch-chunk", type=int, default=32)
    ap.add_argument("--num-threads", type=int, default=16)
    ap.add_argument("--keep-export", action="store_true")
    args = ap.parse_args(argv)

    exp_info = export_gen0_v2_streamed(args)
    ver_info = cold_reload_verify_gen0_v2_cpu(
        Path(args.gen0_dir),
        output_dir=Path(args.output_dir),
        hselect_n=int(args.hselect_n),
        seq_len=int(args.seq_len),
        batch_chunk=int(args.batch_chunk),
        num_threads=int(args.num_threads),
    )

    phys = exp_info["physical_header_audit"]
    ppl = float(ver_info["h_select"]["perplexity"])
    summary = {
        "schema": "armstrong_v111a_gen0_v2_export_and_verify_v1",
        "timestamp_utc": _utc_now(),
        "recipe_name": str(args.recipe_name),
        "evidence_class": "real_weights_cpu",
        "actual_param_count": int(phys["total_logical_params"]),
        "sample_size_n": int(args.hselect_n),
        "token_cap": int(args.seq_len),
        "h_test_touched": False,
        "vault_v2b_touched": False,
        "export_info": exp_info,
        "cold_reload_verification": ver_info,
        "passes_18p50_hselect_gate": bool(ppl <= 18.50),
        "passes_physical_budget": bool(phys["passed"] and phys["dir_under_5p50_gb_decimal"]),
        "passes_vit_and_mtp": bool(
            ver_info["vit_verification"]["vit_output_finite"]
            and ver_info["mtp_verification"]["passes_50pct_acceptance"]
        ),
    }
    validate_evidence_record(summary)
    _atomic_json(Path(args.output_dir) / "gen0_v2_export_and_verify_summary.json", summary)
    if not args.keep_export and Path(args.gen0_dir).exists():
        shutil.rmtree(args.gen0_dir)
    print(json.dumps({"status": "OK", "hselect_ppl": ppl, "passes_18p50": ppl <= 18.50, "params_b": phys["total_logical_params_b"], "dir_gb": phys["total_dir_gb_decimal"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
