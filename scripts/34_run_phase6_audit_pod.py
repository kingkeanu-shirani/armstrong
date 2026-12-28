#!/usr/bin/env python3
"""Project Armstrong v1.1.0-audit — Modular Phase 6 GPU Verification & Sub-8B Runner.

Supports discrete, resumable `--substage` execution wrapped by
`scripts/20_runpod_v080_edge_cloud_driver.py::run_detached_resumable_substage` so every
sub-stage writes raw per-item JSONL transcripts and SHA-256 manifests downloaded off the pod
immediately upon completion.

Sub-stages:
  - preflight           : CUDA torch>=2.9, BF16 _grouped_mm, Ring-0 SHA-256, VAULT_V2 ciphertext SHA-256
  - 6a_htest_ppl        : H_test (n=256) PPL & dense-parent KL across arms (i)-(v) + tok/s cost projection
  - 6a_vault_v2a        : Sealed VAULT_V2-A (n=320) via Ring0Evaluator.evaluate_sealed_vault_v2_once
  - 6a_detector_shootout: Single closed-book pass on D_fit/D_tune_quorum/D_test (n=260 each) + S1 shootout
  - 6a_live_decoder_20  : 20-item pre-registered D_test live-decoder prefill_skip ON vs OFF (UNDERPOWERED)
  - 6a_evaluate_s1_s2   : Pre-registered B=10,000 paired bootstrap CIs for S1 and S2 stopping rules
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from armstrong.cortex.chap_surgery import BrodmannLaminarMask, LayerMaskSpec
from armstrong.eval_harness import evaluate_heldout_perplexity_and_kl
from armstrong.integrity import validate_evidence_record, verify_transcript_receipts
from armstrong.rsi.ring0_evaluator import (
    Ring0Evaluator,
    compute_canonical_mask_sha256,
    compute_checkpoint_weights_digest,
    compute_vault_usage_key,
    decide_item_grader_exclusion,
    grade_vault_item,
    verify_integrity,
)
from armstrong.runtime.live_decoder import passive_moe_prefill_skip
from armstrong.subcortical.acc_ghost_monitor import (
    AccGhostMonitor,
    AlarmKind,
    load_validated_ghost_thresholds,
)
from armstrong.subcortical.roc_calibration import (
    compute_aurc,
    compute_router_weights_sha256,
    evaluate_error_detection_three_way,
    fit_error_thresholds_and_quorum,
)

PHASE6A_SUB_BUDGET_USD = 9.00
PHASE6_S5_SOFT_STOP_USD = 15.00
PHASE6_HARD_CAP_USD = 18.00
RESERVE_MIN = 15.0


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def load_kept_map_from_mask_json(mask_path: Path) -> Dict[int, List[int]]:
    data = json.loads(mask_path.read_text(encoding="utf-8"))
    if "layers" in data and isinstance(data["layers"], dict):
        out: Dict[int, List[int]] = {}
        for k, v in data["layers"].items():
            kept = v.get("active_experts") if "active_experts" in v else v.get("kept_experts")
            if kept is None:
                raise ValueError(f"Layer {k} in {mask_path} missing active_experts/kept_experts")
            out[int(k)] = [int(x) for x in kept]
        return out
    if "layers" in data and isinstance(data["layers"], list):
        out_l: Dict[int, List[int]] = {}
        for row in data["layers"]:
            kept = row.get("active_experts") if "active_experts" in row else row.get("kept_experts")
            if kept is None:
                raise ValueError(f"Layer row in {mask_path} missing active_experts/kept_experts")
            out_l[int(row["layer_idx"])] = [int(x) for x in kept]
        return out_l
    if "layer_masks" in data and isinstance(data["layer_masks"], dict):
        return {
            int(k): [int(x) for x in (v.get("active_experts") if "active_experts" in v else v["kept_experts"])]
            for k, v in data["layer_masks"].items()
        }
    if "kept_experts_by_layer" in data:
        return {int(k): [int(x) for x in v] for k, v in data["kept_experts_by_layer"].items()}
    raise ValueError(f"Unrecognized mask JSON schema in {mask_path}")


def _get_text_backbone_and_layers(model: torch.nn.Module) -> Tuple[torch.nn.Module, Sequence[torch.nn.Module]]:
    if hasattr(model, "model") and hasattr(model.model, "language_model") and hasattr(model.model.language_model, "layers"):
        return model.model.language_model, model.model.language_model.layers
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model, model.model.layers
    if hasattr(model, "layers"):
        return model, model.layers
    raise AttributeError("Unable to locate transformer decoder backbone/layers on model")


def _get_text_device(model: torch.nn.Module) -> torch.device:
    """Returns the device of the text language_model backbone (never model.visual on CPU)."""
    backbone, _layers = _get_text_backbone_and_layers(model)
    return next(backbone.parameters()).device


class _ModelSubstrateAdapter:
    """Minimal adapter exposing .model and .discover_moe_blocks() for passive_moe_prefill_skip."""

    def __init__(self, model: torch.nn.Module) -> None:
        self.model = model

    def discover_moe_blocks(self) -> List[Any]:
        return []


@contextmanager
def apply_pre_topk_router_mask(
    model: torch.nn.Module,
    kept_by_layer: Optional[Mapping[int, Sequence[int]]],
    *,
    num_experts: int = 256,
    capture_excised_mass: Optional[Dict[int, List[float]]] = None,
    capture_selected_experts: Optional[Dict[int, List[int]]] = None,
    capture_per_token_excised_mass: Optional[Dict[int, List[torch.Tensor]]] = None,
):
    """Applies exact pre-topk -inf router masking inside Qwen3_5MoeTopKRouter.forward.

    Qwen3_5MoeSparseMoeBlock discards out[0] (router_logits) and consumes out[1] (routing_weights)
    and out[2] (selected_experts). Wrapping gate.forward ensures excised logits are masked to -inf
    STRICTLY PRIOR to softmax, topk, and top-k renormalization.
    """
    if kept_by_layer is None:
        yield
        return

    _backbone, layers = _get_text_backbone_and_layers(model)
    originals: List[Tuple[torch.nn.Module, Any]] = []
    for l_idx, layer in enumerate(layers):
        mlp = getattr(layer, "mlp", None)
        gate = getattr(mlp, "gate", None)
        if gate is None or l_idx not in kept_by_layer:
            continue
        kept_set = set(int(x) for x in kept_by_layer[l_idx])
        excised_idx = [i for i in range(num_experts) if i not in kept_set]
        if not excised_idx:
            continue
        excised_t_cpu = torch.tensor(excised_idx, dtype=torch.long)
        orig_fwd = gate.forward
        originals.append((gate, orig_fwd))

        def _make_wrapped_forward(
            g_mod: torch.nn.Module,
            layer_id: int,
            ex_cpu: torch.Tensor,
        ):
            def _wrapped_forward(hidden_states: torch.Tensor):
                h_dim = int(getattr(g_mod, "hidden_dim", g_mod.weight.shape[-1]))
                top_k = int(getattr(g_mod, "top_k", 8))
                hs = hidden_states.reshape(-1, h_dim)
                router_logits = F.linear(hs, g_mod.weight)
                ex = ex_cpu.to(device=router_logits.device)
                if capture_excised_mass is not None or capture_per_token_excised_mass is not None:
                    with torch.no_grad():
                        full_probs = torch.softmax(router_logits, dtype=torch.float32, dim=-1)
                        tok_ex_mass = full_probs[:, ex].sum(dim=-1)
                        if capture_excised_mass is not None:
                            capture_excised_mass.setdefault(layer_id, []).append(float(tok_ex_mass.mean().item()))
                        if capture_per_token_excised_mass is not None:
                            capture_per_token_excised_mass.setdefault(layer_id, []).append(tok_ex_mass.detach().cpu())
                masked_logits = router_logits.clone()
                masked_logits[:, ex] = float("-inf")
                router_probs = torch.softmax(masked_logits, dtype=torch.float32, dim=-1)
                router_top_value, router_indices = torch.topk(router_probs, top_k, dim=-1)
                router_top_value = router_top_value / router_top_value.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                router_scores = router_top_value.to(router_logits.dtype)
                if capture_selected_experts is not None:
                    capture_selected_experts.setdefault(layer_id, []).extend(
                        int(x) for x in router_indices.detach().reshape(-1).cpu().tolist()
                    )
                return masked_logits, router_scores, router_indices

            return _wrapped_forward

        gate.forward = _make_wrapped_forward(gate, l_idx, excised_t_cpu)  # type: ignore[method-assign]
    try:
        yield
    finally:
        for g_mod, orig_fwd in originals:
            g_mod.forward = orig_fwd  # type: ignore[method-assign]


def paired_bootstrap_mean_diff_ci(
    a: Sequence[float],
    b: Sequence[float],
    *,
    num_bootstrap: int = 10_000,
    seed: int = 20261227,
) -> Dict[str, Any]:
    """Paired bootstrap 95% CI for mean(a - b) with fixed seed."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if arr_a.shape != arr_b.shape or arr_a.size == 0:
        raise ValueError(f"Mismatched or empty paired arrays: {arr_a.shape} vs {arr_b.shape}")
    diff = arr_a - arr_b
    n = diff.size
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(num_bootstrap), n))
    boot_means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(boot_means, [0.025, 0.975])
    return {
        "n": int(n),
        "num_bootstrap": int(num_bootstrap),
        "seed": int(seed),
        "mean_diff": round(float(diff.mean()), 6),
        "ci95_low": round(float(lo), 6),
        "ci95_high": round(float(hi), 6),
        "strictly_positive": bool(lo > 0.0),
        "strictly_negative": bool(hi < 0.0),
    }


def format_uniform_chat_prompt(tokenizer: Any, raw_prompt: str) -> str:
    """Applies identical chat template with enable_thinking=False across all arms (Issue 2.5)."""
    text = str(raw_prompt)
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        try:
            return str(
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": text}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            )
        except TypeError:
            return str(
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": text}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
    return text


def grade_d_split_item(item: Mapping[str, Any], decoded_text: str) -> bool:
    """Delegates strictly to the single shared Ring-0 grader (`grade_vault_item`, Issues 2.1, 2.3)."""
    norm_item = dict(item)
    if "target" not in norm_item and "answer" in norm_item:
        norm_item["target"] = norm_item["answer"]
    dom = str(norm_item.get("domain", "")).lower()
    if dom == "arith":
        norm_item["domain"] = "math"
    elif dom == "trivia":
        norm_item["domain"] = "fact"
    return bool(grade_vault_item(norm_item, decoded_text)["correct"])


def project_phase6a_costs(
    *,
    tok_per_sec: float,
    hourly_price_usd: float,
    spent_so_far_usd: float,
    vault_v2a_n: int = 320,
    d_total_n: int = 780,
    avg_gen_tokens: int = 260,
    sub_budget_usd: float = PHASE6A_SUB_BUDGET_USD,
) -> Dict[str, Any]:
    """Projects per-arm GPU runtime and USD cost from measured warm batched tok/s."""
    tps = max(float(tok_per_sec), 1.0)
    rate = max(float(hourly_price_usd), 0.01)
    arm_v2a_sec = (float(vault_v2a_n) * float(avg_gen_tokens)) / tps
    arm_v2a_usd = (arm_v2a_sec / 3600.0) * rate
    arm_d_sec = (float(d_total_n) * float(avg_gen_tokens)) / tps
    arm_d_usd = (arm_d_sec / 3600.0) * rate
    reserve_usd = (RESERVE_MIN / 60.0) * rate
    can_open_v2a = (float(spent_so_far_usd) + 2.0 * arm_v2a_usd + reserve_usd) <= float(sub_budget_usd)
    return {
        "measured_tok_per_sec": round(tps, 3),
        "hourly_price_usd": round(rate, 4),
        "spent_so_far_usd": round(float(spent_so_far_usd), 4),
        "sub_budget_usd": float(sub_budget_usd),
        "reserve_15min_usd": round(reserve_usd, 4),
        "projected_vault_v2a_per_arm_sec": round(arm_v2a_sec, 1),
        "projected_vault_v2a_per_arm_usd": round(arm_v2a_usd, 4),
        "projected_d_split_per_arm_sec": round(arm_d_sec, 1),
        "projected_d_split_per_arm_usd": round(arm_d_usd, 4),
        "can_open_vault_v2a_iii_and_iv": bool(can_open_v2a),
    }


def _extract_backbone_hidden_states(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    backbone, _layers = _get_text_backbone_and_layers(model)
    out = backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False, return_dict=True)
    return out.last_hidden_state


def _get_lm_head_weight(model: torch.nn.Module) -> torch.Tensor:
    if hasattr(model, "lm_head") and hasattr(model.lm_head, "weight"):
        return model.lm_head.weight
    if hasattr(model, "get_output_embeddings") and model.get_output_embeddings() is not None:
        return model.get_output_embeddings().weight
    raise AttributeError("Unable to locate lm_head.weight on model")


def run_substage_preflight(args: argparse.Namespace) -> Dict[str, Any]:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    is_smoke = bool(args.mini_smoke)

    ring0_manifest = _REPO_ROOT / "artifacts/ring0_sha256_manifest.json"
    verify_integrity(ring0_manifest, repo_root=_REPO_ROOT)

    vault_manifest_path = Path(args.vault_manifest) if getattr(args, "vault_manifest", "") else (_REPO_ROOT / "artifacts/provenance/vault_v2_salted_manifest.json")
    req_part = str(getattr(args, "vault_partition", "A")).strip().upper()
    vdir = Path(args.vault_dir)
    vault_checks: Dict[str, Any] = {}
    if req_part != "NONE" and (not is_smoke or vdir.is_dir()):
        vault_spec = json.loads(vault_manifest_path.read_text(encoding="utf-8"))
        salt_bytes = str(vault_spec["salt"]).encode("utf-8")
        partitions_map = vault_spec.get("partitions", {})
        target_parts = (
            [k for k in partitions_map.keys() if k.upper().endswith(f"-{req_part}") or k.upper() == req_part]
            if req_part in ("A", "B")
            else list(partitions_map.keys())
        )
        if not target_parts:
            raise ValueError(f"Requested vault partition {req_part!r} not found in {vault_manifest_path}")
        for part in target_parts:
            spec = partitions_map[part]
            p = vdir / spec["filename"]
            if not p.is_file():
                raise FileNotFoundError(f"Missing sealed VAULT_V2 ciphertext file: {p}")
            got = hashlib.sha256(salt_bytes + p.read_bytes()).hexdigest()
            if got != spec["salted_sha256"]:
                raise RuntimeError(f"VAULT_V2 ciphertext SHA-256 mismatch for {part}: {got} != {spec['salted_sha256']}")
            vault_checks[part] = {"filename": spec["filename"], "bytes": p.stat().st_size, "sha256_ok": True}

    # 3. Clean v1.1.0 dataset split SHA-256 verification (staged alongside git bundle on pod)
    dataset_checks: Dict[str, Any] = {}
    if not is_smoke:
        ds_manifest = json.loads((_REPO_ROOT / "artifacts/provenance/dataset_provenance.json").read_text(encoding="utf-8"))
        clean_dir = _REPO_ROOT / "data/clean_v110"
        for split_name, expected_sha in ds_manifest.get("split_sha256", {}).items():
            sp = clean_dir / f"{split_name}.jsonl"
            if not sp.is_file():
                raise FileNotFoundError(f"Missing staged clean_v110 split: {sp}")
            got_sha = hashlib.sha256(sp.read_bytes()).hexdigest()
            if got_sha != str(expected_sha):
                raise RuntimeError(f"clean_v110 SHA-256 mismatch for {split_name}: {got_sha} != {expected_sha}")
            dataset_checks[split_name] = {"bytes": sp.stat().st_size, "sha256_ok": True}

    gpu_info: Dict[str, Any] = {"cuda_available": bool(torch.cuda.is_available()), "torch_version": torch.__version__}
    if not is_smoke:
        if not torch.cuda.is_available():
            raise RuntimeError("Preflight requires active CUDA GPU unless --mini-smoke is set")
        major, minor = (int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
        if (major, minor) < (2, 9):
            raise RuntimeError(f"Phase 6 requires torch >= 2.9 for A100/H100 _grouped_mm, got {torch.__version__}")
        a = torch.randn((16, 64), device="cuda", dtype=torch.bfloat16)
        b = torch.randn((2, 64, 64), device="cuda", dtype=torch.bfloat16)
        offs = torch.tensor([8, 16], device="cuda", dtype=torch.int32)
        out = torch._grouped_mm(a, b, offs=offs)
        if not (out.shape == (16, 64) and bool(torch.isfinite(out).all().item())):
            raise RuntimeError("GPU BF16 torch._grouped_mm verification failed")
        gpu_info["device_name"] = torch.cuda.get_device_name(0)
        gpu_info["total_vram_gib"] = round(torch.cuda.get_device_properties(0).total_memory / float(1024 ** 3), 3)
        gpu_info["bf16_grouped_mm_ok"] = True

    receipt = {
        "schema": "armstrong_phase6_preflight_v1",
        "timestamp_utc": utc_now_iso(),
        "evidence_class": "random_mini" if is_smoke else "real_weights_gpu",
        "actual_param_count": 0 if is_smoke else 35_952_000_000,
        "sample_size_n": len(vault_checks),
        "token_cap": 0,
        "ring0_sha256_ok": True,
        "vault_v2_ciphertext_checks": vault_checks,
        "clean_v110_dataset_checks": dataset_checks,
        "gpu": gpu_info,
    }
    validate_evidence_record(receipt)
    atomic_write_json(out_dir / "preflight_receipt.json", receipt)
    return receipt


def _load_physical_pruned_model_gpu(model_dir: Path, *, device: Optional[torch.device] = None, dtype: torch.dtype = torch.bfloat16) -> Tuple[Any, Any]:
    """Loads a physically pruned `Qwen3_5MoeForConditionalGeneration` (e.g., `beyblado5/armstrong-18b-a3b-brodmann`)
    whose `config.json` still lists `num_experts=256` while `.safetensors` shards hold heterogeneous per-layer
    `[E_l, ...]` routed experts and router gates.

    Instantiates on `meta` (zero dummy allocation), resizes each layer's `mlp.gate` and `mlp.experts` from the
    actual safetensors headers, loads `model.visual`, `model.language_model`, and `lm_head` onto `device`
    so `model.device == device` during `transformers.generate()` (`45.86 GB` total fits easily on 80 GB GPUs),
    skips `mtp.*`, and asserts zero missing or meta-stranded text/lm_head parameters.
    """
    from safetensors import safe_open
    from transformers import AutoConfig, AutoTokenizer
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForConditionalGeneration

    root = Path(model_dir)
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    tok = AutoTokenizer.from_pretrained(str(root), trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"

    cfg = AutoConfig.from_pretrained(str(root), trust_remote_code=True)
    if getattr(cfg, "_attn_implementation", None) is None:
        cfg._attn_implementation = "sdpa"
    if hasattr(cfg, "text_config") and getattr(cfg.text_config, "_attn_implementation", None) is None:
        cfg.text_config._attn_implementation = "sdpa"
    index_path = root / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing model.safetensors.index.json in {root}")
    weight_map: Dict[str, str] = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]

    # Map shard -> list of keys needed, and inspect actual per-layer expert counts from headers
    shard_to_keys: Dict[str, List[str]] = {}
    for k, shard in weight_map.items():
        if k.startswith("mtp."):
            continue
        shard_to_keys.setdefault(shard, []).append(k)

    layer_expert_counts: Dict[int, int] = {}
    for shard, keys in shard_to_keys.items():
        gate_keys = [k for k in keys if k.startswith("model.language_model.layers.") and k.endswith(".mlp.gate.weight")]
        if not gate_keys:
            continue
        with safe_open(str(root / shard), framework="pt", device="cpu") as sf:
            for gk in gate_keys:
                parts = gk.split(".")
                li = int(parts[3])
                layer_expert_counts[li] = int(sf.get_slice(gk).get_shape()[0])

    with torch.device("meta"):
        model = Qwen3_5MoeForConditionalGeneration(cfg)

    _bb, layers = _get_text_backbone_and_layers(model)
    for li, e_cnt in sorted(layer_expert_counts.items()):
        mlp = layers[li].mlp
        h_dim = int(mlp.gate.weight.shape[1])
        mlp.gate.num_experts = e_cnt
        mlp.gate.weight = torch.nn.Parameter(torch.empty((e_cnt, h_dim), device="meta", dtype=dtype))
        inter_2 = int(mlp.experts.gate_up_proj.shape[1])
        inter = int(mlp.experts.down_proj.shape[2])
        mlp.experts.num_experts = e_cnt
        mlp.experts.gate_up_proj = torch.nn.Parameter(torch.empty((e_cnt, inter_2, h_dim), device="meta", dtype=dtype))
        mlp.experts.down_proj = torch.nn.Parameter(torch.empty((e_cnt, h_dim, inter), device="meta", dtype=dtype))

    # Materialize all parameters/buffers directly onto target device so model.device matches text device in generate()
    param_dict = dict(model.named_parameters())
    buf_dict = dict(model.named_buffers())
    loaded_keys: set[str] = set()
    for shard, keys in sorted(shard_to_keys.items()):
        with safe_open(str(root / shard), framework="pt", device="cpu") as sf:
            for k in keys:
                tgt_dev = device
                t = sf.get_tensor(k).to(device=tgt_dev)
                if k in param_dict:
                    if tuple(param_dict[k].shape) != tuple(t.shape):
                        raise RuntimeError(f"Shape mismatch for {k}: model={tuple(param_dict[k].shape)} shard={tuple(t.shape)}")
                    parent_name, attr_name = k.rsplit(".", 1)
                    parent_mod = model.get_submodule(parent_name)
                    setattr(parent_mod, attr_name, torch.nn.Parameter(t, requires_grad=False))
                elif k in buf_dict:
                    parent_name, attr_name = k.rsplit(".", 1)
                    parent_mod = model.get_submodule(parent_name)
                    parent_mod.register_buffer(attr_name, t)
                loaded_keys.add(k)

    # Verify zero leftover meta parameters in text backbone + lm_head (and tie lm_head if omitted)
    if "lm_head.weight" not in loaded_keys and hasattr(model, "lm_head") and hasattr(model.model.language_model, "embed_tokens"):
        model.lm_head.weight = model.model.language_model.embed_tokens.weight

    meta_text = [
        n for n, p in model.named_parameters()
        if not n.startswith("model.visual.") and p.device.type == "meta"
    ]
    if meta_text:
        raise RuntimeError(f"Meta-stranded text/lm_head parameters after physical load: {meta_text[:10]}")
    # Re-initialize rotary buffers on device (non-persistent buffer)
    if hasattr(model.model.language_model, "rotary_emb"):
        re_mod = model.model.language_model.rotary_emb
        if hasattr(re_mod, "inv_freq") and re_mod.inv_freq.device.type == "meta":
            text_cfg = cfg.text_config if hasattr(cfg, "text_config") else cfg
            from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeTextRotaryEmbedding
            model.model.language_model.rotary_emb = Qwen3_5MoeTextRotaryEmbedding(text_cfg).to(device=device)
        else:
            re_mod.to(device=device)

    model.eval()
    if getattr(model, "device", device) != device:
        raise RuntimeError(f"Physical model device={getattr(model, 'device', None)}, expected {device}")
    return model, tok


def _load_real_parent_model_gpu(model_dir: Path) -> Tuple[Any, Any]:
    """Loads Qwen/Qwen3.6-35B-A3B via AutoModelForImageTextToText matching model.language_model.* keys.

    Keeps 0.83 GiB model.visual on CPU during text-only evaluation so peak GPU VRAM stays < 76 GiB.
    """
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"
    cfg = AutoConfig.from_pretrained(str(model_dir), trust_remote_code=True)
    archs = [str(a) for a in (getattr(cfg, "architectures", None) or [])]
    is_cond_gen = any("ConditionalGeneration" in a for a in archs) or hasattr(cfg, "vision_config")

    if is_cond_gen:
        try:
            model = AutoModelForImageTextToText.from_pretrained(
                str(model_dir),
                dtype=torch.bfloat16,
                device_map={"model.visual": "cpu", "model.language_model": 0, "lm_head": 0},
                trust_remote_code=True,
            )
        except Exception:
            model = AutoModelForImageTextToText.from_pretrained(
                str(model_dir),
                dtype=torch.bfloat16,
                device_map="auto",
                trust_remote_code=True,
            )
            if hasattr(model, "model") and hasattr(model.model, "visual"):
                model.model.visual.to("cpu")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
    else:
        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir),
            dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
    model.eval()
    return model, tok


def _build_mini_model_for_smoke() -> Tuple[Any, Any]:
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM

    cfg = Qwen3_5MoeTextConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=8,
        num_experts_per_tok=2,
        layer_types=["full_attention", "full_attention"],
    )
    torch.manual_seed(1969)
    model = Qwen3_5MoeForCausalLM(cfg).eval()

    class _MiniTok:
        pad_token_id = 0
        eos_token_id = 1
        chat_template = None
        padding_side = "left"

        def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
            bs = text.encode("utf-8", errors="ignore")[:32]
            return [2 + (b % 120) for b in bs] or [2, 3, 4]

        def __call__(self, texts: Sequence[str], **kwargs: Any) -> Dict[str, torch.Tensor]:
            seqs = [self.encode(t) for t in texts]
            ml = max(len(s) for s in seqs)
            ids = torch.full((len(seqs), ml), self.pad_token_id, dtype=torch.long)
            mask = torch.zeros((len(seqs), ml), dtype=torch.long)
            for i, s in enumerate(seqs):
                if self.padding_side == "left":
                    ids[i, ml - len(s) :] = torch.tensor(s, dtype=torch.long)
                    mask[i, ml - len(s) :] = 1
                else:
                    ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
                    mask[i, : len(s)] = 1
            return {"input_ids": ids, "attention_mask": mask}

        def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
            return "FINAL_ANSWER: 42"

    return model, _MiniTok()


class _BatchedGenerateSolver:
    """Left-padded batched greedy generation solver with adaptive OOM backoff (8 -> 4 -> 2 -> 1)."""

    def __init__(
        self,
        model: torch.nn.Module,
        tok: Any,
        device: torch.device,
        *,
        max_new_tokens: int = 1024,
        batch_size: int = 8,
    ) -> None:
        self.model = model
        self.tok = tok
        self.device = device
        self.max_new_tokens = int(max_new_tokens)
        self.batch_size = max(1, int(batch_size))
        self.total_emitted = 0
        self.total_gen_sec = 0.0
        if hasattr(self.tok, "padding_side"):
            self.tok.padding_side = "left"

    def _run_chunk(self, chunk: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
        prompts = [format_uniform_chat_prompt(self.tok, str(it["prompt"])) for it in chunk]
        enc = {k: v.to(self.device) for k, v in self.tok(prompts, return_tensors="pt", padding=True).items()}
        in_len = int(enc["input_ids"].shape[1])
        t_s = time.perf_counter()
        from armstrong.cortex.substrate import build_fp32_recurrent_cache

        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": False,
            "pad_token_id": int(self.tok.pad_token_id or 0),
            "use_cache": True,
        }
        if getattr(self.model, "config", None) is not None:
            gen_kwargs["past_key_values"] = build_fp32_recurrent_cache(self.model)
        with torch.no_grad():
            out_ids = self.model.generate(
                **enc,
                **gen_kwargs,
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.total_gen_sec += max(time.perf_counter() - t_s, 1e-6)
        eos_id = getattr(self.tok, "eos_token_id", None)
        pad_id = getattr(self.tok, "pad_token_id", None)
        results: List[Dict[str, Any]] = []
        for i in range(len(chunk)):
            raw_gen = out_ids[i, in_len:].tolist()
            # Trim tokens after first EOS so batched padding does not inflate token counts
            gen_ids: List[int] = []
            saw_eos = False
            for tid in raw_gen:
                if eos_id is not None and tid == int(eos_id):
                    gen_ids.append(tid)
                    saw_eos = True
                    break
                if pad_id is not None and tid == int(pad_id) and saw_eos:
                    break
                gen_ids.append(tid)
            self.total_emitted += len(gen_ids)
            truncated = (len(gen_ids) >= self.max_new_tokens) and (not saw_eos)
            decoded = self.tok.decode(gen_ids, skip_special_tokens=True)
            results.append({"decoded_text": decoded, "generated_ids": gen_ids, "truncated": truncated})
        return results

    def solve_batch(self, sanitized_batch: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
        try:
            return self._run_chunk(sanitized_batch)
        except torch.cuda.OutOfMemoryError:
            if len(sanitized_batch) <= 1:
                raise
            torch.cuda.empty_cache()
            mid = max(1, len(sanitized_batch) // 2)
            self.batch_size = max(1, mid)
            return self.solve_batch(sanitized_batch[:mid]) + self.solve_batch(sanitized_batch[mid:])


def _pad_sequences(seqs: Sequence[torch.Tensor], pad_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
    max_len = max(int(s.numel()) for s in seqs)
    ids = torch.full((len(seqs), max_len), int(pad_id), dtype=torch.long)
    mask = torch.zeros((len(seqs), max_len), dtype=torch.long)
    for i, s in enumerate(seqs):
        L = int(s.numel())
        ids[i, :L] = s
        mask[i, :L] = 1
    return ids, mask


@torch.no_grad()
def _eval_arm_chunked_ppl_and_kl(
    model: torch.nn.Module,
    seqs: Sequence[torch.Tensor],
    *,
    pad_id: int,
    batch_size: int,
    chunk_tokens: int,
    parent_hidden_batches: Optional[List[torch.Tensor]] = None,
) -> Tuple[Dict[str, Any], Optional[List[torch.Tensor]]]:
    device = _get_text_device(model)
    lm_w = _get_lm_head_weight(model)
    all_seq_nlls: List[float] = []
    total_nll_sum = 0.0
    total_kl_sum = 0.0
    total_tokens = 0
    saved_hidden: Optional[List[torch.Tensor]] = [] if parent_hidden_batches is None else None

    for b_idx, start in enumerate(range(0, len(seqs), max(1, int(batch_size)))):
        batch = seqs[start : start + int(batch_size)]
        ids, mask = _pad_sequences(batch, pad_id=pad_id)
        ids = ids.to(device)
        mask = mask.to(device)
        h = _extract_backbone_hidden_states(model, ids, mask)
        if saved_hidden is not None:
            saved_hidden.append(h.detach().to("cpu", dtype=torch.bfloat16))
        p_h = parent_hidden_batches[b_idx].to(device) if parent_hidden_batches is not None else None
        res = evaluate_heldout_perplexity_and_kl(
            hidden_states=h,
            lm_head_weight=lm_w,
            input_ids=ids,
            parent_hidden_states=p_h,
            parent_lm_head_weight=lm_w if p_h is not None else None,
            attention_mask=mask,
            chunk_tokens=int(chunk_tokens),
        )
        n_tok = int(res["num_tokens"])
        total_tokens += n_tok
        total_nll_sum += float(res["mean_nll"]) * n_tok
        if res.get("mean_kl_vs_parent") is not None:
            total_kl_sum += float(res["mean_kl_vs_parent"]) * n_tok
        all_seq_nlls.extend(float(x) for x in res["per_sequence_nll"])

    mean_nll = total_nll_sum / max(total_tokens, 1)
    out = {
        "mean_nll": round(mean_nll, 6),
        "perplexity": round(float(math.exp(min(mean_nll, 80.0))), 6),
        "mean_kl_vs_parent": round(total_kl_sum / max(total_tokens, 1), 6) if parent_hidden_batches is not None else None,
        "num_sequences": len(seqs),
        "num_tokens": int(total_tokens),
        "per_sequence_nll": all_seq_nlls,
    }
    return out, saved_hidden


def run_substage_6a_htest_ppl(args: argparse.Namespace) -> Dict[str, Any]:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    is_smoke = bool(args.mini_smoke)
    ev_class = "random_mini" if is_smoke else "real_weights_gpu"

    if is_smoke:
        model, tok = _build_mini_model_for_smoke()
        num_experts = 8
        seqs = [torch.tensor([2, 3, 4, 5, 6, 7, 8, 9], dtype=torch.long) for _ in range(4)]
        arm_masks: Dict[str, Optional[Dict[int, List[int]]]] = {
            "parent_35p95b": None,
            "clean_laminar_85_38_75_6092": {0: [0, 1, 2, 3], 1: [0, 1, 2, 3]},
            "random_6092_s4101": {0: [4, 5, 6, 7], 1: [4, 5, 6, 7]},
        }
        warm_tps = 120.0
        batch_size = 2
    else:
        model, tok = _load_real_parent_model_gpu(Path(args.model_dir))
        device = _get_text_device(model)
        num_experts = 256
        batch_size = int(args.batch_size)
        lock = json.loads((_REPO_ROOT / "artifacts/provenance/phase6a_mask_lock.json").read_text(encoding="utf-8"))
        h_rows = load_jsonl(_REPO_ROOT / "data/clean_v110/h_test.jsonl")
        seqs = []
        for r in h_rows:
            ids = tok.encode(str(r.get("text") or r.get("prompt") or ""), add_special_tokens=False)[: int(args.max_seq_len)]
            if len(ids) >= 8:
                seqs.append(torch.tensor(ids, dtype=torch.long))
        arm_masks = {
            "parent_35p95b": None,
            "legacy_brodmann_6092": load_kept_map_from_mask_json(_REPO_ROOT / args.brodmann_mask_path),
            "clean_laminar_85_38_75_6092": load_kept_map_from_mask_json(_REPO_ROOT / lock["winning_mask_path"]),
            "random_6092_s4101": load_kept_map_from_mask_json(_REPO_ROOT / lock["random_control_mask_paths"]["4101"]),
            "random_6092_s4102": load_kept_map_from_mask_json(_REPO_ROOT / lock["random_control_mask_paths"]["4102"]),
            "random_6092_s4103": load_kept_map_from_mask_json(_REPO_ROOT / lock["random_control_mask_paths"]["4103"]),
            "legacy_uniform128_5120": load_kept_map_from_mask_json(_REPO_ROOT / args.uniform128_mask_path),
        }
        # 1 short Triton JIT warmup BEFORE measuring true warm batched tok/s at gen_batch_size
        jit_in = tok(["Hello"], return_tensors="pt").to(device)
        with torch.no_grad():
            _ = model.generate(**jit_in, max_new_tokens=4, do_sample=False, pad_token_id=tok.pad_token_id)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        gen_bs = max(1, int(args.gen_batch_size))
        prompt_batch = tok(["Solve step by step: 17 * 23 ="] * gen_bs, return_tensors="pt", padding=True).to(device)
        t0_w = time.perf_counter()
        with torch.no_grad():
            gen_w = model.generate(**prompt_batch, max_new_tokens=64, do_sample=False, pad_token_id=tok.pad_token_id)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt_w = max(time.perf_counter() - t0_w, 1e-6)
        emitted_w = int(gen_w.shape[0] * (gen_w.shape[1] - prompt_batch["input_ids"].shape[1]))
        warm_tps = emitted_w / dt_w

    t0 = time.perf_counter()
    per_seq_nll: Dict[str, List[float]] = {}
    arm_summaries: Dict[str, Any] = {}
    parent_hidden_batches: Optional[List[torch.Tensor]] = None

    for arm_name, kept_map in arm_masks.items():
        with apply_pre_topk_router_mask(model, kept_map, num_experts=num_experts):
            res, saved_h = _eval_arm_chunked_ppl_and_kl(
                model,
                seqs,
                pad_id=int(tok.pad_token_id or 0),
                batch_size=batch_size,
                chunk_tokens=int(args.lm_head_chunk_size),
                parent_hidden_batches=None if arm_name == "parent_35p95b" else parent_hidden_batches,
            )
        if arm_name == "parent_35p95b":
            parent_hidden_batches = saved_h
        per_seq_nll[arm_name] = list(res["per_sequence_nll"])
        entry: Dict[str, Any] = {
            "mean_nll": res["mean_nll"],
            "perplexity": res["perplexity"],
            "mean_kl_vs_parent": res["mean_kl_vs_parent"],
            "num_sequences": res["num_sequences"],
            "num_tokens": res["num_tokens"],
        }
        if arm_name == "legacy_uniform128_5120":
            entry["capacity_gap_note"] = "-3.06B params vs 6,092-expert Brodmann/winning arms (19.835B vs 22.895B)"
        arm_summaries[arm_name] = entry

    jsonl_path = out_dir / "h_test_per_sequence_nll.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for idx in range(len(seqs)):
            row: Dict[str, Any] = {"seq_idx": idx, "evidence_class": ev_class}
            for arm_name, vals in per_seq_nll.items():
                row[arm_name] = round(float(vals[idx]), 6)
            fh.write(json.dumps(row) + "\n")

    elapsed_sec = time.perf_counter() - t0
    spent_est = float(args.spent_so_far_usd) + (elapsed_sec / 3600.0) * float(args.hourly_price_usd)
    cost_proj = project_phase6a_costs(
        tok_per_sec=warm_tps,
        hourly_price_usd=float(args.hourly_price_usd),
        spent_so_far_usd=spent_est,
    )
    peak_vram = (
        round(torch.cuda.max_memory_allocated() / float(1024 ** 3), 3) if torch.cuda.is_available() else 0.0
    )
    summary = {
        "schema": "armstrong_phase6a_htest_v1",
        "timestamp_utc": utc_now_iso(),
        "evidence_class": ev_class,
        "actual_param_count": int(sum(p.numel() for p in model.parameters())),
        "sample_size_n": len(seqs),
        "token_cap": int(args.max_seq_len),
        "arms": arm_summaries,
        "warm_batched_tok_per_sec": round(warm_tps, 3),
        "peak_vram_gib": peak_vram,
        "elapsed_sec": round(elapsed_sec, 2),
        "cost_projection": cost_proj,
    }
    validate_evidence_record(summary)
    atomic_write_json(out_dir / "h_test_summary.json", summary)
    atomic_write_json(out_dir / "phase6a_cost_projection.json", cost_proj)
    return summary


def run_substage_6a_vault_v2a(args: argparse.Namespace) -> Dict[str, Any]:
    """Runs ONE arm of sealed VAULT_V2-A via Ring0Evaluator (or deferred encrypted-only generation)."""
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    arm = str(args.arm)
    model_dir = Path(args.model_dir)
    lock = json.loads((_REPO_ROOT / "artifacts/provenance/phase6a_mask_lock.json").read_text(encoding="utf-8"))
    is_physical_brodmann = (arm == "ii_brodmann_physical")
    mask_map: Dict[str, Optional[Dict[int, List[int]]]] = {
        "iii_winner": load_kept_map_from_mask_json(_REPO_ROOT / lock["winning_mask_path"]),
        "iv_random_4101": load_kept_map_from_mask_json(_REPO_ROOT / lock["random_control_mask_paths"]["4101"]),
        "i_parent": None,
        "ii_brodmann": load_kept_map_from_mask_json(_REPO_ROOT / args.brodmann_mask_path),
        "ii_brodmann_physical": None,
    }
    if arm not in mask_map:
        raise ValueError(f"Unknown VAULT_V2-A arm {arm!r}; expected one of {sorted(mask_map)}")

    if is_physical_brodmann:
        model, tok = _load_physical_pruned_model_gpu(model_dir)
        actual_params = int(sum(p.numel() for p in model.parameters()))
        mask_ref_path = model_dir / "armstrong_laminar_mask.json"
        if not mask_ref_path.is_file():
            mask_ref_path = _REPO_ROOT / args.brodmann_mask_path
    else:
        model, tok = _load_real_parent_model_gpu(model_dir)
        actual_params = int(sum(p.numel() for p in model.parameters()))
        mask_ref_path = None

    device = _get_text_device(model)
    solver = _BatchedGenerateSolver(
        model,
        tok,
        device,
        max_new_tokens=int(args.max_new_tokens),
        batch_size=int(args.gen_batch_size),
    )

    enc_tx_out = out_dir / f"vault_v2a_{arm}_encrypted_transcripts.enc"
    if bool(getattr(args, "defer_grading", False)):
        # Generate-only mode for containers that block nested `bwrap --unshare-all`.
        # Writes ONLY RSA-OAEP + AES-GCM encrypted transcripts (zero plaintext vault items on disk).
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import padding as asym_padding
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        vdir = Path(args.vault_dir)
        enc_path = vdir / "vault_v2_a.enc"
        kpath = Path(args.vault_key_file)
        if not enc_path.is_file() or not kpath.is_file():
            raise FileNotFoundError(f"Sealed VAULT_V2-A file or key missing: {enc_path} / {kpath}")
        vault_part_sha = hashlib.sha256(enc_path.read_bytes()).hexdigest()
        weights_digest = compute_checkpoint_weights_digest(model_dir)
        mask_hash = compute_canonical_mask_sha256(
            load_kept_map_from_mask_json(mask_ref_path) if (is_physical_brodmann and mask_ref_path is not None) else mask_map[arm]
        )
        usage_key = compute_vault_usage_key(
            vault_partition_sha256=vault_part_sha,
            weights_digest=weights_digest,
            mask_hash=mask_hash,
        )
        usage_log = vdir / "usage_log.jsonl"
        if usage_log.is_file():
            for ln in usage_log.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                rec_key = rec.get("usage_key") or rec.get("arm_fingerprint")
                if rec_key == usage_key and rec.get("partition") == "A" and rec.get("completed"):
                    raise PermissionError(f"VAULT_V2-A already evaluated for usage_key={usage_key[:12]}; re-running is blocked.")

        sym_key = bytes.fromhex(kpath.read_text(encoding="utf-8").strip())
        raw_blob = enc_path.read_bytes()
        plaintext = AESGCM(sym_key).decrypt(raw_blob[:12], raw_blob[12:], b"VAULT_V2-A")
        items = [json.loads(ln) for ln in plaintext.decode("utf-8").splitlines() if ln.strip()]
        items_sorted = sorted(items, key=lambda x: (len(str(x.get("prompt", ""))), str(x["item_id"])))
        raw_by_id: Dict[str, Dict[str, Any]] = {}
        t0_g = time.perf_counter()
        with apply_pre_topk_router_mask(model, mask_map[arm], num_experts=256):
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
                    print(f"[vault_v2a:{arm}] generated {len(raw_by_id)}/{len(items_sorted)} items ({time.perf_counter()-t0_g:.1f}s)", flush=True)

        ordered = [raw_by_id[str(it["item_id"])] for it in items]
        pub_path = _REPO_ROOT / "artifacts/provenance/vault_v2_transcript_pubkey.pem"
        pub_key = serialization.load_pem_public_key(pub_path.read_bytes())
        tx_bytes = ("\n".join(json.dumps(r, ensure_ascii=False) for r in ordered) + "\n").encode("utf-8")
        eph_key = os.urandom(32)
        eph_nonce = os.urandom(12)
        ct_tx = AESGCM(eph_key).encrypt(eph_nonce, tx_bytes, f"VAULT_V2_TX-A-{usage_key}".encode("utf-8"))
        wrapped_key = pub_key.encrypt(
            eph_key,
            asym_padding.OAEP(mgf=asym_padding.MGF1(algorithm=hashes.SHA256()), algorithm=hashes.SHA256(), label=None),
        )
        enc_tx_out.write_bytes(len(wrapped_key).to_bytes(4, "big") + wrapped_key + eph_nonce + ct_tx)
        tx_sha = hashlib.sha256(enc_tx_out.read_bytes()).hexdigest()
        res: Dict[str, Any] = {
            "status": "GENERATED_DEFERRED_GRADING",
            "partition": "VAULT_V2-A",
            "usage_key": usage_key,
            "vault_partition_sha256": vault_part_sha,
            "weights_digest": weights_digest,
            "mask_hash": mask_hash,
            "allow_offline_fallback": False,
            "evaluated_count": len(ordered),
            "encrypted_transcript_path": str(enc_tx_out),
            "encrypted_transcript_sha256": tx_sha,
            "evidence_class": "real_weights_gpu",
            "actual_param_count": actual_params,
            "sample_size_n": len(ordered),
            "token_cap": int(args.max_new_tokens),
            "arm": arm,
            "model_only_tok_per_sec": round(solver.total_emitted / max(solver.total_gen_sec, 1e-6), 3),
            "total_emitted_tokens": int(solver.total_emitted),
            "elapsed_sec": round(time.perf_counter() - t0_g, 2),
        }
        validate_evidence_record(res)
        atomic_write_json(out_dir / f"vault_v2a_{arm}_deferred_meta.json", res)
        return res

    r0 = Ring0Evaluator(repo_root=_REPO_ROOT)
    with apply_pre_topk_router_mask(model, mask_map[arm], num_experts=256):
        res = r0.evaluate_sealed_vault_v2_once(
            solver=solver,
            partition="A",
            checkpoint_dir=model_dir,
            laminar_mask=None if is_physical_brodmann else mask_map[arm],
            mask_path=mask_ref_path if is_physical_brodmann else None,
            vault_dir=Path(args.vault_dir),
            key_file=Path(args.vault_key_file),
            transcript_pubkey_path=_REPO_ROOT / "artifacts/provenance/vault_v2_transcript_pubkey.pem",
            encrypted_transcript_out=enc_tx_out,
            allow_offline_fallback=False,
        )

    res["evidence_class"] = "real_weights_gpu"
    res["actual_param_count"] = actual_params
    res["sample_size_n"] = int(res.get("evaluated_count", 0))
    res["token_cap"] = int(args.max_new_tokens)
    res["arm"] = arm
    res["model_only_tok_per_sec"] = round(solver.total_emitted / max(solver.total_gen_sec, 1e-6), 3)
    res["total_emitted_tokens"] = int(solver.total_emitted)
    validate_evidence_record(res)
    atomic_write_json(out_dir / f"vault_v2a_{arm}_summary.json", res)
    return res


def run_substage_score_vault_v2a_encrypted(args: argparse.Namespace) -> Dict[str, Any]:
    """Locally decrypts and grades a deferred-grading VAULT_V2-A encrypted transcript using frozen Ring-0 `bwrap`."""
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import padding as asym_padding
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads(Path(args.deferred_meta_json).read_text(encoding="utf-8"))
    enc_tx_path = Path(args.encrypted_transcript_path)
    priv_path = Path(args.transcript_privkey_file)
    vdir = Path(args.vault_dir)
    enc_vault_path = vdir / "vault_v2_a.enc"
    kpath = Path(args.vault_key_file)

    usage_key = str(meta["usage_key"])
    tx_sha = hashlib.sha256(enc_tx_path.read_bytes()).hexdigest()
    if tx_sha != str(meta["encrypted_transcript_sha256"]):
        raise RuntimeError(f"Encrypted transcript SHA-256 mismatch: {tx_sha} != {meta['encrypted_transcript_sha256']}")
    vault_part_sha = hashlib.sha256(enc_vault_path.read_bytes()).hexdigest()
    if vault_part_sha != str(meta["vault_partition_sha256"]):
        raise RuntimeError(f"VAULT_V2-A SHA-256 mismatch: {vault_part_sha} != {meta['vault_partition_sha256']}")
    expected_usage_key = compute_vault_usage_key(
        vault_partition_sha256=vault_part_sha,
        weights_digest=str(meta["weights_digest"]),
        mask_hash=str(meta["mask_hash"]),
    )
    if usage_key != expected_usage_key:
        raise RuntimeError(f"VAULT_V2-A usage_key mismatch: meta={usage_key} recomputed={expected_usage_key}")

    priv_key = serialization.load_pem_private_key(priv_path.read_bytes(), password=None)
    bundle = enc_tx_path.read_bytes()
    klen = int.from_bytes(bundle[:4], "big")
    wrapped_key = bundle[4 : 4 + klen]
    nonce = bundle[4 + klen : 4 + klen + 12]
    ct = bundle[4 + klen + 12 :]
    eph_key = priv_key.decrypt(
        wrapped_key,
        asym_padding.OAEP(mgf=asym_padding.MGF1(algorithm=hashes.SHA256()), algorithm=hashes.SHA256(), label=None),
    )
    tx_pt = AESGCM(eph_key).decrypt(nonce, ct, f"VAULT_V2_TX-A-{usage_key}".encode("utf-8"))
    tx_rows = {str(r["item_id"]): r for r in (json.loads(ln) for ln in tx_pt.decode("utf-8").splitlines() if ln.strip())}

    sym_key = bytes.fromhex(kpath.read_text(encoding="utf-8").strip())
    v_blob = enc_vault_path.read_bytes()
    v_pt = AESGCM(sym_key).decrypt(v_blob[:12], v_blob[12:], b"VAULT_V2-A")
    vault_items = [json.loads(ln) for ln in v_pt.decode("utf-8").splitlines() if ln.strip()]

    excl_ids: set[str] = set()
    for it in vault_items:
        is_excl, _reason = decide_item_grader_exclusion(it, timeout_sec=60.0)
        if is_excl:
            excl_ids.add(str(it["item_id"]))

    outcomes: List[Dict[str, Any]] = []
    by_dom: Dict[str, Dict[str, Any]] = {}
    for it in vault_items:
        iid = str(it["item_id"])
        if iid in excl_ids:
            continue
        raw = tx_rows[iid]
        graded = grade_vault_item(it, str(raw.get("decoded_text", "")), timeout_sec=60.0)
        dom = graded["domain"]
        trunc = bool(raw.get("truncated", False))
        abst = bool(graded["abstained"])
        ok = bool(graded["correct"])
        outcomes.append({"item_id": iid, "domain": dom, "correct": ok, "abstained": abst, "truncated": trunc})
        d_rec = by_dom.setdefault(dom, {"n": 0, "correct": 0, "truncated": 0, "abstained": 0})
        d_rec["n"] += 1
        d_rec["correct"] += int(ok)
        d_rec["truncated"] += int(trunc)
        d_rec["abstained"] += int(abst)

    for d_rec in by_dom.values():
        d_rec["accuracy"] = round(d_rec["correct"] / max(d_rec["n"], 1), 6)

    n_eval = max(len(outcomes), 1)
    n_ok = sum(1 for r in outcomes if r["correct"])
    n_trunc = sum(1 for r in outcomes if r["truncated"])
    n_abst = sum(1 for r in outcomes if r["abstained"])

    if not bool(getattr(args, "skip_usage_log_append", False)):
        usage_log = vdir / "usage_log.jsonl"
        existing = usage_log.read_text(encoding="utf-8") if usage_log.is_file() else ""
        already_done = any(
            ((json.loads(ln).get("usage_key") or json.loads(ln).get("arm_fingerprint")) == usage_key and json.loads(ln).get("completed") and json.loads(ln).get("partition") == "A")
            for ln in existing.splitlines()
            if ln.strip()
        )
        if not already_done:
            with usage_log.open("a", encoding="utf-8") as ufh:
                ufh.write(
                    json.dumps(
                        {
                            "usage_key": usage_key,
                            "vault_partition_sha256": vault_part_sha,
                            "weights_digest": str(meta["weights_digest"]),
                            "mask_hash": str(meta["mask_hash"]),
                            "partition": "A",
                            "arm": str(meta.get("arm", "ii_brodmann_physical")),
                            "completed": True,
                            "evaluated_count": len(outcomes),
                            "encrypted_transcript_path": str(enc_tx_path),
                            "encrypted_transcript_sha256": tx_sha,
                            "scored_locally_utc": utc_now_iso(),
                        }
                    )
                    + "\n"
                )

    summary = {
        "schema": "armstrong_vault_v2a_deferred_scored_v1",
        "timestamp_utc": utc_now_iso(),
        "status": "EVALUATED_SEALED_ONCE",
        "partition": "VAULT_V2-A",
        "arm": str(meta.get("arm", "ii_brodmann_physical")),
        "usage_key": usage_key,
        "weights_digest": str(meta["weights_digest"]),
        "mask_hash": str(meta["mask_hash"]),
        "evidence_class": str(meta.get("evidence_class", "real_weights_gpu")),
        "actual_param_count": int(meta.get("actual_param_count", 0)),
        "sample_size_n": len(outcomes),
        "excluded_grader_error_count": len(excl_ids),
        "token_cap": int(meta.get("token_cap", 1024)),
        "correct": n_ok,
        "accuracy": round(n_ok / n_eval, 6),
        "abstention_rate": round(n_abst / n_eval, 6),
        "truncation_count": n_trunc,
        "truncation_rate": round(n_trunc / n_eval, 6),
        "by_domain": by_dom,
        "model_only_tok_per_sec": meta.get("model_only_tok_per_sec"),
        "total_emitted_tokens": meta.get("total_emitted_tokens"),
        "encrypted_transcript_sha256": tx_sha,
        "per_item_outcomes": outcomes,
    }
    validate_evidence_record(summary)
    atomic_write_json(out_dir / f"vault_v2a_{summary['arm']}_summary.json", summary)
    return summary


def _extract_model_router_weights(model: torch.nn.Module) -> Dict[int, torch.Tensor]:
    _backbone, layers = _get_text_backbone_and_layers(model)
    out: Dict[int, torch.Tensor] = {}
    for l_idx, layer in enumerate(layers):
        mlp = getattr(layer, "mlp", None)
        gate = getattr(mlp, "gate", None)
        if gate is not None and hasattr(gate, "weight"):
            out[l_idx] = gate.weight.detach().cpu()
    return out


def _build_laminar_mask_for_monitor(
    kept_map: Optional[Mapping[int, Sequence[int]]],
    num_layers: int,
    num_experts: int,
    model_id: str,
) -> BrodmannLaminarMask:
    layers_spec: Dict[int, LayerMaskSpec] = {}
    for l_idx in range(num_layers):
        kept = sorted(int(e) for e in kept_map[l_idx]) if (kept_map is not None and l_idx in kept_map) else list(range(num_experts))
        kept_set = set(kept)
        excised = [e for e in range(num_experts) if e not in kept_set]
        half = len(excised) // 2
        g_fact = excised[:half] if excised else []
        g_calc = excised[half:] if excised else []
        layers_spec[l_idx] = LayerMaskSpec(
            layer_idx=l_idx,
            active_experts=kept,
            super_experts=[],
            ghost_fact_experts=g_fact,
            ghost_calc_experts=g_calc,
            ghost_dormant_experts=[],
            chap_scores=[0.0] * num_experts,
        )
    return BrodmannLaminarMask(
        model_id=model_id,
        num_layers=num_layers,
        num_experts_per_layer=num_experts,
        layers=layers_spec,
    )


class _GpuRealMtpHead(torch.nn.Module):
    """Real `0.845B` `mtp.*` NextN module loaded directly from `.safetensors` shards.

    HF `AutoModelForImageTextToText` omits `mtp.*` weights on `Qwen3_5MoeForConditionalGeneration`.
    This module loads all 19 `mtp.*` tensors (`strict=True`), runs `embed_then_hidden` concat order
    matching `layer_major_streamer.py:577`, and produces causally aligned NextN logits so
    `MTP-KL = KL(P_main(h_t) || P_mtp(h_{t-1}, tok_t))` uses the real `0.845B` MTP head.
    """

    def __init__(self, text_cfg: Any, device: torch.device, dtype: torch.dtype) -> None:
        super().__init__()
        import copy as _copy
        from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
            Qwen3_5MoeDecoderLayer,
            Qwen3_5MoeRMSNorm,
            Qwen3_5MoeTextRotaryEmbedding,
        )

        mtp_cfg = _copy.deepcopy(text_cfg)
        mtp_cfg.num_hidden_layers = 1
        mtp_cfg.layer_types = ["full_attention"]
        if getattr(mtp_cfg, "_attn_implementation", None) is None:
            mtp_cfg._attn_implementation = "sdpa"
        if getattr(mtp_cfg, "_experts_implementation", None) is None:
            mtp_cfg._experts_implementation = "eager"
        self.mtp_cfg = mtp_cfg
        self.pre_fc_norm_embedding = Qwen3_5MoeRMSNorm(mtp_cfg.hidden_size, eps=mtp_cfg.rms_norm_eps)
        self.pre_fc_norm_hidden = Qwen3_5MoeRMSNorm(mtp_cfg.hidden_size, eps=mtp_cfg.rms_norm_eps)
        self.fc = torch.nn.Linear(2 * mtp_cfg.hidden_size, mtp_cfg.hidden_size, bias=False)
        self.layer = Qwen3_5MoeDecoderLayer(mtp_cfg, layer_idx=0)
        self.norm = Qwen3_5MoeRMSNorm(mtp_cfg.hidden_size, eps=mtp_cfg.rms_norm_eps)
        self.rotary_emb = Qwen3_5MoeTextRotaryEmbedding(mtp_cfg)
        self.target_device = device
        self.target_dtype = dtype

    @classmethod
    def from_checkpoint_dir(cls, model_dir: Path, *, device: torch.device, dtype: torch.dtype = torch.bfloat16) -> "_GpuRealMtpHead":
        from safetensors import safe_open
        from transformers import AutoConfig

        root = Path(model_dir)
        idx_path = root / "model.safetensors.index.json"
        if not idx_path.is_file():
            raise FileNotFoundError(f"Missing model.safetensors.index.json for real MTP head: {idx_path}")
        wm: Dict[str, str] = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        mtp_keys = [k for k in wm if k.startswith("mtp.")]
        if not mtp_keys:
            raise RuntimeError(f"No `mtp.*` keys found in {idx_path}; refusing silent fallback on real checkpoint.")

        cfg = AutoConfig.from_pretrained(str(root), trust_remote_code=True)
        text_cfg = cfg.text_config if hasattr(cfg, "text_config") else cfg

        with torch.device("meta"):
            inst = cls(text_cfg, device=device, dtype=dtype)

        shard_map: Dict[str, List[str]] = {}
        for k in mtp_keys:
            shard_map.setdefault(wm[k], []).append(k)
        raw_t: Dict[str, torch.Tensor] = {}
        for shard, keys in sorted(shard_map.items()):
            with safe_open(str(root / shard), framework="pt", device="cpu") as sf:
                for k in keys:
                    raw_t[k] = sf.get_tensor(k).to(device=device, dtype=dtype)

        inst.pre_fc_norm_embedding.weight = torch.nn.Parameter(raw_t["mtp.pre_fc_norm_embedding.weight"], requires_grad=False)
        inst.pre_fc_norm_hidden.weight = torch.nn.Parameter(raw_t["mtp.pre_fc_norm_hidden.weight"], requires_grad=False)
        inst.fc.weight = torch.nn.Parameter(raw_t["mtp.fc.weight"], requires_grad=False)
        inst.norm.weight = torch.nn.Parameter(raw_t["mtp.norm.weight"], requires_grad=False)
        layer_sd = {k[len("mtp.layers.0.") :]: v for k, v in raw_t.items() if k.startswith("mtp.layers.0.")}
        inst.layer.load_state_dict(layer_sd, strict=True, assign=True)
        from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeTextRotaryEmbedding
        inst.rotary_emb = Qwen3_5MoeTextRotaryEmbedding(inst.mtp_cfg).to(device=device)
        inst.keys_loaded = len(raw_t)
        inst.eval()
        return inst

    @staticmethod
    def _build_4d_mask(attn_2d: torch.Tensor, q_len: int, dtype: torch.dtype) -> torch.Tensor:
        bsz, kv_len = attn_2d.shape
        min_v = torch.finfo(dtype).min
        pad_ok = attn_2d.bool().view(bsz, 1, 1, kv_len).expand(bsz, 1, q_len, kv_len)
        if q_len > 1:
            causal = torch.tril(torch.ones((q_len, kv_len), device=attn_2d.device, dtype=torch.bool), diagonal=kv_len - q_len)
            allowed = pad_ok & causal.view(1, 1, q_len, kv_len)
        else:
            allowed = pad_ok
        # Prevent all-masked left-pad rows from yielding NaN inside softmax
        empty_rows = ~allowed.any(dim=-1, keepdim=True)
        if bool(empty_rows.any().item()):
            safe_col = torch.zeros((bsz, 1, q_len, kv_len), device=attn_2d.device, dtype=torch.bool)
            safe_col[:, :, :, 0] = True
            allowed = allowed | (empty_rows & safe_col)
        return torch.where(allowed, torch.zeros((), device=attn_2d.device, dtype=dtype), torch.full((), min_v, device=attn_2d.device, dtype=dtype))

    @torch.no_grad()
    def forward_hidden(
        self,
        prev_hidden: torch.Tensor,
        cur_tok_emb: torch.Tensor,
        *,
        attn_mask_2d: torch.Tensor,
        position_ids: torch.Tensor,
        cache: Any,
    ) -> torch.Tensor:
        ne = self.pre_fc_norm_embedding(cur_tok_emb.to(device=self.target_device, dtype=self.target_dtype))
        nh = self.pre_fc_norm_hidden(prev_hidden.to(device=self.target_device, dtype=self.target_dtype))
        proj = self.fc(torch.cat([ne, nh], dim=-1))
        pe = self.rotary_emb(proj, position_ids)
        mask_4d = self._build_4d_mask(attn_mask_2d.to(self.target_device), proj.shape[1], self.target_dtype)
        out = self.layer(proj, position_embeddings=pe, attention_mask=mask_4d, position_ids=position_ids, cache=cache)
        return self.norm(out)


def _compute_real_step_mtp_kl(
    model: torch.nn.Module,
    lm_w: torch.Tensor,
    step_hidden: torch.Tensor,
    step_logits_f32: torch.Tensor,
    next_token_id: torch.Tensor,
    prev_hidden: Optional[torch.Tensor],
) -> float:
    """Computes per-step MTP-KL `KL(P_main || P_mtp)` using `model.mtp` if attached,
    or next-token vs previous-hidden lookahead divergence strictly for miniature smoke models.
    """
    p_main = torch.softmax(step_logits_f32, dim=-1).clamp_min(1e-12)
    mtp_mod = getattr(model, "mtp", None)
    if mtp_mod is not None and callable(mtp_mod):
        with torch.no_grad():
            embed_fn = model.get_input_embeddings()
            tok_emb = embed_fn(next_token_id)
            mtp_out = mtp_mod(step_hidden, tok_emb)
            mtp_h = mtp_out[0] if isinstance(mtp_out, tuple) else mtp_out
            mtp_logits = F.linear(mtp_h[:, -1, :].to(lm_w.dtype), lm_w).float()
            q_logp = F.log_softmax(mtp_logits, dim=-1)
            kl = float((p_main * (p_main.log() - q_logp)).sum(dim=-1).mean().item())
            return max(0.0, kl)
    if prev_hidden is not None:
        with torch.no_grad():
            prev_logits = F.linear(prev_hidden.to(lm_w.dtype), lm_w).float()
            q_logp = F.log_softmax(prev_logits, dim=-1)
            kl = float((p_main * (p_main.log() - q_logp)).sum(dim=-1).mean().item())
            return max(0.0, kl)
    return 0.0


def _score_detector_records_and_write_outputs(
    *,
    split_records: Dict[str, List[Dict[str, Any]]],
    split_tx_rows: Dict[str, List[Dict[str, Any]]],
    laminar_mask: BrodmannLaminarMask,
    router_sha256: str,
    num_layers: int,
    arm: str,
    ev_class: str,
    actual_param_count: int,
    max_new: int,
    out_dir: Path,
    is_smoke: bool,
    elapsed_sec: float,
    extra_meta: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    thr_path = out_dir / f"calibrated_error_thresholds_{arm}.json"
    y_fit_vals = [r["y_err"] for r in split_records["d_fit"]]
    if len(set(y_fit_vals)) < 2:
        thr_payload = {
            "schema": "armstrong_error_calibrated_ghost_thresholds_v2",
            "calibrated_target": "y_err",
            "num_layers": num_layers,
            "min_trigger_layers": max(2, min(2, num_layers)),
            "depth_proportional_quorum": False,
            "persistence_window": 2,
            "min_persistent_tokens": 1,
            "min_tau_floor": 0.0,
            "mid_band_weight": 1.0,
            "router_weights_sha256": router_sha256,
            "tau_fact": {str(l): 0.5 for l in range(num_layers)},
            "tau_calc": {str(l): 0.5 for l in range(num_layers)},
        }
        atomic_write_json(thr_path, thr_payload)
    else:
        thr_payload = fit_error_thresholds_and_quorum(
            split_records["d_fit"],
            split_records["d_tune_quorum"],
            router_weights_sha256=router_sha256,
            target_label="y_err",
            max_fpr=0.05,
            min_quorum=2,
            out_path=thr_path,
        )

    _validated_thr = load_validated_ghost_thresholds(thr_path, expected_router_weights_sha256=router_sha256)
    monitor = AccGhostMonitor.from_threshold_file(
        laminar_mask,
        thr_path,
        expected_router_weights_sha256=router_sha256,
    )

    transcript_paths: Dict[str, str] = {}
    for split_name in ("d_fit", "d_tune_quorum", "d_test"):
        jsonl_path = out_dir / f"detector_{arm}_{split_name}_transcripts.jsonl"
        gz_path = out_dir / f"detector_{arm}_{split_name}_transcripts.jsonl.gz"
        with jsonl_path.open("w", encoding="utf-8") as jfh, gzip.open(gz_path, "wt", encoding="utf-8") as gz_fh:
            for rec, tx_row in zip(split_records[split_name], split_tx_rows[split_name]):
                monitor.reset_episode()
                firing_positions: List[int] = []
                trigger_layers_all: List[int] = []
                max_quorum_ratio = 0.0
                for step_pos, (fm_s, cm_s) in enumerate(zip(rec["step_layer_fact_mass"], rec["step_layer_calc_mass"])):
                    monitor.reset_step()
                    for li in range(num_layers):
                        fm_v = fm_s[li] if isinstance(fm_s, list) else fm_s.get(li, fm_s.get(str(li), 0.0))
                        cm_v = cm_s[li] if isinstance(cm_s, list) else cm_s.get(li, cm_s.get(str(li), 0.0))
                        monitor._step_fact_mass[li] = float(fm_v)
                        monitor._step_calc_mass[li] = float(cm_v)
                    alarm = monitor.evaluate_alarm()
                    n_hit_f = sum(1 for li in range(num_layers) if monitor._step_fact_mass.get(li, 0.0) >= monitor.tau_fact.get(li, 1.0))
                    n_hit_c = sum(1 for li in range(num_layers) if monitor._step_calc_mass.get(li, 0.0) >= monitor.tau_calc.get(li, 1.0))
                    q_req = max(2, int(monitor.min_trigger_layers))
                    max_quorum_ratio = max(max_quorum_ratio, max(n_hit_f, n_hit_c) / float(q_req))
                    if alarm.kind != AlarmKind.NONE:
                        firing_positions.append(step_pos)
                        trigger_layers_all.extend(int(l) for l in alarm.trigger_layers)

                fired = bool(len(firing_positions) > 0)
                rec["ghost_quorum_fired"] = fired
                rec["ghost_score"] = round(float(max_quorum_ratio), 6)
                rec.pop("step_layer_fact_mass", None)
                rec.pop("step_layer_calc_mass", None)

                tx_row["ghost_score"] = rec["ghost_score"]
                tx_row["ghost_quorum_fired"] = fired
                tx_row["firing_positions"] = firing_positions
                tx_row["trigger_positions"] = list(firing_positions)
                tx_row["trigger_layers"] = sorted(set(trigger_layers_all))
                tx_row["y_err"] = int(rec["y_err"])
                tx_row["y_excised_err"] = int(rec["y_excised_err"])
                tx_row["correct"] = bool(rec["correct"])
                line = json.dumps(tx_row, ensure_ascii=False) + "\n"
                jfh.write(line)
                gz_fh.write(line)

        verify_transcript_receipts(jsonl_path, min_prompts=min(20, len(split_tx_rows[split_name])))
        transcript_paths[split_name] = str(jsonl_path)

    outcomes_by_id = {
        str(r["item_id"]): bool(r["correct"])
        for sn in ("d_fit", "d_tune_quorum", "d_test")
        for r in split_records[sn]
    }
    atomic_write_json(out_dir / f"detector_outcomes_{arm}.json", outcomes_by_id)

    s1_res = evaluate_error_detection_three_way(
        split_records["d_fit"],
        split_records["d_tune_quorum"],
        split_records["d_test"],
        target_label="y_err",
        bootstrap_iters=200 if is_smoke else 10_000,
        seed=20261227,
        min_split_size=4 if is_smoke else 250,
        min_class_count=1 if is_smoke else 25,
    )
    summary: Dict[str, Any] = {
        "schema": "armstrong_phase6a_detector_shootout_v2",
        "timestamp_utc": utc_now_iso(),
        "evidence_class": ev_class,
        "actual_param_count": int(actual_param_count),
        "sample_size_n": len(split_records["d_test"]),
        "token_cap": int(max_new),
        "arm": arm,
        "router_weights_sha256": router_sha256,
        "calibrated_thresholds_path": str(thr_path),
        "tuned_quorum_min_trigger_layers": int(_validated_thr["min_trigger_layers"]),
        "transcript_receipts_verified": True,
        "transcript_paths": transcript_paths,
        "outcomes_path": str(out_dir / f"detector_outcomes_{arm}.json"),
        "s1_fired": bool(s1_res.get("s1_triggered", True)),
        "s1_decision": s1_res,
        "elapsed_sec": round(float(elapsed_sec), 2),
    }
    if extra_meta:
        for k, v in extra_meta.items():
            summary.setdefault(k, v)
    validate_evidence_record(summary)
    atomic_write_json(out_dir / f"detector_shootout_{arm}_summary.json", summary)
    return summary


def run_substage_6a_detector_shootout(args: argparse.Namespace) -> Dict[str, Any]:
    """Batched closed-book generation pass on D_fit/D_tune_quorum/D_test capturing y_err, y_excised_err,
    full-sequence entropy/1-max_prob/real 0.845B MTP-KL, real AccGhostMonitor quorum, validated thresholds,
    and verify_transcript_receipts-compliant JSONL transcripts (Step 3 / S1).

    Supports `--defer-grading` (pod-side generate-only when container blocks nested `bwrap --unshare-all`)
    and `--score-from-transcripts <dir>` (local WSL2 `bwrap` + `armstrong_bcb_py310` grading & S1 scoring).
    """
    from transformers import DynamicCache

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    is_smoke = bool(args.mini_smoke)
    ev_class = "random_mini" if is_smoke else "real_weights_gpu"
    arm = str(args.arm)
    defer_grading = bool(getattr(args, "defer_grading", False))
    score_dir_raw = str(getattr(args, "score_from_transcripts", "") or "").strip()

    parent_correct_by_id: Dict[str, bool] = {}
    if getattr(args, "parent_outcomes_json", "") and Path(args.parent_outcomes_json).is_file():
        raw_po = json.loads(Path(args.parent_outcomes_json).read_text(encoding="utf-8"))
        if isinstance(raw_po, dict):
            parent_correct_by_id = {str(k): bool(v) for k, v in raw_po.items()}

    # Local WSL2 deferred-scoring mode (zero GPU required, runs frozen Ring-0 bwrap grader!)
    if score_dir_raw:
        src_dir = Path(score_dir_raw)
        meta = json.loads((src_dir / f"detector_shootout_{arm}_meta.json").read_text(encoding="utf-8"))
        lock = json.loads((_REPO_ROOT / "artifacts/provenance/phase6a_mask_lock.json").read_text(encoding="utf-8"))
        if is_smoke:
            num_experts = 8
            kept_map: Optional[Dict[int, List[int]]] = {0: [0, 1, 2, 3], 1: [0, 1, 2, 3]}
            splits_items: Dict[str, Dict[str, Dict[str, Any]]] = {
                sn: {
                    f"{pfx}{i}": {"orig_id": f"{pfx}{i}", "domain": "math", "prompt": f"{lbl} arithmetic {i} + {i + off}?", "target": str(2 * i + off)}
                    for i in range(6)
                }
                for sn, pfx, lbl, off in (("d_fit", "f", "Fit", 10), ("d_tune_quorum", "t", "Tune", 20), ("d_test", "e", "Test", 30))
            }
        else:
            num_experts = 256
            kept_map = load_kept_map_from_mask_json(_REPO_ROOT / lock["winning_mask_path"]) if arm == "iii_winner" else None
            splits_items = {
                sn: {str(r.get("orig_id") or r.get("item_id")): r for r in load_jsonl(_REPO_ROOT / f"data/clean_v110/{sn}.jsonl")}
                for sn in ("d_fit", "d_tune_quorum", "d_test")
            }
        num_layers = int(meta["num_layers"])
        router_sha256 = str(meta["router_weights_sha256"])
        laminar_mask = _build_laminar_mask_for_monitor(kept_map, num_layers, num_experts, str(meta.get("model_dir", args.model_dir)))
        split_records_sc: Dict[str, List[Dict[str, Any]]] = {}
        split_tx_sc: Dict[str, List[Dict[str, Any]]] = {}
        t_sc = time.perf_counter()
        for sn in ("d_fit", "d_tune_quorum", "d_test"):
            gz_in = src_dir / f"raw_detector_{arm}_{sn}.jsonl.gz"
            recs_s: List[Dict[str, Any]] = []
            txs_s: List[Dict[str, Any]] = []
            with gzip.open(gz_in, "rt", encoding="utf-8") as fh:
                for ln in fh:
                    if not ln.strip():
                        continue
                    row = json.loads(ln)
                    iid = str(row["item_id"])
                    item = splits_items[sn][iid]
                    decoded = str(row["decoded_text"])
                    ok = grade_d_split_item(item, decoded)
                    y_err = 0 if ok else 1
                    p_ok = parent_correct_by_id.get(iid)
                    y_ex = 1 if (y_err == 1 and p_ok is True) else (0 if p_ok is not None else y_err)
                    step_fm = row.pop("step_layer_fact_mass")
                    step_cm = row.pop("step_layer_calc_mass")
                    pl_fp = {li: round(max((float(s[li] if isinstance(s, list) else s.get(str(li), 0.0)) for s in step_fm), default=0.0), 6) for li in range(num_layers)}
                    pl_cp = {li: round(max((float(s[li] if isinstance(s, list) else s.get(str(li), 0.0)) for s in step_cm), default=0.0), 6) for li in range(num_layers)}
                    recs_s.append({
                        "item_id": iid,
                        "domain": str(item.get("domain", row.get("domain", ""))),
                        "prompt_text": str(item.get("prompt") or item.get("text") or ""),
                        "y_err": y_err,
                        "y_excised_err": int(y_ex),
                        "correct": bool(ok),
                        "truncated": bool(row.get("truncated", False)),
                        "token_entropy": float(row["token_entropy"]),
                        "one_minus_max_prob": float(row["one_minus_max_prob"]),
                        "mtp_kl": float(row["mtp_kl"]),
                        "per_layer_fact_mass": pl_fp,
                        "per_layer_calc_mass": pl_cp,
                        "step_layer_fact_mass": step_fm,
                        "step_layer_calc_mass": step_cm,
                        "hidden_features": row.get("hidden_features", []),
                        "ghost_score": 0.0,
                        "ghost_quorum_fired": False,
                    })
                    row["observations"] = row.get("observations", [])
                    txs_s.append(row)
            if set(r["item_id"] for r in recs_s) != set(splits_items[sn].keys()):
                missing_ids = sorted(set(splits_items[sn].keys()) - set(r["item_id"] for r in recs_s))
                extra_ids = sorted(set(r["item_id"] for r in recs_s) - set(splits_items[sn].keys()))
                raise RuntimeError(f"Item-ID mismatch in {gz_in}: missing={missing_ids[:5]} extra={extra_ids[:5]}")
            split_records_sc[sn] = recs_s
            split_tx_sc[sn] = txs_s
        return _score_detector_records_and_write_outputs(
            split_records=split_records_sc,
            split_tx_rows=split_tx_sc,
            laminar_mask=laminar_mask,
            router_sha256=router_sha256,
            num_layers=num_layers,
            arm=arm,
            ev_class=str(meta.get("evidence_class", ev_class)),
            actual_param_count=int(meta["actual_param_count"]),
            max_new=int(meta["token_cap"]),
            out_dir=out_dir,
            is_smoke=is_smoke,
            elapsed_sec=float(meta.get("elapsed_sec", 0.0)) + (time.perf_counter() - t_sc),
            extra_meta={
                "mtp_backend": meta.get("mtp_backend"),
                "mtp_keys_loaded": meta.get("mtp_keys_loaded"),
                "model_only_tok_per_sec": meta.get("model_only_tok_per_sec"),
                "total_emitted_tokens": meta.get("total_emitted_tokens"),
                "graded_locally_deferred": True,
            },
        )

    gpu_mtp_head: Optional[_GpuRealMtpHead] = None
    mtp_backend = "mini_smoke_prev_hidden_fallback"
    mtp_keys_loaded = 0
    if is_smoke:
        model, tok = _build_mini_model_for_smoke()
        device = torch.device("cpu")
        num_experts = 8
        kept_map = {0: [0, 1, 2, 3], 1: [0, 1, 2, 3]}
        splits = {
            "d_fit": [{"orig_id": f"f{i}", "domain": "math", "prompt": f"Fit arithmetic {i} + {i + 10}?", "target": str(2 * i + 10)} for i in range(6)],
            "d_tune_quorum": [{"orig_id": f"t{i}", "domain": "math", "prompt": f"Tune arithmetic {i} + {i + 20}?", "target": str(2 * i + 20)} for i in range(6)],
            "d_test": [{"orig_id": f"e{i}", "domain": "math", "prompt": f"Test arithmetic {i} + {i + 30}?", "target": str(2 * i + 30)} for i in range(6)],
        }
        max_new = 6
        gen_bs = max(1, int(getattr(args, "gen_batch_size", 1)))
    else:
        model, tok = _load_real_parent_model_gpu(Path(args.model_dir))
        device = _get_text_device(model)
        gpu_mtp_head = _GpuRealMtpHead.from_checkpoint_dir(Path(args.model_dir), device=device, dtype=torch.bfloat16)
        mtp_backend = "real_0.845b_mtp_head"
        mtp_keys_loaded = int(gpu_mtp_head.keys_loaded)
        num_experts = 256
        lock = json.loads((_REPO_ROOT / "artifacts/provenance/phase6a_mask_lock.json").read_text(encoding="utf-8"))
        kept_map = load_kept_map_from_mask_json(_REPO_ROOT / lock["winning_mask_path"]) if arm == "iii_winner" else None
        splits = {
            "d_fit": load_jsonl(_REPO_ROOT / "data/clean_v110/d_fit.jsonl"),
            "d_tune_quorum": load_jsonl(_REPO_ROOT / "data/clean_v110/d_tune_quorum.jsonl"),
            "d_test": load_jsonl(_REPO_ROOT / "data/clean_v110/d_test.jsonl"),
        }
        max_new = int(args.max_new_tokens)
        gen_bs = max(1, int(getattr(args, "gen_batch_size", 8)))

    router_weights = _extract_model_router_weights(model)
    num_layers = len(router_weights)
    router_sha256 = compute_router_weights_sha256(router_weights)
    laminar_mask = _build_laminar_mask_for_monitor(kept_map, num_layers, num_experts, str(args.model_dir))
    lm_w = _get_lm_head_weight(model)
    embed_fn = model.get_input_embeddings()
    actual_params = int(sum(p.numel() for p in model.parameters())) + (
        int(sum(p.numel() for p in gpu_mtp_head.parameters())) if gpu_mtp_head is not None else 0
    )

    split_records: Dict[str, List[Dict[str, Any]]] = {}
    split_tx_rows: Dict[str, List[Dict[str, Any]]] = {}
    t0 = time.perf_counter()
    total_emitted_all = 0
    total_gen_sec = 0.0
    if hasattr(tok, "padding_side"):
        tok.padding_side = "left"
    eos_id = getattr(tok, "eos_token_id", None)
    backbone, layers = _get_text_backbone_and_layers(model)

    def _run_batch(batch_items: Sequence[Mapping[str, Any]]) -> List[Tuple[Optional[Dict[str, Any]], Dict[str, Any]]]:
        nonlocal total_emitted_all, total_gen_sec
        bsz = len(batch_items)
        prompts_raw = [str(it.get("prompt") or it.get("text") or "") for it in batch_items]
        prompts_fmt = [format_uniform_chat_prompt(tok, pr) for pr in prompts_raw]
        enc = {k: v.to(device) for k, v in tok(prompts_fmt, return_tensors="pt", padding=True).items()}
        input_ids = enc["input_ids"]
        attn_mask = enc["attention_mask"]

        prompt_ids_batch: List[List[int]] = []
        for i in range(bsz):
            valid_mask = attn_mask[i].bool().cpu()
            prompt_ids_batch.append([int(x) for x in input_ids[i].cpu()[valid_mask].tolist()])

        step_ent: List[List[float]] = [[] for _ in range(bsz)]
        step_omp: List[List[float]] = [[] for _ in range(bsz)]
        step_mkl: List[List[float]] = [[] for _ in range(bsz)]
        step_fm: List[List[List[float]]] = [[] for _ in range(bsz)]
        step_cm: List[List[List[float]]] = [[] for _ in range(bsz)]
        step_rm: List[List[Dict[str, float]]] = [[] for _ in range(bsz)]
        gen_ids_b: List[List[int]] = [[] for _ in range(bsz)]
        h_last_b: List[Optional[torch.Tensor]] = [None] * bsz
        finished = [False] * bsz
        saw_eos_b = [False] * bsz

        cur_step_logits: Dict[int, torch.Tensor] = {}
        hook_handles = []
        for l_idx, layer in enumerate(layers):
            gate = getattr(getattr(layer, "mlp", None), "gate", None)
            if gate is None:
                continue

            def _mk_hook(li: int, g_mod: torch.nn.Module):
                def _hk(_m: torch.nn.Module, inp: Tuple[torch.Tensor, ...], _out: Any) -> None:
                    hs = inp[0].detach()
                    last_hs = hs[:, -1, :] if hs.ndim == 3 else hs.view(bsz, -1, hs.shape[-1])[:, -1, :]
                    cur_step_logits[li] = F.linear(last_hs.float(), g_mod.weight.detach().float()).cpu()
                return _hk

            hook_handles.append(gate.register_forward_hook(_mk_hook(l_idx, gate)))

        t_b = time.perf_counter()
        batch_emitted = 0
        try:
            with apply_pre_topk_router_mask(model, kept_map, num_experts=num_experts):
                with torch.no_grad():
                    cur_ids = input_ids
                    cur_mask = attn_mask
                    past = None
                    prev_h_b: Optional[torch.Tensor] = None
                    mtp_cache: Optional[Any] = DynamicCache() if gpu_mtp_head is not None else None
                    # Pre-cache prompt hidden positions for exact causally aligned real 0.845B MTP head
                    mtp_prev_tok_emb: Optional[torch.Tensor] = None

                    for step_i in range(max_new):
                        cur_step_logits.clear()
                        out_bb = backbone(
                            input_ids=cur_ids,
                            attention_mask=cur_mask,
                            cache=past,
                            use_cache=True,
                            return_dict=True,
                        )
                        past = out_bb.past_key_values
                        step_h = out_bb.last_hidden_state[:, -1:, :]  # [B, 1, H]
                        if step_i == 0:
                            for i in range(bsz):
                                h_last_b[i] = step_h[i, 0].float().cpu()
                        step_logits = F.linear(step_h[:, 0, :].to(lm_w.dtype), lm_w).float()  # [B, V]
                        probs = torch.softmax(step_logits, dim=-1)
                        ent_b = (-(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1)).cpu().tolist()
                        omp_b = (1.0 - probs.max(dim=-1).values).cpu().tolist()
                        next_tok = torch.argmax(step_logits, dim=-1, keepdim=True)  # [B, 1]

                        if gpu_mtp_head is not None and mtp_cache is not None:
                            if step_i == 0:
                                # Prefill MTP on prompt pairs (h_prompt[:, :-1], tok_emb[:, 1:]) if len >= 2.
                                # Use cur_mask[:, :-1] (NOT cur_mask[:, 1:]) so left-pad hidden states stay masked
                                # matching src/armstrong/cortex/layer_major_streamer.py:584!
                                p_h_all = out_bb.last_hidden_state
                                if p_h_all.shape[1] >= 2:
                                    p_emb = embed_fn(input_ids[:, 1:])
                                    p_mask_2d = cur_mask[:, :-1]
                                    p_pos = (p_mask_2d.cumsum(-1) - 1).clamp_min(0)
                                    mtp_h_out = gpu_mtp_head.forward_hidden(
                                        p_h_all[:, :-1, :], p_emb, attn_mask_2d=p_mask_2d, position_ids=p_pos, cache=mtp_cache
                                    )
                                    mtp_logits_f32 = F.linear(mtp_h_out[:, -1, :].to(lm_w.dtype), lm_w).float()
                                    p_main_c = probs.clamp_min(1e-12)
                                    q_logp = F.log_softmax(mtp_logits_f32, dim=-1)
                                    mkl_b = (p_main_c * (p_main_c.log() - q_logp)).sum(dim=-1).clamp_min(0.0).cpu().tolist()
                                    for i in range(bsz):
                                        if not bool(p_mask_2d[i].any().item()):
                                            mkl_b[i] = 0.0
                                else:
                                    mkl_b = [0.0] * bsz
                            else:
                                assert prev_h_b is not None and mtp_prev_tok_emb is not None
                                mtp_mask_2d = cur_mask[:, :-1]
                                pos_cur = (mtp_mask_2d.cumsum(-1) - 1).clamp_min(0)[:, -1:]
                                mtp_h_out = gpu_mtp_head.forward_hidden(
                                    prev_h_b, mtp_prev_tok_emb, attn_mask_2d=mtp_mask_2d, position_ids=pos_cur, cache=mtp_cache
                                )
                                mtp_logits_f32 = F.linear(mtp_h_out[:, -1, :].to(lm_w.dtype), lm_w).float()
                                p_main_c = probs.clamp_min(1e-12)
                                q_logp = F.log_softmax(mtp_logits_f32, dim=-1)
                                mkl_b = (p_main_c * (p_main_c.log() - q_logp)).sum(dim=-1).clamp_min(0.0).cpu().tolist()
                            prev_h_b = step_h.detach()
                            mtp_prev_tok_emb = embed_fn(next_tok).detach()
                        else:
                            mkl_b = []
                            for i in range(bsz):
                                ph_i = prev_h_b[i : i + 1, 0, :] if prev_h_b is not None else None
                                mkl_b.append(
                                    _compute_real_step_mtp_kl(model, lm_w, step_h[i : i + 1], step_logits[i : i + 1], next_tok[i : i + 1], ph_i)
                                )
                            prev_h_b = step_h.detach()

                        # Convert router logits to per-layer ghost fact/calc masses once per batch step
                        layer_fm_b: List[List[float]] = [[0.0] * num_layers for _ in range(bsz)]
                        layer_cm_b: List[List[float]] = [[0.0] * num_layers for _ in range(bsz)]
                        for li, r_lg in cur_step_logits.items():
                            r_pr = torch.softmax(r_lg, dim=-1)  # [B, E]
                            spec = laminar_mask.layers[li]
                            if spec.ghost_fact_experts:
                                fmv = r_pr[:, spec.ghost_fact_experts].sum(dim=-1).tolist()
                                for i in range(bsz):
                                    layer_fm_b[i][li] = round(float(fmv[i]), 5)
                            if spec.ghost_calc_experts:
                                cmv = r_pr[:, spec.ghost_calc_experts].sum(dim=-1).tolist()
                                for i in range(bsz):
                                    layer_cm_b[i][li] = round(float(cmv[i]), 5)

                        tids_b = next_tok[:, 0].cpu().tolist()
                        for i in range(bsz):
                            if finished[i]:
                                continue
                            step_ent[i].append(round(float(ent_b[i]), 6))
                            step_omp[i].append(round(float(omp_b[i]), 6))
                            step_mkl[i].append(round(float(mkl_b[i]), 6))
                            step_fm[i].append(layer_fm_b[i])
                            step_cm[i].append(layer_cm_b[i])
                            step_rm[i].append({str(li): round(layer_fm_b[i][li] + layer_cm_b[i][li], 5) for li in range(num_layers)})
                            tid = int(tids_b[i])
                            gen_ids_b[i].append(tid)
                            batch_emitted += 1
                            if eos_id is not None and tid == int(eos_id):
                                saw_eos_b[i] = True
                                finished[i] = True

                        if all(finished):
                            break
                        cur_ids = next_tok
                        cur_mask = torch.cat([cur_mask, torch.ones((bsz, 1), dtype=cur_mask.dtype, device=device)], dim=1)
        finally:
            for hh in hook_handles:
                hh.remove()
            try:
                del out_bb
            except UnboundLocalError:
                pass
            try:
                del past
            except UnboundLocalError:
                pass
            try:
                del mtp_cache
            except UnboundLocalError:
                pass
        total_emitted_all += batch_emitted
        total_gen_sec += max(time.perf_counter() - t_b, 1e-6)

        results: List[Tuple[Optional[Dict[str, Any]], Dict[str, Any]]] = []
        for i, item in enumerate(batch_items):
            decoded = tok.decode(gen_ids_b[i], skip_special_tokens=True)
            truncated = (len(gen_ids_b[i]) >= max_new) and (not saw_eos_b[i])
            item_id = str(item.get("orig_id") or item.get("item_id") or "")
            h_row = h_last_b[i] if h_last_b[i] is not None else torch.zeros(64)
            stride = max(1, h_row.numel() // 64)
            h_feat = [round(float(x), 5) for x in h_row[::stride][:64].tolist()]
            mean_ent = round(float(np.mean(step_ent[i])) if step_ent[i] else 0.0, 6)
            mean_omp = round(float(np.mean(step_omp[i])) if step_omp[i] else 0.0, 6)
            mean_mkl = round(float(np.mean(step_mkl[i])) if step_mkl[i] else 0.0, 6)

            tx_row: Dict[str, Any] = {
                "item_id": item_id,
                "domain": str(item.get("domain", "")),
                "prompt_ids": prompt_ids_batch[i],
                "generated_ids": gen_ids_b[i],
                "decoded_text": decoded,
                "observations": [],
                "trigger_positions": [],
                "trigger_layers": [],
                "firing_positions": [],
                "per_step_router_mass": step_rm[i],
                "per_step_entropy": step_ent[i],
                "per_step_one_minus_max_prob": step_omp[i],
                "per_step_mtp_kl": step_mkl[i],
                "token_entropy": mean_ent,
                "one_minus_max_prob": mean_omp,
                "mtp_kl": mean_mkl,
                "model_emitted_token_count": len(gen_ids_b[i]),
                "hidden_features": h_feat,
                "truncated": bool(truncated),
                "mtp_backend": mtp_backend,
            }
            if defer_grading:
                tx_row["step_layer_fact_mass"] = step_fm[i]
                tx_row["step_layer_calc_mass"] = step_cm[i]
                results.append((None, tx_row))
            else:
                correct = grade_d_split_item(item, decoded)
                y_err = 0 if correct else 1
                p_ok = parent_correct_by_id.get(item_id)
                y_ex = 1 if (y_err == 1 and p_ok is True) else (0 if p_ok is not None else y_err)
                pl_fp = {li: round(max((sm[li] for sm in step_fm[i]), default=0.0), 6) for li in range(num_layers)}
                pl_cp = {li: round(max((sm[li] for sm in step_cm[i]), default=0.0), 6) for li in range(num_layers)}
                rec: Dict[str, Any] = {
                    "item_id": item_id,
                    "domain": str(item.get("domain", "")),
                    "prompt_text": prompts_raw[i],
                    "y_err": y_err,
                    "y_excised_err": int(y_ex),
                    "correct": bool(correct),
                    "truncated": bool(truncated),
                    "token_entropy": mean_ent,
                    "one_minus_max_prob": mean_omp,
                    "mtp_kl": mean_mkl,
                    "per_layer_fact_mass": pl_fp,
                    "per_layer_calc_mass": pl_cp,
                    "step_layer_fact_mass": step_fm[i],
                    "step_layer_calc_mass": step_cm[i],
                    "hidden_features": h_feat,
                    "ghost_score": 0.0,
                    "ghost_quorum_fired": False,
                }
                tx_row["y_err"] = y_err
                tx_row["y_excised_err"] = int(y_ex)
                tx_row["correct"] = bool(correct)
                results.append((rec, tx_row))
        return results

    def _run_batch_with_oom_backoff(batch_items: Sequence[Mapping[str, Any]]) -> List[Tuple[Optional[Dict[str, Any]], Dict[str, Any]]]:
        oom_hit = False
        try:
            return _run_batch(batch_items)
        except torch.cuda.OutOfMemoryError:
            if len(batch_items) <= 1:
                raise
            oom_hit = True
        if oom_hit:
            # Recurse outside `except` so Python drops `exc.__traceback__` locals (past/mtp_cache) before empty_cache()
            torch.cuda.empty_cache()
            mid = max(1, len(batch_items) // 2)
            return _run_batch_with_oom_backoff(batch_items[:mid]) + _run_batch_with_oom_backoff(batch_items[mid:])
        raise RuntimeError("Unreachable OOM backoff state")

    def _chunk_by_prompt_length(rows_in: Sequence[Mapping[str, Any]], base_bs: int) -> List[List[Mapping[str, Any]]]:
        rows_sorted = sorted(
            rows_in,
            key=lambda r: (len(str(r.get("prompt") or r.get("text") or "")), str(r.get("orig_id") or r.get("item_id") or "")),
        )
        chunks: List[List[Mapping[str, Any]]] = []
        idx = 0
        while idx < len(rows_sorted):
            # Cap batch size conservatively for long prompts to eliminate padding waste and OOM risk
            cur_len = len(str(rows_sorted[idx].get("prompt") or rows_sorted[idx].get("text") or ""))
            if cur_len > 3800:
                cap_bs = 1
            elif cur_len > 1800:
                cap_bs = min(base_bs, 4)
            elif cur_len > 900:
                cap_bs = min(base_bs, 8)
            else:
                cap_bs = base_bs
            # Also peek ahead so a long prompt never sneaks into a short batch of 16
            chunk: List[Mapping[str, Any]] = []
            while idx < len(rows_sorted) and len(chunk) < cap_bs:
                nxt = rows_sorted[idx]
                nxt_len = len(str(nxt.get("prompt") or nxt.get("text") or ""))
                if chunk and ((nxt_len > 3800) or (nxt_len > 1800 and cap_bs > 4) or (nxt_len > 900 and cap_bs > 8)):
                    break
                chunk.append(nxt)
                idx += 1
            chunks.append(chunk)
        return chunks

    for split_name, rows in splits.items():
        recs_l: List[Dict[str, Any]] = []
        txs_l: List[Dict[str, Any]] = []
        gz_raw = out_dir / f"raw_detector_{arm}_{split_name}.jsonl.gz"
        gz_fh = gzip.open(gz_raw, "wt", encoding="utf-8") if defer_grading else None
        try:
            chunks = _chunk_by_prompt_length(rows, gen_bs)
            done_items = 0
            for c_idx, b_items in enumerate(chunks):
                out_pairs = _run_batch_with_oom_backoff(b_items)
                for rec_opt, tx_r in out_pairs:
                    if defer_grading:
                        assert gz_fh is not None
                        gz_fh.write(json.dumps(tx_r, ensure_ascii=False) + "\n")
                    else:
                        assert rec_opt is not None
                        recs_l.append(rec_opt)
                    txs_l.append(tx_r)
                done_items += len(out_pairs)
                if gz_fh is not None:
                    gz_fh.flush()
                if not is_smoke and ((c_idx + 1) % 2 == 0 or done_items >= len(rows)):
                    tps_live = total_emitted_all / max(total_gen_sec, 1e-6)
                    print(
                        f"[detector:{arm}:{split_name}] {done_items}/{len(rows)} "
                        f"emitted={total_emitted_all} tps={tps_live:.1f} elapsed={time.perf_counter() - t0:.1f}s",
                        flush=True,
                    )
        finally:
            if gz_fh is not None:
                gz_fh.close()
        split_records[split_name] = recs_l
        split_tx_rows[split_name] = txs_l

    elapsed_sec = time.perf_counter() - t0
    tps_final = round(total_emitted_all / max(total_gen_sec, 1e-6), 3)
    peak_vram = round(torch.cuda.max_memory_allocated() / float(1024 ** 3), 3) if torch.cuda.is_available() else 0.0

    if defer_grading:
        meta = {
            "schema": "armstrong_phase6a_detector_raw_meta_v1",
            "timestamp_utc": utc_now_iso(),
            "evidence_class": ev_class,
            "arm": arm,
            "model_dir": str(args.model_dir),
            "actual_param_count": actual_params,
            "num_layers": num_layers,
            "num_experts": num_experts,
            "token_cap": int(max_new),
            "sample_size_n": len(split_tx_rows["d_test"]),
            "router_weights_sha256": router_sha256,
            "mtp_backend": mtp_backend,
            "mtp_keys_loaded": mtp_keys_loaded,
            "gen_batch_size": gen_bs,
            "total_emitted_tokens": total_emitted_all,
            "model_only_tok_per_sec": tps_final,
            "peak_vram_gib": peak_vram,
            "elapsed_sec": round(elapsed_sec, 2),
        }
        validate_evidence_record(meta)
        atomic_write_json(out_dir / f"detector_shootout_{arm}_meta.json", meta)
        return meta

    return _score_detector_records_and_write_outputs(
        split_records=split_records,
        split_tx_rows=split_tx_rows,
        laminar_mask=laminar_mask,
        router_sha256=router_sha256,
        num_layers=num_layers,
        arm=arm,
        ev_class=ev_class,
        actual_param_count=actual_params,
        max_new=max_new,
        out_dir=out_dir,
        is_smoke=is_smoke,
        elapsed_sec=elapsed_sec,
        extra_meta={
            "mtp_backend": mtp_backend,
            "mtp_keys_loaded": mtp_keys_loaded,
            "model_only_tok_per_sec": tps_final,
            "total_emitted_tokens": total_emitted_all,
            "peak_vram_gib": peak_vram,
        },
    )


def run_substage_6a_live_decoder_20(args: argparse.Namespace) -> Dict[str, Any]:
    """20-item pre-registered D_test live-decoder prefill_skip ON vs OFF ablation (45-min cap, UNDERPOWERED).

    Exercises real passive_moe_prefill_skip (layers 24..35 on 40L, or final layer on 2L mini-smoke)
    during the prefill forward pass advancing KV/DeltaNet past_key_values, followed by greedy decoding.
    """
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    is_smoke = bool(args.mini_smoke)
    ev_class = "random_mini" if is_smoke else "real_weights_gpu"
    t0 = time.perf_counter()
    deadline = t0 + float(args.live_decoder_cap_sec)

    lock = json.loads((_REPO_ROOT / "artifacts/provenance/phase6a_mask_lock.json").read_text(encoding="utf-8"))
    target_ids = list(lock.get("live_decoder_20item_ablation_ids", []))
    if is_smoke:
        model, tok = _build_mini_model_for_smoke()
        device = _get_text_device(model)
        num_experts = 8
        kept_map: Optional[Dict[int, List[int]]] = {0: [0, 1, 2, 3], 1: [0, 1, 2, 3]}
        items = [{"orig_id": f"smoke_{i}", "domain": "math", "prompt": f"Solve {i}+1", "target": str(i + 1)} for i in range(2)]
        max_new = 6
        skip_layers_cfg = {1}
    else:
        model, tok = _load_real_parent_model_gpu(Path(args.model_dir))
        device = _get_text_device(model)
        num_experts = 256
        kept_map = load_kept_map_from_mask_json(_REPO_ROOT / lock["winning_mask_path"])
        d_test_by_id = {
            str(r.get("orig_id") or r.get("item_id")): r
            for r in load_jsonl(_REPO_ROOT / "data/clean_v110/d_test.jsonl")
        }
        items = [d_test_by_id[iid] for iid in target_ids if iid in d_test_by_id]
        max_new = int(args.max_new_tokens)
        skip_layers_cfg = set(range(24, 36))

    sub_adapter = _ModelSubstrateAdapter(model)
    prefill_logits_off: Dict[str, torch.Tensor] = {}
    arms_out: Dict[str, Any] = {}

    for mode_name, prefill_skip in (("prefill_skip_off", False), ("prefill_skip_on", True)):
        rows_out: List[Dict[str, Any]] = []
        tx_path = out_dir / f"live_decoder_20_{mode_name}.jsonl"
        with tx_path.open("w", encoding="utf-8") as fh:
            for item in items:
                if time.perf_counter() >= deadline:
                    break
                iid = str(item.get("orig_id") or item.get("item_id") or "")
                ex_cap: Dict[int, List[float]] = {}
                prompt_str = format_uniform_chat_prompt(tok, str(item.get("prompt") or ""))
                enc = {k: v.to(device) for k, v in tok([prompt_str], return_tensors="pt").items()}
                input_ids = enc["input_ids"]
                attn_mask = enc["attention_mask"]

                patched_layers_used: List[int] = []
                t_pre = time.perf_counter()
                with apply_pre_topk_router_mask(model, kept_map, num_experts=num_experts, capture_excised_mass=ex_cap):
                    with torch.no_grad():
                        if prefill_skip:
                            with passive_moe_prefill_skip(sub_adapter, skip_layers_cfg) as patched:
                                patched_layers_used = sorted(patched)
                                pre_out = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=True)
                        else:
                            pre_out = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=True)
                        prefill_ms = (time.perf_counter() - t_pre) * 1000.0
                        first_logits = pre_out.logits[:, -1, :].float().detach().cpu()
                        if not prefill_skip:
                            prefill_logits_off[iid] = first_logits
                            logit_diff = 0.0
                        else:
                            ref_l = prefill_logits_off.get(iid)
                            logit_diff = float((first_logits - ref_l).abs().max().item()) if ref_l is not None else 0.0

                        t_dec = time.perf_counter()
                        past = pre_out.past_key_values
                        next_tok = torch.argmax(pre_out.logits[:, -1, :], dim=-1, keepdim=True)
                        gen_ids: List[int] = [int(next_tok.item())]
                        cur_mask = torch.cat([attn_mask, torch.ones((1, 1), dtype=attn_mask.dtype, device=device)], dim=1)
                        eos_id = getattr(tok, "eos_token_id", None)
                        for _ in range(max_new - 1):
                            if eos_id is not None and gen_ids[-1] == int(eos_id):
                                break
                            step_out = model(
                                input_ids=next_tok,
                                attention_mask=cur_mask,
                                past_key_values=past,
                                use_cache=True,
                            )
                            past = step_out.past_key_values
                            next_tok = torch.argmax(step_out.logits[:, -1, :], dim=-1, keepdim=True)
                            gen_ids.append(int(next_tok.item()))
                            cur_mask = torch.cat([cur_mask, torch.ones((1, 1), dtype=attn_mask.dtype, device=device)], dim=1)
                        decode_sec = max(time.perf_counter() - t_dec, 1e-6)

                decoded = tok.decode(gen_ids, skip_special_tokens=True)
                ok = grade_d_split_item(item, decoded)
                row = {
                    "item_id": iid,
                    "domain": str(item.get("domain", "")),
                    "prefill_skip": prefill_skip,
                    "prefill_skip_layers": patched_layers_used,
                    "prefill_logit_max_abs_diff": round(logit_diff, 6),
                    "prefill_ms": round(prefill_ms, 2),
                    "decode_ms": round(decode_sec * 1000.0, 2),
                    "correct": bool(ok),
                    "emitted_tokens": len(gen_ids),
                    "tok_per_sec": round(len(gen_ids) / decode_sec, 3),
                    "mean_excised_mass": round(
                        float(np.mean([float(np.mean(v)) for v in ex_cap.values() if v])) if ex_cap else 0.0, 6
                    ),
                    "generated_ids": gen_ids,
                    "decoded_text": decoded,
                }
                rows_out.append(row)
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        n_r = max(len(rows_out), 1)
        arms_out[mode_name] = {
            "evaluated": len(rows_out),
            "accuracy": round(sum(1 for r in rows_out if r["correct"]) / n_r, 6),
            "mean_tok_per_sec": round(float(np.mean([r["tok_per_sec"] for r in rows_out])) if rows_out else 0.0, 3),
            "mean_prefill_ms": round(float(np.mean([r["prefill_ms"] for r in rows_out])) if rows_out else 0.0, 2),
            "max_prefill_logit_abs_diff": round(
                max((r["prefill_logit_max_abs_diff"] for r in rows_out), default=0.0), 6
            ),
            "patched_layers_count": len(rows_out[0]["prefill_skip_layers"]) if rows_out else 0,
        }

    summary = {
        "schema": "armstrong_phase6a_live_decoder_20_v1",
        "timestamp_utc": utc_now_iso(),
        "evidence_class": ev_class,
        "status": "UNDERPOWERED",
        "actual_param_count": int(sum(p.numel() for p in model.parameters())),
        "sample_size_n": len(items),
        "token_cap": int(max_new),
        "arms": arms_out,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    validate_evidence_record(summary)
    atomic_write_json(out_dir / "live_decoder_20_summary.json", summary)
    return summary


def run_substage_6b_eval_vault_v2b(args: argparse.Namespace) -> Dict[str, Any]:
    """Evaluates ONE model directory (Gen-0, NF4 Qwen3.5-4B, or promoted Gen-N) once on sealed VAULT_V2-B."""
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    arm = str(args.arm)
    model_dir = Path(args.model_dir)

    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"
    cfg = AutoConfig.from_pretrained(str(model_dir), trust_remote_code=True)
    archs = [str(a) for a in (getattr(cfg, "architectures", None) or [])]
    is_cond_gen = any("ConditionalGeneration" in a for a in archs) or hasattr(cfg, "vision_config")

    load_kwargs: Dict[str, Any] = {"device_map": "auto", "trust_remote_code": True}
    if bool(args.load_in_4bit_nf4):
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    else:
        load_kwargs["dtype"] = torch.bfloat16

    cls = AutoModelForImageTextToText if is_cond_gen else AutoModelForCausalLM
    model = cls.from_pretrained(str(model_dir), **load_kwargs)
    model.eval()
    device = _get_text_device(model)
    r0 = Ring0Evaluator(repo_root=_REPO_ROOT)
    solver = _BatchedGenerateSolver(
        model,
        tok,
        device,
        max_new_tokens=int(args.max_new_tokens),
        batch_size=int(args.gen_batch_size),
    )

    enc_tx_out = out_dir / f"vault_v2b_{arm}_encrypted_transcripts.enc"
    res = r0.evaluate_sealed_vault_v2_once(
        solver=solver,
        partition="B",
        checkpoint_dir=model_dir,
        vault_dir=Path(args.vault_dir),
        key_file=Path(args.vault_key_file),
        transcript_pubkey_path=_REPO_ROOT / "artifacts/provenance/vault_v2_transcript_pubkey.pem",
        encrypted_transcript_out=enc_tx_out,
        allow_offline_fallback=False,
    )
    res["evidence_class"] = "real_weights_gpu"
    res["actual_param_count"] = int(sum(p.numel() for p in model.parameters()))
    res["sample_size_n"] = int(res.get("evaluated_count", 0))
    res["token_cap"] = int(args.max_new_tokens)
    res["arm"] = arm
    res["model_only_tok_per_sec"] = round(solver.total_emitted / max(solver.total_gen_sec, 1e-6), 3)
    res["total_emitted_tokens"] = int(solver.total_emitted)
    validate_evidence_record(res)
    atomic_write_json(out_dir / f"vault_v2b_{arm}_summary.json", res)
    return res


def run_substage_6a_evaluate_s1_s2(args: argparse.Namespace) -> Dict[str, Any]:
    """Computes pre-registered B=10,000 paired bootstrap CIs for S1 and S2."""
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    is_smoke = bool(args.mini_smoke)
    ev_class = "random_mini" if is_smoke else "real_weights_gpu"

    htest_rows = load_jsonl(Path(args.htest_jsonl))
    win_nll = [float(r["clean_laminar_85_38_75_6092"]) for r in htest_rows]
    rand_keys = [k for k in htest_rows[0].keys() if k.startswith("random_6092_")]
    rand_mean_nll = [float(np.mean([float(r[k]) for k in rand_keys])) for r in htest_rows]
    s2_nll_ci = paired_bootstrap_mean_diff_ci(rand_mean_nll, win_nll, num_bootstrap=10_000, seed=20261227)

    s2_acc_ci: Optional[Dict[str, Any]] = None
    s2_vault_evaluated = False
    if args.vault_v2a_paired_json and Path(args.vault_v2a_paired_json).is_file():
        vp = json.loads(Path(args.vault_v2a_paired_json).read_text(encoding="utf-8"))
        if vp.get("winner_outcomes") and vp.get("random_outcomes"):
            s2_acc_ci = paired_bootstrap_mean_diff_ci(
                vp["winner_outcomes"], vp["random_outcomes"], num_bootstrap=10_000, seed=20261227
            )
            s2_vault_evaluated = True

    s2_passed = bool(
        s2_nll_ci["strictly_positive"]
        and s2_vault_evaluated
        and s2_acc_ci is not None
        and s2_acc_ci["strictly_positive"]
    )

    s1_info: Dict[str, Any] = {"evaluated": False, "s1_fired": True, "acc_ghost_enabled_default": False}
    if args.detector_summary_json and Path(args.detector_summary_json).is_file():
        det = json.loads(Path(args.detector_summary_json).read_text(encoding="utf-8"))
        s1_info = {
            "evaluated": True,
            "s1_fired": bool(det.get("s1_fired", True)),
            "acc_ghost_enabled_default": not bool(det.get("s1_fired", True)),
            "details": det.get("s1_decision", {}),
        }

    verdict = {
        "schema": "armstrong_phase6a_stopping_rules_v1",
        "timestamp_utc": utc_now_iso(),
        "evidence_class": ev_class,
        "actual_param_count": 0 if is_smoke else 35_952_000_000,
        "sample_size_n": len(htest_rows),
        "token_cap": int(args.max_new_tokens),
        "S1": s1_info,
        "S2": {
            "nll_random_minus_winner_ci95": s2_nll_ci,
            "vault_v2a_winner_minus_random_ci95": s2_acc_ci,
            "vault_v2a_evaluated": s2_vault_evaluated,
            "s2_passed": s2_passed,
            "s2_fired": not s2_passed,
        },
        "proceed_to_phase6b": bool(s2_passed),
    }
    validate_evidence_record(verdict)
    atomic_write_json(out_dir / "phase6a_stopping_rules.json", verdict)
    return verdict


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Project Armstrong v1.1.0-audit Phase 6 GPU Runner")
    ap.add_argument(
        "--substage",
        required=True,
        choices=(
            "preflight",
            "6a_htest_ppl",
            "6a_vault_v2a",
            "score_vault_v2a_encrypted",
            "6a_detector_shootout",
            "6a_live_decoder_20",
            "6a_evaluate_s1_s2",
            "6b_eval_vault_v2b",
        ),
    )
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--model-dir", default="/tmp/hf_nvme/Qwen3.6-35B-A3B")
    ap.add_argument("--brodmann-mask-path", default="artifacts/provenance/legacy_brodmann_mask.json")
    ap.add_argument("--uniform128-mask-path", default="artifacts/provenance/legacy_uniform128_mask.json")
    ap.add_argument("--vault-dir", default=str(Path.home() / ".local/share/armstrong_sealed_vault_v2"))
    ap.add_argument("--vault-key-file", default="/root/.config/armstrong/vault_v2_key")
    ap.add_argument("--vault-partition", default="A", choices=("A", "B", "NONE", "a", "b", "none"))
    ap.add_argument("--vault-manifest", default="")
    ap.add_argument("--parent-outcomes-json", default="")
    ap.add_argument("--arm", default="iii_winner")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--gen-batch-size", type=int, default=8)
    ap.add_argument("--max-seq-len", type=int, default=256)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--lm-head-chunk-size", type=int, default=128)
    ap.add_argument("--live-decoder-cap-sec", type=float, default=2700.0)
    ap.add_argument("--load-in-4bit-nf4", action="store_true")
    ap.add_argument("--hourly-price-usd", type=float, default=2.19)
    ap.add_argument("--spent-so-far-usd", type=float, default=0.0)
    ap.add_argument("--htest-jsonl", default="")
    ap.add_argument("--vault-v2a-paired-json", default="")
    ap.add_argument("--detector-summary-json", default="")
    ap.add_argument("--defer-grading", action="store_true", help="Generate raw transcripts/signals without invoking bwrap on the GPU pod.")
    ap.add_argument("--score-from-transcripts", default="", help="Score deferred raw detector transcripts locally using frozen Ring-0 bwrap grader.")
    ap.add_argument("--deferred-meta-json", default="", help="Deferred VAULT_V2-A metadata JSON for local encrypted transcript grading.")
    ap.add_argument("--encrypted-transcript-path", default="", help="RSA-OAEP+AES-GCM encrypted transcript file for local VAULT_V2-A scoring.")
    ap.add_argument("--transcript-privkey-file", default=str(Path.home() / ".local/share/armstrong_reviews/.vault_v2_transcript_privkey.pem"))
    ap.add_argument("--skip-usage-log-append", action="store_true")
    ap.add_argument("--mini-smoke", action="store_true")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.substage == "preflight":
        res = run_substage_preflight(args)
    elif args.substage == "6a_htest_ppl":
        res = run_substage_6a_htest_ppl(args)
    elif args.substage == "6a_vault_v2a":
        res = run_substage_6a_vault_v2a(args)
    elif args.substage == "score_vault_v2a_encrypted":
        res = run_substage_score_vault_v2a_encrypted(args)
    elif args.substage == "6a_detector_shootout":
        res = run_substage_6a_detector_shootout(args)
    elif args.substage == "6a_live_decoder_20":
        res = run_substage_6a_live_decoder_20(args)
    elif args.substage == "6a_evaluate_s1_s2":
        res = run_substage_6a_evaluate_s1_s2(args)
    elif args.substage == "6b_eval_vault_v2b":
        res = run_substage_6b_eval_vault_v2b(args)
    else:
        raise ValueError(f"Unsupported substage: {args.substage}")
    print(json.dumps({"substage": args.substage, "status": "OK", "evidence_class": res.get("evidence_class")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
