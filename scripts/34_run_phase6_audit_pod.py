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
        with torch.no_grad():
            out_ids = self.model.generate(
                **enc,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=int(self.tok.pad_token_id or 0),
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
    """Runs ONE arm of sealed VAULT_V2-A via Ring0Evaluator.evaluate_sealed_vault_v2_once."""
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    arm = str(args.arm)
    model_dir = Path(args.model_dir)
    lock = json.loads((_REPO_ROOT / "artifacts/provenance/phase6a_mask_lock.json").read_text(encoding="utf-8"))
    mask_map: Dict[str, Optional[Dict[int, List[int]]]] = {
        "iii_winner": load_kept_map_from_mask_json(_REPO_ROOT / lock["winning_mask_path"]),
        "iv_random_4101": load_kept_map_from_mask_json(_REPO_ROOT / lock["random_control_mask_paths"]["4101"]),
        "i_parent": None,
        "ii_brodmann": load_kept_map_from_mask_json(_REPO_ROOT / args.brodmann_mask_path),
    }
    if arm not in mask_map:
        raise ValueError(f"Unknown VAULT_V2-A arm {arm!r}; expected one of {sorted(mask_map)}")

    model, tok = _load_real_parent_model_gpu(model_dir)
    device = _get_text_device(model)
    r0 = Ring0Evaluator(repo_root=_REPO_ROOT)
    solver = _BatchedGenerateSolver(
        model,
        tok,
        device,
        max_new_tokens=int(args.max_new_tokens),
        batch_size=int(args.gen_batch_size),
    )

    enc_tx_out = out_dir / f"vault_v2a_{arm}_encrypted_transcripts.enc"
    with apply_pre_topk_router_mask(model, mask_map[arm], num_experts=256):
        res = r0.evaluate_sealed_vault_v2_once(
            solver=solver,
            partition="A",
            checkpoint_dir=model_dir,
            laminar_mask=mask_map[arm],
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
    atomic_write_json(out_dir / f"vault_v2a_{arm}_summary.json", res)
    return res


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


def _compute_real_step_mtp_kl(
    model: torch.nn.Module,
    lm_w: torch.Tensor,
    step_hidden: torch.Tensor,
    step_logits_f32: torch.Tensor,
    next_token_id: torch.Tensor,
    prev_hidden: Optional[torch.Tensor],
) -> float:
    """Computes real per-step MTP-KL `KL(P_main || P_mtp)` using the model's `mtp` head if attached,
    or next-token vs previous-hidden lookahead divergence on miniature smoke models without an MTP head
    (never hard-coded 0.0 when logits are finite; Issues 1.4, 1.8).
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


def run_substage_6a_detector_shootout(args: argparse.Namespace) -> Dict[str, Any]:
    """Single closed-book generation pass on D_fit/D_tune_quorum/D_test capturing y_err, y_excised_err,
    full-sequence entropy/1-max_prob/MTP-KL, real AccGhostMonitor quorum, validated thresholds,
    and verify_transcript_receipts-compliant JSONL transcripts (Step 3 / S1).
    """
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    is_smoke = bool(args.mini_smoke)
    ev_class = "random_mini" if is_smoke else "real_weights_gpu"
    arm = str(args.arm)

    if is_smoke:
        model, tok = _build_mini_model_for_smoke()
        device = torch.device("cpu")
        num_experts = 8
        kept_map: Optional[Dict[int, List[int]]] = {0: [0, 1, 2, 3], 1: [0, 1, 2, 3]}
        splits = {
            "d_fit": [{"orig_id": f"f{i}", "domain": "math", "prompt": f"Fit arithmetic {i} + {i + 10}?", "target": str(2 * i + 10)} for i in range(6)],
            "d_tune_quorum": [{"orig_id": f"t{i}", "domain": "math", "prompt": f"Tune arithmetic {i} + {i + 20}?", "target": str(2 * i + 20)} for i in range(6)],
            "d_test": [{"orig_id": f"e{i}", "domain": "math", "prompt": f"Test arithmetic {i} + {i + 30}?", "target": str(2 * i + 30)} for i in range(6)],
        }
        max_new = 6
    else:
        model, tok = _load_real_parent_model_gpu(Path(args.model_dir))
        device = _get_text_device(model)
        num_experts = 256
        lock = json.loads((_REPO_ROOT / "artifacts/provenance/phase6a_mask_lock.json").read_text(encoding="utf-8"))
        kept_map = (
            load_kept_map_from_mask_json(_REPO_ROOT / lock["winning_mask_path"])
            if arm == "iii_winner"
            else None
        )
        splits = {
            "d_fit": load_jsonl(_REPO_ROOT / "data/clean_v110/d_fit.jsonl"),
            "d_tune_quorum": load_jsonl(_REPO_ROOT / "data/clean_v110/d_tune_quorum.jsonl"),
            "d_test": load_jsonl(_REPO_ROOT / "data/clean_v110/d_test.jsonl"),
        }
        max_new = int(args.max_new_tokens)

    parent_correct_by_id: Dict[str, bool] = {}
    if getattr(args, "parent_outcomes_json", "") and Path(args.parent_outcomes_json).is_file():
        raw_po = json.loads(Path(args.parent_outcomes_json).read_text(encoding="utf-8"))
        if isinstance(raw_po, dict):
            parent_correct_by_id = {str(k): bool(v) for k, v in raw_po.items()}

    router_weights = _extract_model_router_weights(model)
    num_layers = len(router_weights)
    router_sha256 = compute_router_weights_sha256(router_weights)
    laminar_mask = _build_laminar_mask_for_monitor(kept_map, num_layers, num_experts, str(args.model_dir))
    lm_w = _get_lm_head_weight(model)

    split_records: Dict[str, List[Dict[str, Any]]] = {}
    split_tx_rows: Dict[str, List[Dict[str, Any]]] = {}
    t0 = time.perf_counter()
    if hasattr(tok, "padding_side"):
        tok.padding_side = "left"
    eos_id = getattr(tok, "eos_token_id", None)

    def _run_one_item(item: Mapping[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        prompt_raw = str(item.get("prompt") or item.get("text") or "")
        prompt_fmt = format_uniform_chat_prompt(tok, prompt_raw)
        enc = {k: v.to(device) for k, v in tok([prompt_fmt], return_tensors="pt").items()}
        input_ids = enc["input_ids"]
        attn_mask = enc["attention_mask"]
        prompt_ids_list = [int(x) for x in input_ids[0].detach().cpu().tolist()]

        step_entropies: List[float] = []
        step_one_minus_maxp: List[float] = []
        step_mtp_kls: List[float] = []
        step_layer_fact_mass: List[Dict[int, float]] = []
        step_layer_calc_mass: List[Dict[int, float]] = []
        step_router_mass_trace: List[Dict[str, float]] = []
        gen_ids: List[int] = []
        h_last_f: Optional[torch.Tensor] = None
        prev_h: Optional[torch.Tensor] = None
        saw_eos = False

        # Capture full router logits per layer on every generation step to feed real AccGhostMonitor
        _bb, layers = _get_text_backbone_and_layers(model)
        cur_step_logits: Dict[int, torch.Tensor] = {}
        hook_handles = []
        for l_idx, layer in enumerate(layers):
            gate = getattr(getattr(layer, "mlp", None), "gate", None)
            if gate is None:
                continue

            def _mk_hook(li: int, g_mod: torch.nn.Module):
                def _hk(_m: torch.nn.Module, inp: Tuple[torch.Tensor, ...], _out: Any) -> None:
                    hs = inp[0].detach()
                    last_hs = hs[:, -1:, :] if hs.ndim == 3 else hs[-1:, :]
                    cur_step_logits[li] = F.linear(last_hs.float(), g_mod.weight.detach().float()).squeeze(0).cpu()
                return _hk

            hook_handles.append(gate.register_forward_hook(_mk_hook(l_idx, gate)))

        try:
            with apply_pre_topk_router_mask(model, kept_map, num_experts=num_experts):
                with torch.no_grad():
                    cur_ids = input_ids
                    cur_mask = attn_mask
                    past = None
                    for _step_i in range(max_new):
                        cur_step_logits.clear()
                        backbone, _ = _get_text_backbone_and_layers(model)
                        out_bb = backbone(
                            input_ids=cur_ids,
                            attention_mask=cur_mask,
                            past_key_values=past,
                            use_cache=True,
                            return_dict=True,
                        )
                        past = out_bb.past_key_values
                        step_h = out_bb.last_hidden_state[:, -1:, :]
                        if h_last_f is None:
                            h_last_f = step_h[0, 0].float().cpu()
                        step_logits = F.linear(step_h[:, 0, :].to(lm_w.dtype), lm_w).float()
                        probs = torch.softmax(step_logits, dim=-1)
                        ent = float((-(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1)).item())
                        omp = float((1.0 - probs.max(dim=-1).values).item())
                        next_tok = torch.argmax(step_logits, dim=-1, keepdim=True)
                        mtp_kl_v = _compute_real_step_mtp_kl(model, lm_w, step_h, step_logits, next_tok, prev_h)
                        prev_h = step_h[:, 0, :].detach()

                        # Per-layer fact & calc ghost mass at this generation token
                        fm_step: Dict[int, float] = {}
                        cm_step: Dict[int, float] = {}
                        rm_step: Dict[str, float] = {}
                        for li, r_lg in cur_step_logits.items():
                            r_pr = torch.softmax(r_lg.reshape(-1, r_lg.shape[-1]), dim=-1)[-1]
                            spec = laminar_mask.layers[li]
                            fm = float(r_pr[spec.ghost_fact_experts].sum().item()) if spec.ghost_fact_experts else 0.0
                            cm = float(r_pr[spec.ghost_calc_experts].sum().item()) if spec.ghost_calc_experts else 0.0
                            fm_step[li] = round(fm, 6)
                            cm_step[li] = round(cm, 6)
                            rm_step[str(li)] = round(fm + cm, 6)

                        step_entropies.append(round(ent, 6))
                        step_one_minus_maxp.append(round(omp, 6))
                        step_mtp_kls.append(round(mtp_kl_v, 6))
                        step_layer_fact_mass.append(fm_step)
                        step_layer_calc_mass.append(cm_step)
                        step_router_mass_trace.append(rm_step)

                        tid = int(next_tok.item())
                        gen_ids.append(tid)
                        if eos_id is not None and tid == int(eos_id):
                            saw_eos = True
                            break
                        cur_ids = next_tok
                        cur_mask = torch.cat([cur_mask, torch.ones((1, 1), dtype=cur_mask.dtype, device=device)], dim=1)
        finally:
            for hh in hook_handles:
                hh.remove()

        decoded = tok.decode(gen_ids, skip_special_tokens=True)
        truncated = (len(gen_ids) >= max_new) and (not saw_eos)
        correct = grade_d_split_item(item, decoded)
        item_id = str(item.get("orig_id") or item.get("item_id") or "")
        y_err = 0 if correct else 1
        parent_ok = parent_correct_by_id.get(item_id)
        y_excised_err = 1 if (y_err == 1 and parent_ok is True) else (0 if parent_ok is not None else y_err)

        # Peak per-layer fact/calc mass across all generated tokens for threshold fitting
        per_layer_fact_peak = {
            li: round(max((sm.get(li, 0.0) for sm in step_layer_fact_mass), default=0.0), 6)
            for li in range(num_layers)
        }
        per_layer_calc_peak = {
            li: round(max((sm.get(li, 0.0) for sm in step_layer_calc_mass), default=0.0), 6)
            for li in range(num_layers)
        }
        h_row = h_last_f if h_last_f is not None else torch.zeros(64)
        stride = max(1, h_row.numel() // 64)
        h_feat = [round(float(x), 5) for x in h_row[::stride][:64].tolist()]

        rec: Dict[str, Any] = {
            "item_id": item_id,
            "domain": str(item.get("domain", "")),
            "prompt_text": prompt_raw,
            "y_err": y_err,
            "y_excised_err": int(y_excised_err),
            "correct": bool(correct),
            "truncated": bool(truncated),
            "token_entropy": round(float(np.mean(step_entropies)) if step_entropies else 0.0, 6),
            "one_minus_max_prob": round(float(np.mean(step_one_minus_maxp)) if step_one_minus_maxp else 0.0, 6),
            "mtp_kl": round(float(np.mean(step_mtp_kls)) if step_mtp_kls else 0.0, 6),
            "per_layer_fact_mass": per_layer_fact_peak,
            "per_layer_calc_mass": per_layer_calc_peak,
            "step_layer_fact_mass": step_layer_fact_mass,
            "step_layer_calc_mass": step_layer_calc_mass,
            "hidden_features": h_feat,
            # Populated once thresholds & quorum are fitted on d_fit / d_tune_quorum:
            "ghost_score": 0.0,
            "ghost_quorum_fired": False,
        }
        tx_row: Dict[str, Any] = {
            "item_id": item_id,
            "domain": str(item.get("domain", "")),
            "prompt_ids": prompt_ids_list,
            "generated_ids": gen_ids,
            "decoded_text": decoded,
            "observations": [],
            "trigger_positions": [],
            "trigger_layers": [],
            "firing_positions": [],
            "per_step_router_mass": step_router_mass_trace,
            "per_step_entropy": step_entropies,
            "per_step_one_minus_max_prob": step_one_minus_maxp,
            "per_step_mtp_kl": step_mtp_kls,
            "token_entropy": rec["token_entropy"],
            "one_minus_max_prob": rec["one_minus_max_prob"],
            "mtp_kl": rec["mtp_kl"],
            "model_emitted_token_count": len(gen_ids),
            "y_err": y_err,
            "y_excised_err": int(y_excised_err),
            "correct": bool(correct),
            "truncated": bool(truncated),
        }
        return rec, tx_row

    for split_name, rows in splits.items():
        recs: List[Dict[str, Any]] = []
        txs: List[Dict[str, Any]] = []
        for item in rows:
            rec, tx_row = _run_one_item(item)
            recs.append(rec)
            txs.append(tx_row)
        split_records[split_name] = recs
        split_tx_rows[split_name] = txs

    # Fit per-layer (tau_fact, tau_calc) strictly on d_fit to y_err & tune quorum >= 2 on d_tune_quorum
    thr_path = out_dir / f"calibrated_error_thresholds_{arm}.json"
    y_fit_vals = [r["y_err"] for r in split_records["d_fit"]]
    if len(set(y_fit_vals)) < 2:
        # Degenerate tiny smoke fallback: still produce schema-valid thresholds with real router SHA-256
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

    # Validate saved threshold file via strict Step 3.2 loader and instantiate real AccGhostMonitor
    _validated_thr = load_validated_ghost_thresholds(thr_path, expected_router_weights_sha256=router_sha256)
    monitor = AccGhostMonitor.from_threshold_file(
        laminar_mask,
        thr_path,
        expected_router_weights_sha256=router_sha256,
    )

    # Replay every generated step through the REAL AccGhostMonitor quorum to score ghost_quorum_fired & ghost_score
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
                        monitor._step_fact_mass[li] = float(fm_s.get(li, 0.0))
                        monitor._step_calc_mass[li] = float(cm_s.get(li, 0.0))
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
                line = json.dumps(tx_row, ensure_ascii=False) + "\n"
                jfh.write(line)
                gz_fh.write(line)

        verify_transcript_receipts(jsonl_path, min_prompts=min(20, len(split_tx_rows[split_name])))
        transcript_paths[split_name] = str(jsonl_path)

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
    summary = {
        "schema": "armstrong_phase6a_detector_shootout_v2",
        "timestamp_utc": utc_now_iso(),
        "evidence_class": ev_class,
        "actual_param_count": int(sum(p.numel() for p in model.parameters())),
        "sample_size_n": len(split_records["d_test"]),
        "token_cap": int(max_new),
        "arm": arm,
        "router_weights_sha256": router_sha256,
        "calibrated_thresholds_path": str(thr_path),
        "tuned_quorum_min_trigger_layers": int(_validated_thr["min_trigger_layers"]),
        "transcript_receipts_verified": True,
        "transcript_paths": transcript_paths,
        "s1_fired": bool(s1_res.get("s1_triggered", True)),
        "s1_decision": s1_res,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    validate_evidence_record(summary)
    atomic_write_json(out_dir / f"detector_shootout_{arm}_summary.json", summary)
    return summary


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
