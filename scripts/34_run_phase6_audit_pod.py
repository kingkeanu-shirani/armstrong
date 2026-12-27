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

from armstrong.eval_harness import evaluate_heldout_perplexity_and_kl
from armstrong.integrity import validate_evidence_record
from armstrong.rsi.ring0_evaluator import Ring0Evaluator, verify_integrity
from armstrong.runtime.live_decoder import passive_moe_prefill_skip
from armstrong.subcortical.roc_calibration import (
    compute_aurc,
    evaluate_error_detection_three_way,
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
    seed: int = 2027,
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
    """Model-only grader for D_fit/D_tune_quorum/D_test items (Issues 2.1, 2.3)."""
    clean = Ring0Evaluator._strip_obs_and_think(decoded_text)
    if not clean or "<ABSTAIN>" in clean.upper():
        return False
    dom = str(item.get("domain", "")).lower()
    target = str(item.get("target") or item.get("answer") or "").strip()
    if dom in ("math", "gsm", "gsm_symbolic", "arith"):
        pred = Ring0Evaluator._extract_final_or_boxed(clean)
        if not pred or not target:
            return False
        import sympy as sp

        try:
            p_s = Ring0Evaluator._normalize_latex_math(pred)
            g_s = Ring0Evaluator._normalize_latex_math(target)
            if p_s and g_s:
                return bool(
                    p_s.lower() == g_s.lower()
                    or sp.simplify(sp.sympify(p_s.replace("^", "**")) - sp.sympify(g_s.replace("^", "**"))) == 0
                )
        except Exception:
            return False
        return False
    if dom in ("fact", "trivia"):
        pred = Ring0Evaluator._extract_final_or_boxed(clean)
        p_norm = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", pred.lower())).strip()
        aliases = item.get("aliases") or []
        accepted = {
            re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", str(a).lower())).strip()
            for a in [target, *aliases]
        }
        accepted.discard("")
        return bool(p_norm and p_norm in accepted)
    if dom == "code":
        code_str = Ring0Evaluator._extract_python_code(clean)
        test_code = str(item.get("test_code") or item.get("test") or "")
        if not test_code:
            test_list = item.get("assertions") or item.get("test_list") or []
            test_code = "\n".join(str(t) for t in test_list) if isinstance(test_list, list) else str(test_list)
        return Ring0Evaluator._run_sandboxed_code_tests(
            code_str, test_code, entry_point=str(item.get("entry_point") or "")
        )
    if dom == "arc":
        pred = Ring0Evaluator._extract_final_or_boxed(clean) or clean
        try:
            p_obj = json.loads(pred)
            t_obj = json.loads(target) if isinstance(target, str) else target
            return p_obj == t_obj
        except Exception:
            return re.sub(r"\s+", "", pred) == re.sub(r"\s+", "", target)
    return False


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

    vault_manifest_path = _REPO_ROOT / "artifacts/provenance/vault_v2_salted_manifest.json"
    vault_spec = json.loads(vault_manifest_path.read_text(encoding="utf-8"))
    vdir = Path(args.vault_dir)
    vault_checks: Dict[str, Any] = {}
    if not is_smoke or vdir.is_dir():
        salt_bytes = str(vault_spec["salt"]).encode("utf-8")
        for part, spec in vault_spec.get("partitions", {}).items():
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
            arm_fingerprint=f"phase6a_{arm}",
            vault_dir=Path(args.vault_dir),
            key_file=Path(args.vault_key_file),
            transcript_pubkey_path=_REPO_ROOT / "artifacts/provenance/vault_v2_transcript_pubkey.pem",
            encrypted_transcript_out=enc_tx_out,
            allow_offline_fallback=False,
            runtime_profile={
                "arm": arm,
                "enable_thinking": False,
                "max_new_tokens": int(args.max_new_tokens),
                "gen_batch_size": int(args.gen_batch_size),
            },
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


def run_substage_6a_detector_shootout(args: argparse.Namespace) -> Dict[str, Any]:
    """Single closed-book generation pass on D_fit/D_tune_quorum/D_test capturing y_err and all signals (S1)."""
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
            "d_fit": [{"orig_id": f"f{i}", "domain": "math", "prompt": f"What is {i}+{i}?", "target": str(2 * i)} for i in range(6)],
            "d_tune_quorum": [{"orig_id": f"t{i}", "domain": "math", "prompt": f"What is {i}+1?", "target": str(i + 1)} for i in range(6)],
            "d_test": [{"orig_id": f"e{i}", "domain": "math", "prompt": f"What is {i}+2?", "target": str(i + 2)} for i in range(6)],
        }
        max_new = 8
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

    split_records: Dict[str, List[Dict[str, Any]]] = {}
    t0 = time.perf_counter()
    gen_bs = max(1, int(args.gen_batch_size))
    if hasattr(tok, "padding_side"):
        tok.padding_side = "left"
    eos_id = getattr(tok, "eos_token_id", None)
    pad_id = getattr(tok, "pad_token_id", None)

    def _run_detector_batch(batch_items: Sequence[Dict[str, Any]]) -> List[Tuple[Dict[str, Any], List[int], str]]:
        try:
            prompts_raw = [str(it.get("prompt") or it.get("text") or "") for it in batch_items]
            prompts_fmt = [format_uniform_chat_prompt(tok, p) for p in prompts_raw]
            enc = {k: v.to(device) for k, v in tok(prompts_fmt, return_tensors="pt", padding=True).items()}
            cur_bs, in_len = int(enc["input_ids"].shape[0]), int(enc["input_ids"].shape[1])

            # 1. Prompt forward pass with exact per-token, per-item masked excised router mass (zero cross-item mixing)
            tok_ex_cap: Dict[int, List[torch.Tensor]] = {}
            with apply_pre_topk_router_mask(
                model, kept_map, num_experts=num_experts, capture_per_token_excised_mass=tok_ex_cap
            ):
                with torch.no_grad():
                    fwd_h = _extract_backbone_hidden_states(model, enc["input_ids"], enc["attention_mask"])
                    # Under left-padding, index -1 is the exact final prompt token for EVERY item in the batch!
                    h_last_batch = fwd_h[:, -1, :]
                    lm_w = _get_lm_head_weight(model)
                    first_logits_batch = F.linear(h_last_batch.to(lm_w.dtype), lm_w).float()
                    first_probs_batch = torch.softmax(first_logits_batch, dim=-1)
                    ent_batch = (-(first_probs_batch * torch.log(first_probs_batch.clamp_min(1e-12))).sum(dim=-1)).cpu().tolist()
                    omp_batch = (1.0 - first_probs_batch.max(dim=-1).values).cpu().tolist()
                    h_last_f = h_last_batch.float().cpu()

            # Compute exact per-item per-layer excised mass masked by attention_mask (padding excluded)
            attn_cpu = enc["attention_mask"].float().cpu()  # [cur_bs, in_len]
            attn_denom = attn_cpu.sum(dim=-1).clamp_min(1.0)
            per_item_layer_mass: List[Dict[str, float]] = [{} for _ in range(cur_bs)]
            for l_id, t_list in sorted(tok_ex_cap.items()):
                if not t_list:
                    continue
                t_vec = t_list[0]
                if t_vec.numel() == cur_bs * in_len:
                    m_2d = t_vec.view(cur_bs, in_len)
                    item_means = ((m_2d * attn_cpu).sum(dim=-1) / attn_denom).tolist()
                    for b_i in range(cur_bs):
                        per_item_layer_mass[b_i][str(l_id)] = round(float(item_means[b_i]), 6)

            # 2. Batched greedy generation under the same pre-topk router mask
            with apply_pre_topk_router_mask(model, kept_map, num_experts=num_experts):
                with torch.no_grad():
                    gen_out = model.generate(
                        **enc,
                        max_new_tokens=max_new,
                        do_sample=False,
                        pad_token_id=int(pad_id or 0),
                    )
            if torch.cuda.is_available():
                torch.cuda.synchronize()

            out_rows: List[Tuple[Dict[str, Any], List[int], str]] = []
            for b_i, item in enumerate(batch_items):
                raw_gen = gen_out[b_i, in_len:].tolist()
                gen_ids: List[int] = []
                saw_eos = False
                for tid in raw_gen:
                    if eos_id is not None and tid == int(eos_id):
                        gen_ids.append(tid)
                        saw_eos = True
                        break
                    gen_ids.append(tid)
                decoded = tok.decode(gen_ids, skip_special_tokens=True)
                truncated = (len(gen_ids) >= max_new) and (not saw_eos)
                correct = grade_d_split_item(item, decoded)
                l_means = per_item_layer_mass[b_i]
                ghost_score = round(float(np.mean(list(l_means.values()))), 6) if l_means else 0.0
                h_row = h_last_f[b_i]
                stride = max(1, h_row.numel() // 64)
                h_feat = [round(float(x), 5) for x in h_row[::stride][:64].tolist()]
                rec = {
                    "item_id": str(item.get("orig_id") or item.get("item_id") or ""),
                    "domain": str(item.get("domain", "")),
                    "prompt_text": prompts_raw[b_i],
                    "y_err": 0 if correct else 1,
                    "correct": bool(correct),
                    "truncated": bool(truncated),
                    "ghost_score": ghost_score,
                    "layer_excised_mass": l_means,
                    "token_entropy": round(float(ent_batch[b_i]), 6),
                    "one_minus_max_prob": round(float(omp_batch[b_i]), 6),
                    "mtp_kl": 0.0,
                    "hidden_features": h_feat,
                }
                out_rows.append((rec, gen_ids, decoded))
            return out_rows
        except torch.cuda.OutOfMemoryError:
            if len(batch_items) <= 1:
                raise
            torch.cuda.empty_cache()
            mid = max(1, len(batch_items) // 2)
            return _run_detector_batch(batch_items[:mid]) + _run_detector_batch(batch_items[mid:])

    for split_name, rows in splits.items():
        indexed = list(enumerate(rows))
        indexed_sorted = sorted(indexed, key=lambda pair: len(str(pair[1].get("prompt") or pair[1].get("text") or "")))
        results_by_orig_idx: Dict[int, Tuple[Dict[str, Any], List[int], str]] = {}
        for start in range(0, len(indexed_sorted), gen_bs):
            chunk_pairs = indexed_sorted[start : start + gen_bs]
            chunk_out = _run_detector_batch([p[1] for p in chunk_pairs])
            for (orig_i, _item), row_tup in zip(chunk_pairs, chunk_out):
                results_by_orig_idx[orig_i] = row_tup

        recs: List[Dict[str, Any]] = []
        gz_path = out_dir / f"detector_{arm}_{split_name}_transcripts.jsonl.gz"
        with gzip.open(gz_path, "wt", encoding="utf-8") as gz_fh:
            for orig_i in range(len(rows)):
                rec, gen_ids, decoded = results_by_orig_idx[orig_i]
                recs.append(rec)
                tx_row = dict(rec)
                tx_row.pop("hidden_features", None)
                tx_row["generated_ids"] = gen_ids
                tx_row["decoded_text"] = decoded
                gz_fh.write(json.dumps(tx_row, ensure_ascii=False) + "\n")
        split_records[split_name] = recs

    # Freeze quorum threshold strictly on D_tune_quorum (<=5% FAR on correctly answered math/code/ARC)
    tune_benign = [
        r["ghost_score"]
        for r in split_records["d_tune_quorum"]
        if r["correct"] and r["domain"].lower() in ("math", "code", "arc")
    ]
    quorum_thr = float(np.quantile(tune_benign, 0.95)) if tune_benign else 1.0
    for r in split_records["d_test"]:
        r["quorum_fired"] = bool(r["ghost_score"] > quorum_thr)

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
        "schema": "armstrong_phase6a_detector_shootout_v1",
        "timestamp_utc": utc_now_iso(),
        "evidence_class": ev_class,
        "actual_param_count": int(sum(p.numel() for p in model.parameters())),
        "sample_size_n": len(split_records["d_test"]),
        "token_cap": int(max_new),
        "arm": arm,
        "frozen_quorum_threshold_on_d_tune": round(quorum_thr, 6),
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
        arm_fingerprint=f"phase6b_{arm}",
        vault_dir=Path(args.vault_dir),
        key_file=Path(args.vault_key_file),
        transcript_pubkey_path=_REPO_ROOT / "artifacts/provenance/vault_v2_transcript_pubkey.pem",
        encrypted_transcript_out=enc_tx_out,
        allow_offline_fallback=False,
        runtime_profile={
            "arm": arm,
            "enable_thinking": False,
            "max_new_tokens": int(args.max_new_tokens),
            "nf4": bool(args.load_in_4bit_nf4),
            "gen_batch_size": int(args.gen_batch_size),
        },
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
    s2_nll_ci = paired_bootstrap_mean_diff_ci(rand_mean_nll, win_nll, num_bootstrap=10_000, seed=2027)

    s2_acc_ci: Optional[Dict[str, Any]] = None
    s2_vault_evaluated = False
    if args.vault_v2a_paired_json and Path(args.vault_v2a_paired_json).is_file():
        vp = json.loads(Path(args.vault_v2a_paired_json).read_text(encoding="utf-8"))
        if vp.get("winner_outcomes") and vp.get("random_outcomes"):
            s2_acc_ci = paired_bootstrap_mean_diff_ci(
                vp["winner_outcomes"], vp["random_outcomes"], num_bootstrap=10_000, seed=2027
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
