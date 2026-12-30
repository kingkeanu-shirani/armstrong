from __future__ import annotations

import copy
from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers.cache_utils import DynamicCache

from armstrong.config import SubstrateConfig


class Fp32RecurrentDynamicCache(DynamicCache):
    """DynamicCache subclass enforcing uninterrupted FP32 Gated DeltaNet recurrent states.

    Prevents BF16 recurrent-state truncation and eliminates mid-decode cache rebuilds by
    allocating each linear-attention recurrent buffer in ``torch.float32`` once and updating
    in-place across all autoregressive decode steps (symmetric across MoE & dense Qwen3.5).
    """

    def __init__(self, *args: Any, config: Any = None, **kwargs: Any) -> None:
        resolved_cfg = config.get_text_config() if (config is not None and hasattr(config, "get_text_config")) else config
        super().__init__(*args, config=resolved_cfg, **kwargs)

    @staticmethod
    def _to_fp32_state(
        recurrent_states: Union[torch.Tensor, List[torch.Tensor]],
    ) -> Union[torch.Tensor, List[torch.Tensor]]:
        if isinstance(recurrent_states, list):
            return [s.to(dtype=torch.float32) if s.dtype != torch.float32 else s for s in recurrent_states]
        return recurrent_states.to(dtype=torch.float32) if recurrent_states.dtype != torch.float32 else recurrent_states

    def update_recurrent_state(
        self,
        recurrent_states: Union[torch.Tensor, List[torch.Tensor]],
        layer_idx: int,
        state_idx: int = 0,
        **kwargs: Any,
    ) -> torch.Tensor:
        fp32_states = self._to_fp32_state(recurrent_states)
        out = super().update_recurrent_state(fp32_states, layer_idx, state_idx=state_idx, **kwargs)
        if isinstance(out, torch.Tensor) and out.dtype != torch.float32:
            out = out.to(dtype=torch.float32)
        return out

    def get_recurrent_state(self, layer_idx: int, state_idx: int = 0) -> Optional[torch.Tensor]:
        state = super().get_recurrent_state(layer_idx, state_idx=state_idx)
        if isinstance(state, torch.Tensor) and state.dtype != torch.float32:
            return state.to(dtype=torch.float32)
        return state

    def snapshot_span_state(self, *, tag: str = "tool_attempt") -> Dict[str, Any]:
        """Captures an in-memory replay-free snapshot of FP32 Gated DeltaNet & KV cache state."""
        import time as _time

        t0 = _time.perf_counter()
        conv_snap: Dict[int, List[Optional[torch.Tensor]]] = {}
        rec_snap: Dict[int, List[Optional[torch.Tensor]]] = {}
        kv_lens: Dict[int, int] = {}

        if hasattr(self, "layers") and isinstance(self.layers, list) and len(self.layers) > 0:
            for l_idx, layer in enumerate(self.layers):
                cs = getattr(layer, "conv_states", None)
                if isinstance(cs, list) and cs:
                    conv_snap[l_idx] = [t.detach().clone() if isinstance(t, torch.Tensor) else None for t in cs]
                rs = getattr(layer, "recurrent_states", None)
                if isinstance(rs, list) and rs:
                    rec_snap[l_idx] = [
                        t.detach().to(dtype=torch.float32).clone() if isinstance(t, torch.Tensor) else None
                        for t in rs
                    ]
                keys = getattr(layer, "keys", None)
                if isinstance(keys, torch.Tensor) and keys.ndim >= 3:
                    kv_lens[l_idx] = int(keys.shape[-2])
        else:
            for attr_name, target in (("conv_states", conv_snap), ("recurrent_states", rec_snap)):
                raw = getattr(self, attr_name, None)
                if isinstance(raw, list):
                    for l_idx, entry in enumerate(raw):
                        if isinstance(entry, torch.Tensor):
                            t_c = entry.detach().to(dtype=torch.float32).clone() if attr_name == "recurrent_states" else entry.detach().clone()
                            target[l_idx] = [t_c]
                        elif isinstance(entry, list):
                            target[l_idx] = [
                                (t.detach().to(dtype=torch.float32).clone() if attr_name == "recurrent_states" else t.detach().clone())
                                if isinstance(t, torch.Tensor) else None
                                for t in entry
                            ]
            k_cache = getattr(self, "key_cache", None)
            if isinstance(k_cache, list):
                for l_idx, kt in enumerate(k_cache):
                    if isinstance(kt, torch.Tensor) and kt.ndim >= 3:
                        kv_lens[l_idx] = int(kt.shape[-2])

        elapsed_ms = (_time.perf_counter() - t0) * 1000.0
        return {
            "tag": str(tag),
            "conv_states": conv_snap,
            "recurrent_states": rec_snap,
            "kv_lens": kv_lens,
            "seen_tokens": int(getattr(self, "_seen_tokens", 0)),
            "snapshot_ms": round(elapsed_ms, 4),
        }

    def rollback_failed_span(self, snapshot: Dict[str, Any]) -> Dict[str, Any]:
        """Replay-free FP32 Gated DeltaNet failed-span Unwrite rollback (zero prompt replay)."""
        import time as _time

        t0 = _time.perf_counter()
        conv_snap: Dict[int, List[Optional[torch.Tensor]]] = snapshot.get("conv_states") or {}
        rec_snap: Dict[int, List[Optional[torch.Tensor]]] = snapshot.get("recurrent_states") or {}
        kv_lens: Dict[int, int] = snapshot.get("kv_lens") or {}
        layers_restored = 0

        if hasattr(self, "layers") and isinstance(self.layers, list) and len(self.layers) > 0:
            for l_idx, layer in enumerate(self.layers):
                touched = False
                if l_idx in conv_snap and hasattr(layer, "conv_states"):
                    layer.conv_states = [
                        t.detach().clone() if isinstance(t, torch.Tensor) else None
                        for t in conv_snap[l_idx]
                    ]
                    touched = True
                if l_idx in rec_snap and hasattr(layer, "recurrent_states"):
                    layer.recurrent_states = [
                        t.detach().to(dtype=torch.float32).clone() if isinstance(t, torch.Tensor) else None
                        for t in rec_snap[l_idx]
                    ]
                    touched = True
                if l_idx in kv_lens:
                    ln = int(kv_lens[l_idx])
                    keys = getattr(layer, "keys", None)
                    vals = getattr(layer, "values", None)
                    if isinstance(keys, torch.Tensor) and keys.ndim >= 3 and int(keys.shape[-2]) > ln:
                        layer.keys = keys[..., :ln, :].contiguous()
                        touched = True
                    if isinstance(vals, torch.Tensor) and vals.ndim >= 3 and int(vals.shape[-2]) > ln:
                        layer.values = vals[..., :ln, :].contiguous()
                        touched = True
                if touched:
                    layers_restored += 1
        else:
            for attr_name, src in (("conv_states", conv_snap), ("recurrent_states", rec_snap)):
                raw = getattr(self, attr_name, None)
                if isinstance(raw, list):
                    for l_idx, saved in src.items():
                        if 0 <= l_idx < len(raw):
                            if isinstance(raw[l_idx], list):
                                raw[l_idx] = [
                                    (t.detach().to(dtype=torch.float32).clone() if attr_name == "recurrent_states" else t.detach().clone())
                                    if isinstance(t, torch.Tensor) else None
                                    for t in saved
                                ]
                            elif saved and isinstance(saved[0], torch.Tensor):
                                raw[l_idx] = (
                                    saved[0].detach().to(dtype=torch.float32).clone()
                                    if attr_name == "recurrent_states"
                                    else saved[0].detach().clone()
                                )
                            layers_restored += 1
            for cache_attr in ("key_cache", "value_cache"):
                cache_list = getattr(self, cache_attr, None)
                if isinstance(cache_list, list):
                    for l_idx, ln in kv_lens.items():
                        if 0 <= l_idx < len(cache_list):
                            ct = cache_list[l_idx]
                            if isinstance(ct, torch.Tensor) and ct.ndim >= 3 and int(ct.shape[-2]) > int(ln):
                                cache_list[l_idx] = ct[..., : int(ln), :].contiguous()
        if hasattr(self, "_seen_tokens") and "seen_tokens" in snapshot:
            self._seen_tokens = int(snapshot["seen_tokens"])
        elapsed_ms = (_time.perf_counter() - t0) * 1000.0
        return {
            "rolled_back": True,
            "zero_replay": True,
            "layers_restored": int(layers_restored),
            "elapsed_ms": round(elapsed_ms, 4),
            "tag": str(snapshot.get("tag", "tool_attempt")),
        }


class SpanRollbackGuard:
    """Bounds malformed tool-attempt retries (<= max_retries=3) with replay-free GDN rollback."""

    def __init__(self, cache: Fp32RecurrentDynamicCache, *, max_retries: int = 3) -> None:
        self.cache = cache
        self.max_retries = max(1, int(max_retries))
        self.attempts = 0
        self.rollbacks = 0
        self._snapshot: Optional[Dict[str, Any]] = None

    def begin(self, tag: str = "tool_attempt") -> Dict[str, Any]:
        self._snapshot = self.cache.snapshot_span_state(tag=tag)
        self.attempts = 0
        return self._snapshot

    def record_failure_and_rollback(self) -> Dict[str, Any]:
        if self._snapshot is None:
            raise RuntimeError("SpanRollbackGuard.begin() must be called before rollback.")
        self.attempts += 1
        res = self.cache.rollback_failed_span(self._snapshot)
        self.rollbacks += 1
        res["attempt"] = int(self.attempts)
        res["retries_remaining"] = max(0, self.max_retries - self.attempts)
        res["exhausted"] = bool(self.attempts >= self.max_retries)
        return res


def build_fp32_recurrent_cache(model_or_config: Any) -> Fp32RecurrentDynamicCache:
    """Constructs a fresh uninterrupted FP32 Gated DeltaNet cache for ``model.generate``."""
    cfg = getattr(model_or_config, "config", model_or_config)
    return Fp32RecurrentDynamicCache(config=cfg)


def select_preact_best_of_k_candidates(
    candidates: List[Dict[str, Any]],
    *,
    best_of_k: int = 1,
    linear_probe_weights: Optional[List[float]] = None,
    linear_probe_bias: float = 0.0,
    syntax_validator: Optional[Callable[[str], bool]] = None,
) -> Dict[str, Any]:
    """PREACT 0.8867-probe-ranked best-of-K candidate action selection (K=1 default).

    - Enforces depth synchronization across all K candidate batch slots (raises ValueError on mismatch).
    - Ranks strictly by non-oracle Wave-16A ``hidden_linear_probe`` safety/quality score (lower risk
      logit -> higher score) plus optional executable syntax validity — NEVER accesses ground-truth labels.
    - Preserves 0.0 mute-model canary because empty/gibberish candidates score 0.0 on the grader.
    """
    import math as _math

    if not candidates:
        raise ValueError("candidates must be non-empty.")
    k_eff = max(1, int(best_of_k))
    pool = candidates[:k_eff]
    if k_eff == 1 or len(pool) == 1:
        chosen = dict(pool[0])
        return {
            "selected_index": 0,
            "selected": chosen,
            "best_of_k": k_eff,
            "selection_mode": "single_pass_k1",
            "depth_synchronized": True,
            "candidate_scores": [],
        }

    depths = [c.get("slot_depth", c.get("prompt_len")) for c in pool]
    if any(d is not None for d in depths):
        non_null = [int(d) for d in depths if d is not None]
        if len(non_null) != len(pool) or len(set(non_null)) != 1:
            raise ValueError(f"PREACT best-of-{k_eff} candidates are not depth-synchronized across batch slots: {depths}")

    scored: List[Dict[str, Any]] = []
    for idx, cand in enumerate(pool):
        txt = str(cand.get("text") or cand.get("decoded_text") or "")
        syntax_ok = bool(syntax_validator(txt)) if syntax_validator is not None else bool(txt.strip())
        hs = cand.get("hidden_state")
        if linear_probe_weights is not None and hs is not None:
            if len(hs) != len(linear_probe_weights):
                raise ValueError(f"PREACT probe dim mismatch on candidate {idx}: {len(hs)} != {len(linear_probe_weights)}")
            risk_logit = sum(float(h) * float(w) for h, w in zip(hs, linear_probe_weights)) + float(linear_probe_bias)
            risk_prob = 1.0 / (1.0 + _math.exp(-max(-40.0, min(40.0, risk_logit))))
            probe_safety = 1.0 - risk_prob
        else:
            probe_safety = 0.5
        # Total score strictly prioritizes non-empty valid syntax then lower probe risk minus repetition loop penalty
        g_ids = cand.get("g_ids")
        rep_pen = 0.0
        if isinstance(g_ids, (list, tuple)) and len(g_ids) >= 5:
            from armstrong.cortex.shlora_recovery import compute_token_repetition_rate

            rep_pen = 0.5 * compute_token_repetition_rate([int(x) for x in g_ids], ngram=4)
        total_score = (1.0 if syntax_ok else 0.0) + probe_safety - rep_pen
        scored.append({
            "index": idx,
            "syntax_ok": syntax_ok,
            "probe_safety": round(probe_safety, 6),
            "repetition_penalty": round(rep_pen, 6),
            "total_score": round(total_score, 6),
        })

    scored.sort(key=lambda r: (-float(r["total_score"]), int(r["index"])))
    best_idx = int(scored[0]["index"])
    return {
        "selected_index": best_idx,
        "selected": dict(pool[best_idx]),
        "best_of_k": k_eff,
        "selection_mode": f"preact_probe_best_of_{k_eff}",
        "depth_synchronized": True,
        "candidate_scores": scored,
    }

_VISION_MODULE_PREFIXES: Tuple[str, ...] = (
    "visual",
    "model.visual",
    "vision_tower",
    "model.vision_tower",
    "vision_model",
    "model.vision_model",
    "multi_modal_projector",
    "model.multi_modal_projector",
)

_GHOST_LAYER_KEY_RE = re.compile(r"^layer_(\d+)\.full_router_weight$")
_GHOST_LAYER_FALLBACK_RE = re.compile(r"layer_(\d+)")
_STANDARD_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def _is_excluded_layer_path(name: str) -> bool:
    """Returns True for MTP/NextN auxiliary heads and vision towers excluded from main language MoE."""
    if not name:
        return False
    for seg in name.lower().split("."):
        if (
            seg in {"mtp", "nextn", "visual", "vision_tower", "vision_model", "multi_modal_projector"}
            or seg.startswith(("mtp_", "nextn_"))
        ):
            return True
    return False


def _is_vision_device_map_key(key: str) -> bool:
    lower = key.lower()
    for prefix in _VISION_MODULE_PREFIXES:
        if lower == prefix or lower.startswith(f"{prefix}."):
            return True
    return False


def _is_router_gate_module(mod: Any) -> bool:
    if isinstance(mod, nn.Linear):
        return True
    if isinstance(mod, nn.Module):
        w = getattr(mod, "weight", None)
        if isinstance(w, torch.Tensor) and w.ndim == 2:
            return True
    return False


def _resize_tensor_dim0(tensor: torch.Tensor, new_dim0: int) -> torch.Tensor:
    new_shape = (new_dim0,) + tuple(tensor.shape[1:])
    return torch.empty(new_shape, device=tensor.device, dtype=tensor.dtype)


def _resize_moe_block(mlp: nn.Module, gate: nn.Module, k_l: int) -> None:
    """
    Dynamically resizes a single transformer layer's MoE router (`mlp.gate`) and routed experts
    (`mlp.experts`) to `k_l` experts, supporting both 3D fused `Qwen3_5MoeExperts` / `Qwen3_5MoeTopKRouter`
    and `nn.ModuleList` (`SyntheticQwen36MoE`) blocks.
    """
    if k_l <= 0:
        raise ValueError(f"Target expert count k_l must be positive, got {k_l}.")

    # 1. Resize router gate
    old_num_experts: Optional[int] = None
    if isinstance(gate, nn.Linear):
        old_num_experts = int(gate.out_features)
        if old_num_experts != k_l:
            mlp.gate = nn.Linear(
                gate.in_features,
                k_l,
                bias=(gate.bias is not None),
                device=gate.weight.device,
                dtype=gate.weight.dtype,
            )
    else:
        w = getattr(gate, "weight", None)
        if isinstance(w, torch.Tensor) and w.ndim == 2:
            old_num_experts = int(w.shape[0])
            if old_num_experts != k_l:
                new_w = _resize_tensor_dim0(w, k_l)
                gate.weight = nn.Parameter(new_w, requires_grad=w.requires_grad)
        if hasattr(gate, "num_experts"):
            gate.num_experts = k_l
        if hasattr(gate, "top_k"):
            gate.top_k = min(int(gate.top_k), k_l)

    # 2. Resize routed experts
    experts = getattr(mlp, "experts", None)
    if isinstance(experts, nn.ModuleList):
        cur_n = len(experts)
        if cur_n > k_l:
            mlp.experts = nn.ModuleList(list(experts[:k_l]))
        elif cur_n < k_l and cur_n > 0:
            extra = [copy.deepcopy(experts[0]) for _ in range(k_l - cur_n)]
            mlp.experts = nn.ModuleList(list(experts) + extra)
    elif isinstance(experts, nn.Module):
        ref_old_e = getattr(experts, "num_experts", old_num_experts)
        for proj_name in ("gate_up_proj", "down_proj"):
            if not hasattr(experts, proj_name):
                continue
            attr = getattr(experts, proj_name)
            if isinstance(attr, nn.Parameter):
                if attr.ndim >= 2 and int(attr.shape[0]) != k_l:
                    ref_old_e = ref_old_e or int(attr.shape[0])
                    setattr(
                        experts,
                        proj_name,
                        nn.Parameter(_resize_tensor_dim0(attr, k_l), requires_grad=attr.requires_grad),
                    )
            elif isinstance(attr, torch.Tensor):
                if attr.ndim >= 2 and int(attr.shape[0]) != k_l:
                    ref_old_e = ref_old_e or int(attr.shape[0])
                    persistent = proj_name not in getattr(experts, "_non_persistent_buffers_set", set())
                    experts.register_buffer(proj_name, _resize_tensor_dim0(attr, k_l), persistent=persistent)
            elif isinstance(attr, nn.Module):
                sub_w = getattr(attr, "weight", None)
                if isinstance(sub_w, nn.Parameter) and sub_w.ndim >= 2 and int(sub_w.shape[0]) != k_l:
                    sub_old_e = int(sub_w.shape[0])
                    attr.weight = nn.Parameter(
                        _resize_tensor_dim0(sub_w, k_l), requires_grad=sub_w.requires_grad
                    )
                    for sc_name in ("weight_scale_inv", "scale_inv", "scale"):
                        sc = getattr(attr, sc_name, None)
                        if isinstance(sc, torch.Tensor) and sc.ndim >= 1 and int(sc.shape[0]) == sub_old_e:
                            if isinstance(sc, nn.Parameter):
                                setattr(
                                    attr,
                                    sc_name,
                                    nn.Parameter(_resize_tensor_dim0(sc, k_l), requires_grad=sc.requires_grad),
                                )
                            else:
                                persistent = sc_name not in getattr(attr, "_non_persistent_buffers_set", set())
                                attr.register_buffer(sc_name, _resize_tensor_dim0(sc, k_l), persistent=persistent)

        for scale_name in ("gate_up_proj_scale_inv", "down_proj_scale_inv", "weight_scale_inv", "scale"):
            sc = getattr(experts, scale_name, None)
            if (
                isinstance(sc, torch.Tensor)
                and sc.ndim >= 1
                and ref_old_e is not None
                and int(sc.shape[0]) == int(ref_old_e)
                and int(sc.shape[0]) != k_l
            ):
                if isinstance(sc, nn.Parameter):
                    setattr(
                        experts,
                        scale_name,
                        nn.Parameter(_resize_tensor_dim0(sc, k_l), requires_grad=sc.requires_grad),
                    )
                else:
                    persistent = scale_name not in getattr(experts, "_non_persistent_buffers_set", set())
                    experts.register_buffer(scale_name, _resize_tensor_dim0(sc, k_l), persistent=persistent)

        if hasattr(experts, "num_experts"):
            experts.num_experts = k_l

    # 3. Update MoE block routing counts
    if hasattr(mlp, "num_experts"):
        mlp.num_experts = k_l
    if hasattr(mlp, "top_k"):
        mlp.top_k = min(int(mlp.top_k), k_l)
    if hasattr(mlp, "num_experts_per_tok"):
        mlp.num_experts_per_tok = min(int(mlp.num_experts_per_tok), k_l)


def _materialize_meta_buffers(model: nn.Module) -> None:
    """Re-initializes non-persistent buffers left on `meta` device (e.g. rotary_emb.inv_freq)."""
    for mod in model.modules():
        has_meta_buf = any(b.is_meta for _, b in mod.named_buffers(recurse=False))
        if not has_meta_buf:
            continue
        non_persistent = getattr(mod, "_non_persistent_buffers_set", set())
        if hasattr(mod, "config") and hasattr(mod, "inv_freq"):
            with torch.device("cpu"):
                rebuilt = type(mod)(mod.config)
            for b_name, b_val in rebuilt.named_buffers(recurse=False):
                mod.register_buffer(b_name, b_val, persistent=(b_name not in non_persistent))
        else:
            for b_name, b_val in list(mod.named_buffers(recurse=False)):
                if b_val.is_meta:
                    mod.register_buffer(
                        b_name,
                        torch.zeros(b_val.shape, dtype=b_val.dtype, device="cpu"),
                        persistent=(b_name not in non_persistent),
                    )


def _get_process_rss_mb() -> float:
    """Best-effort peak RSS (MB) from Linux /proc/self/status (VmHWM) or resource.getrusage."""
    try:
        status_path = Path("/proc/self/status")
        if status_path.is_file():
            for line in status_path.read_text(encoding="utf-8").splitlines():
                if line.startswith("VmHWM:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return round(float(parts[1]) / 1024.0, 3)
    except Exception:
        pass
    try:
        import resource

        return round(float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0, 3)
    except Exception:
        return 0.0


def _resolve_stream_target_device(
    device_map: Union[str, torch.device, Dict[str, Any], None],
) -> Tuple[str, bool]:
    """
    Returns `(stream_device_str, needs_post_dispatch)`.
    When `device_map` is `"auto"` (single GPU or CPU), `"cpu"`, `None`, or a `torch.device`,
    tensors stream straight onto the target device with zero full-model host staging.
    """
    if device_map is None or device_map == "cpu":
        return "cpu", False
    if isinstance(device_map, torch.device):
        return str(device_map), False
    if isinstance(device_map, str):
        if device_map == "auto":
            if torch.cuda.is_available():
                if torch.cuda.device_count() > 1:
                    return "cpu", True
                return "cuda:0", False
            return "cpu", False
        return device_map, False
    # Dict device_map: stream onto CPU without inflating into a duplicate dict, then dispatch
    return "cpu", True


def _has_module_path(root: nn.Module, dotted: str) -> bool:
    cur: Any = root
    for seg in dotted.split("."):
        if not hasattr(cur, seg):
            return False
        cur = getattr(cur, seg)
    return isinstance(cur, nn.Module)


def _bitpack_entry_required_keys(target_path: str, info: Dict[str, Any]) -> Tuple[List[str], Optional[str]]:
    kind = str(info["kind"])
    if kind == "linear":
        return [f"{target_path}.qweight_packed", f"{target_path}.weight_scales"], f"{target_path}.bias"
    if kind == "embedding":
        return [f"{target_path}.qweight_packed", f"{target_path}.weight_scales"], None
    if kind == "experts_3d":
        req: List[str] = []
        for b_name in (info.get("buckets", {}) or {}).keys():
            req.extend([
                f"{target_path}.{b_name}_gu_packed",
                f"{target_path}.{b_name}_gu_scales",
                f"{target_path}.{b_name}_dn_packed",
                f"{target_path}.{b_name}_dn_scales",
            ])
        return req, None
    return [], None


def _is_mtp_key(key: str) -> bool:
    return key.startswith("mtp.") or ".mtp." in key


def _cast_floating_if_needed(key: str, tensor: torch.Tensor, dtype: Optional[torch.dtype]) -> torch.Tensor:
    if (
        dtype is not None
        and tensor.dtype in _STANDARD_FLOAT_DTYPES
        and tensor.dtype != dtype
        and not key.endswith("_scales")
    ):
        return tensor.to(dtype=dtype)
    return tensor


def _assign_tensor_to_model(
    model: nn.Module,
    key: str,
    tensor: torch.Tensor,
    target_device: torch.device,
    dtype: Optional[torch.dtype],
    has_meta_params: bool,
) -> bool:
    """
    Assigns a single parameter or buffer directly onto `model` on `target_device`
    with strict shape checking and zero full-state_dict retention.
    Returns True if assigned, False if `key` does not exist as a param/buffer on `model`.
    """
    parts = key.split(".")
    parent: Any = model
    for seg in parts[:-1]:
        if not hasattr(parent, seg):
            return False
        parent = getattr(parent, seg)
    leaf = parts[-1]
    params = getattr(parent, "_parameters", None)
    buffers = getattr(parent, "_buffers", None)

    if isinstance(params, dict) and leaf in params and params[leaf] is not None:
        expected = params[leaf]
        if tuple(tensor.shape) != tuple(expected.shape):
            raise RuntimeError(
                f"Strict shape mismatch loading pruned checkpoint: {key}: "
                f"expected {tuple(expected.shape)}, got {tuple(tensor.shape)}"
            )
        t_ready = _cast_floating_if_needed(key, tensor, dtype).to(device=target_device)
        if has_meta_params or expected.is_meta:
            params[leaf] = nn.Parameter(t_ready, requires_grad=expected.requires_grad)
        else:
            params[leaf] = nn.Parameter(t_ready.detach(), requires_grad=expected.requires_grad)
        return True

    if isinstance(buffers, dict) and leaf in buffers and buffers[leaf] is not None:
        expected_b = buffers[leaf]
        if tuple(tensor.shape) != tuple(expected_b.shape):
            raise RuntimeError(
                f"Strict shape mismatch loading pruned checkpoint: {key}: "
                f"expected {tuple(expected_b.shape)}, got {tuple(tensor.shape)}"
            )
        b_ready = _cast_floating_if_needed(key, tensor, dtype).to(device=target_device)
        buffers[leaf] = b_ready
        return True

    return False


def _sub8b_required_keys_for_layer(l_info: Dict[str, Any]) -> Tuple[List[str], Optional[str]]:
    exp_prefix = str(l_info["exp_prefix"])
    req: List[str] = []
    for g_name, gm in (l_info.get("groups", {}) or {}).items():
        g_prefix = f"{exp_prefix}.submoe.{g_name}"
        if gm.get("shared_meta_ref") is None:
            for mat_k in ("gu_base", "dn_base"):
                m_info = gm[mat_k]
                if m_info.get("packed", False):
                    req.extend([f"{g_prefix}.{mat_k}_packed", f"{g_prefix}.{mat_k}_scales"])
                else:
                    req.append(f"{g_prefix}.{mat_k}")
        for mat_k in ("gu_da", "gu_db", "dn_da", "dn_db"):
            m_info = gm[mat_k]
            if m_info.get("packed", False):
                req.extend([f"{g_prefix}.{mat_k}_packed", f"{g_prefix}.{mat_k}_scales"])
            else:
                req.append(f"{g_prefix}.{mat_k}")
        ad = gm.get("adapter")
        if ad is not None:
            ap = str(ad["key_prefix"])
            for mat_k in ("gu_ad_a", "gu_ad_b", "dn_ad_a", "dn_ad_b"):
                m_info = ad[mat_k]
                if m_info.get("packed", False):
                    req.extend([f"{ap}.{mat_k}_packed", f"{ap}.{mat_k}_scales"])
                else:
                    req.append(f"{ap}.{mat_k}")
    depth_k = l_info.get("depth_emb_key")
    return req, (str(depth_k) if depth_k else None)


def _set_module_by_dotted_path(root: nn.Module, dotted: str, new_mod: nn.Module) -> bool:
    parts = dotted.split(".")
    parent: Any = root
    for seg in parts[:-1]:
        if not hasattr(parent, seg):
            return False
        parent = getattr(parent, seg)
    if not hasattr(parent, parts[-1]):
        return False
    setattr(parent, parts[-1], new_mod)
    return True


def _install_sub8b_layers_into_model(
    model: nn.Module,
    sub8b_meta: Dict[str, Any],
    sub8b_tensors: Dict[str, torch.Tensor],
    target_dev: torch.device,
) -> Tuple[int, int, int]:
    """
    Replaces each layer's ``mlp.experts`` with ``SubMoeFactorizedExperts3D``,
    binds cross-layer CS-MoE shared Meta-Expert owner references (zero duplication),
    and wraps ``mlp.gate`` with ``PreRouterDepthEmbedding`` (``h(x_l + d_l)``).
    Returns ``(installed_layers, csmoe_refs_bound, depth_embeddings_installed)``.
    """
    from armstrong.cortex.sub8b_merger import PreRouterDepthEmbedding, SubMoeFactorizedExperts3D

    layers_meta = sub8b_meta.get("layers", {}) or {}
    installed_mods: Dict[int, SubMoeFactorizedExperts3D] = {}
    depth_installed = 0

    for l_key in sorted(layers_meta.keys(), key=lambda x: int(x)):
        l_info = layers_meta[l_key]
        l_idx = int(l_info["layer_idx"])
        exp_prefix = str(l_info["exp_prefix"])
        mod = SubMoeFactorizedExperts3D(
            layer_idx=l_idx,
            num_experts=int(l_info["num_experts"]),
            hidden_dim=int(l_info["hidden_dim"]),
            intermediate_dim=int(l_info["intermediate_dim"]),
            groups_meta=l_info["groups"],
            tensors=sub8b_tensors,
            exp_prefix=exp_prefix,
            gate_up_transposed=bool(l_info.get("gate_up_transposed", False)),
            down_transposed=bool(l_info.get("down_transposed", False)),
        )
        if target_dev.type != "cpu":
            mod.to(target_dev)
        if not _set_module_by_dotted_path(model, exp_prefix, mod):
            raise RuntimeError(f"Failed to install SubMoeFactorizedExperts3D at {exp_prefix}")
        installed_mods[l_idx] = mod

        depth_k = l_info.get("depth_emb_key")
        if depth_k and depth_k in sub8b_tensors:
            gate_prefix = str(l_info["gate_prefix"])
            gate_cur: Any = model
            for seg in gate_prefix.split("."):
                gate_cur = getattr(gate_cur, seg, None)
                if gate_cur is None:
                    break
            if isinstance(gate_cur, nn.Module):
                wrapped_gate = PreRouterDepthEmbedding(
                    gate_cur,
                    int(l_info["hidden_dim"]),
                    init_emb=sub8b_tensors[depth_k],
                )
                if target_dev.type != "cpu":
                    wrapped_gate.to(target_dev)
                if _set_module_by_dotted_path(model, gate_prefix, wrapped_gate):
                    depth_installed += 1

    # Resolve cross-layer CS-MoE shared owner references (independent of shard order)
    csmoe_refs = 0
    for l_idx, mod in sorted(installed_mods.items()):
        for g_name, gm in mod.groups_meta.items():
            ref = gm.get("shared_meta_ref")
            if ref is None:
                continue
            owner_l = int(ref["owner_layer"])
            owner_g = str(ref["owner_group"])
            if owner_l not in installed_mods:
                raise RuntimeError(f"Sub-8B CS-MoE layer {l_idx} references missing owner layer {owner_l}")
            mod.bind_shared_owner_ref(g_name, installed_mods[owner_l], owner_g)
            csmoe_refs += 1

    return len(installed_mods), csmoe_refs, depth_installed


def _stream_shards_into_model(
    model: nn.Module,
    shard_paths: List[Path],
    key_to_shard: Dict[str, str],
    bitpack_enabled: bool,
    bitpack_meta: Optional[Dict[str, Any]],
    stream_device: str,
    dtype: Optional[torch.dtype],
    has_meta_params: bool,
    sub8b_enabled: bool = False,
    sub8b_meta: Optional[Dict[str, Any]] = None,
) -> Tuple[int, Dict[str, torch.Tensor], set[str], Dict[str, Any]]:
    """
    Streams `.safetensors` shards one file at a time via `safetensors.safe_open`,
    instantiating `BitPacked*` and `SubMoeFactorizedExperts3D` modules directly on
    `stream_device` as soon as each entry's tensors arrive and assigning dense tensors
    directly into `model`.
    Returns `(bitpack_installed, preserved_mtp_state_dict, loaded_keys, streaming_stats)`.
    """
    from safetensors import safe_open

    target_dev = torch.device(stream_device)
    if target_dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(target_dev)

    bp_entries: Dict[str, Dict[str, Any]] = (
        dict((bitpack_meta or {}).get("entries", {}) or {}) if bitpack_enabled else {}
    )
    codec_cls = None
    if bitpack_enabled and bp_entries:
        from armstrong.cortex.compression_resilience import BitPackedSafetensorsCodec as _BPCodec

        codec_cls = _BPCodec

    # Pre-index which keys belong to live bitpacked modules vs uninstantiated mtp.* entries
    key_to_bp_target: Dict[str, str] = {}
    bp_needed_keys: Dict[str, set[str]] = {}
    bp_entry_info: Dict[str, Dict[str, Any]] = {}
    all_checkpoint_keys = set(key_to_shard.keys())
    if not all_checkpoint_keys:
        for sp in shard_paths:
            with safe_open(str(sp), framework="pt", device="cpu") as fh:
                for k in fh.keys():
                    all_checkpoint_keys.add(k)

    for target_path, info in sorted(bp_entries.items()):
        if not _has_module_path(model, target_path):
            continue
        req_keys, opt_bias = _bitpack_entry_required_keys(target_path, info)
        needed = set(req_keys)
        if opt_bias is not None and opt_bias in all_checkpoint_keys:
            needed.add(opt_bias)
        if not needed:
            continue
        bp_entry_info[target_path] = info
        bp_needed_keys[target_path] = needed
        for rk in needed:
            key_to_bp_target[rk] = target_path

    # Pre-index Sub-8B Sub-MoE / CS-MoE / depth_emb keys when enabled
    sub8b_key_set: set[str] = set()
    sub8b_exp_prefixes: Tuple[str, ...] = ()
    sub8b_tensors: Dict[str, torch.Tensor] = {}
    if sub8b_enabled and isinstance(sub8b_meta, dict):
        s_prefixes: List[str] = []
        for l_info in (sub8b_meta.get("layers", {}) or {}).values():
            req_k, depth_k = _sub8b_required_keys_for_layer(l_info)
            sub8b_key_set.update(req_k)
            if depth_k:
                sub8b_key_set.add(depth_k)
            s_prefixes.append(f"{l_info['exp_prefix']}.")
        sub8b_exp_prefixes = tuple(s_prefixes)

    # Record expected parameter/buffer keys so we can detect missing keys accurately
    expected_keys: set[str] = {
        name for name, p in model.named_parameters() if p is not None
    } | {
        name for name, b in model.named_buffers() if b is not None
    }

    pending_bp: Dict[str, Dict[str, torch.Tensor]] = {}
    preserved_mtp_state_dict: Dict[str, torch.Tensor] = {}
    loaded_keys: set[str] = set()
    unexpected_other: List[str] = []
    bitpack_installed = 0
    tensors_streamed = 0
    bytes_streamed = 0
    max_pending_keys = 0

    for sp in shard_paths:
        if not sp.exists():
            raise FileNotFoundError(f"Referenced safetensors shard missing: {sp}")
        with safe_open(str(sp), framework="pt", device="cpu") as fh:
            for key in fh.keys():
                t = fh.get_tensor(key)
                tensors_streamed += 1
                bytes_streamed += int(t.numel()) * int(t.element_size())

                if sub8b_enabled and key in sub8b_key_set:
                    t_s = t.to(device=target_dev) if target_dev.type != "cpu" else t
                    sub8b_tensors[key] = t_s
                    loaded_keys.add(key)
                    continue

                bp_target = key_to_bp_target.get(key)
                if bp_target is not None:
                    # Place packed buffers directly on target_dev (uint8 packed / fp16 scales untouched)
                    if key.endswith(".bias"):
                        t_moved = _cast_floating_if_needed(key, t, dtype).to(device=target_dev)
                    else:
                        t_moved = t.to(device=target_dev) if target_dev.type != "cpu" else t
                    bucket = pending_bp.setdefault(bp_target, {})
                    bucket[key] = t_moved
                    cur_pending = sum(len(d) for d in pending_bp.values())
                    if cur_pending > max_pending_keys:
                        max_pending_keys = cur_pending

                    if bp_needed_keys[bp_target].issubset(bucket.keys()):
                        assert codec_cls is not None
                        entry_dict = pending_bp.pop(bp_target)
                        installed_n, leftover = codec_cls.install_bitpacked_modules(
                            model,
                            {"entries": {bp_target: bp_entry_info[bp_target]}},
                            entry_dict,
                        )
                        if installed_n > 0:
                            bitpack_installed += installed_n
                            loaded_keys.update(entry_dict.keys())
                            # Update BitPackedEmbedding output_dtype if requested
                            cur_mod: Any = model
                            for seg in bp_target.split("."):
                                cur_mod = getattr(cur_mod, seg, None)
                                if cur_mod is None:
                                    break
                            if cur_mod is not None:
                                if dtype is not None and type(cur_mod).__name__ == "BitPackedEmbedding":
                                    cur_mod.output_dtype = dtype
                                if target_dev.type != "cpu":
                                    cur_mod.to(target_dev)
                        if leftover:
                            for lk, lv in leftover.items():
                                if _is_mtp_key(lk):
                                    preserved_mtp_state_dict[lk] = lv.detach().cpu().contiguous()
                                else:
                                    unexpected_other.append(lk)
                    continue

                assigned = _assign_tensor_to_model(
                    model, key, t, target_dev, dtype, has_meta_params
                )
                if assigned:
                    loaded_keys.add(key)
                elif _is_mtp_key(key):
                    preserved_mtp_state_dict[key] = t.detach().cpu().contiguous()
                else:
                    unexpected_other.append(key)

    # Flush any incomplete pending bitpack entries (e.g. if a shard lacked an optional key)
    if pending_bp:
        for bp_target, entry_dict in list(pending_bp.items()):
            for lk, lv in entry_dict.items():
                if _is_mtp_key(lk):
                    preserved_mtp_state_dict[lk] = lv.detach().cpu().contiguous()
                else:
                    unexpected_other.append(lk)
        pending_bp.clear()

    # Install Sub-8B factorized experts & pre-router depth embeddings after streaming all shards
    sub8b_layers_inst = 0
    sub8b_csmoe_refs = 0
    sub8b_depth_inst = 0
    if sub8b_enabled and isinstance(sub8b_meta, dict):
        missing_s8 = sorted(k for k in sub8b_key_set if k not in sub8b_tensors)
        if missing_s8:
            raise RuntimeError(f"Missing Sub-8B factorized tensor(s) in shards: {missing_s8[:10]}")
        sub8b_layers_inst, sub8b_csmoe_refs, sub8b_depth_inst = _install_sub8b_layers_into_model(
            model, sub8b_meta, sub8b_tensors, target_dev
        )
        sub8b_tensors.clear()

    if unexpected_other:
        raise RuntimeError(
            f"Unexpected key(s) in pruned checkpoint state_dict: {unexpected_other[:10]}"
        )

    # Compute missing keys against original model parameter/buffer keys minus installed bitpack/sub8b targets
    missing_keys: List[str] = []
    installed_prefixes: Tuple[str, ...] = (
        tuple(f"{p}." for p in bp_entry_info.keys() if f"{p}.qweight_packed" in loaded_keys or any(k.startswith(f"{p}.") for k in loaded_keys))
        if bitpack_enabled
        else ()
    )
    if sub8b_enabled and sub8b_exp_prefixes:
        installed_prefixes = installed_prefixes + sub8b_exp_prefixes
    if installed_prefixes:
        for ek in sorted(expected_keys):
            if ek in loaded_keys:
                continue
            if ek.startswith(installed_prefixes):
                continue
            missing_keys.append(ek)
    else:
        missing_keys = [ek for ek in sorted(expected_keys) if ek not in loaded_keys]

    if missing_keys:
        tied_keys_attr = getattr(model, "_tied_weights_keys", ()) or ()
        tied_key_set = set(tied_keys_attr.keys() if isinstance(tied_keys_attr, dict) else tied_keys_attr)
        hf_tie = bool(getattr(getattr(model, "config", None), "tie_word_embeddings", False))
        if hf_tie:
            tied_key_set.add("lm_head.weight")
        # Ignore non-persistent buffers (e.g. rotary_emb.inv_freq) materialized next
        non_persistent_keys: set[str] = set()
        for m_name, mod in model.named_modules():
            for b_name in getattr(mod, "_non_persistent_buffers_set", set()):
                full_b = f"{m_name}.{b_name}" if m_name else b_name
                non_persistent_keys.add(full_b)
        if bitpack_enabled:
            packed_entries_set = set(bp_entries.keys())
            non_tied_missing = [
                k for k in missing_keys
                if k not in tied_key_set
                and k not in non_persistent_keys
                and not k.endswith(("_packed", "_scales", ".qweight_packed", ".weight_scales"))
                and not (k.endswith(".bias") and k[: -len(".bias")] in packed_entries_set)
            ]
        else:
            non_tied_missing = [
                k for k in missing_keys
                if k not in tied_key_set and k not in non_persistent_keys
            ]
        if non_tied_missing:
            raise RuntimeError(
                f"Missing key(s) in pruned checkpoint state_dict: {non_tied_missing[:10]}"
            )
        if hasattr(model, "tie_weights") and (not bitpack_enabled or any(k in tied_key_set for k in missing_keys)):
            if not bitpack_enabled or not any(
                type(m).__name__ in ("BitPackedLinear", "BitPackedEmbedding")
                for m in (getattr(model, "lm_head", None), getattr(model, "get_input_embeddings", lambda: None)())
                if m is not None
            ):
                model.tie_weights()

    peak_vram_mb = (
        round(float(torch.cuda.max_memory_allocated(target_dev)) / (1024.0 * 1024.0), 3)
        if target_dev.type == "cuda"
        else 0.0
    )
    stats = {
        "stream_shards_used": True,
        "num_shards_streamed": len(shard_paths),
        "stream_device": str(target_dev),
        "max_pending_bitpack_keys": int(max_pending_keys),
        "tensors_streamed": int(tensors_streamed),
        "bytes_streamed": int(bytes_streamed),
        "peak_rss_mb": _get_process_rss_mb(),
        "peak_vram_mb": peak_vram_mb,
        "sub8b_layers_installed": int(sub8b_layers_inst),
        "sub8b_csmoe_refs_bound": int(sub8b_csmoe_refs),
        "sub8b_depth_embeddings_installed": int(sub8b_depth_inst),
    }
    return bitpack_installed, preserved_mtp_state_dict, loaded_keys, stats


def _dispatch_model_to_device(
    model: nn.Module,
    device_map: Union[str, torch.device, Dict[str, Any], None],
    dtype: Optional[torch.dtype],
) -> None:
    if dtype is not None:
        # Preserve integer/bool/FP8 buffers & parameters while casting standard floating weights
        for mod in model.modules():
            for p_name, param in list(mod._parameters.items()):
                if param is not None and param.dtype in _STANDARD_FLOAT_DTYPES and param.dtype != dtype:
                    mod._parameters[p_name] = nn.Parameter(
                        param.data.to(dtype=dtype), requires_grad=param.requires_grad
                    )
            for b_name, buf in list(mod._buffers.items()):
                if (
                    buf is not None
                    and buf.dtype in _STANDARD_FLOAT_DTYPES
                    and buf.dtype != dtype
                    and not b_name.endswith("_scales")
                ):
                    mod._buffers[b_name] = buf.to(dtype=dtype)
            if type(mod).__name__ == "BitPackedEmbedding" and hasattr(mod, "output_dtype"):
                mod.output_dtype = dtype

    if device_map is None or device_map == "cpu":
        model.to("cpu")
        return

    if isinstance(device_map, torch.device):
        model.to(device_map)
        return

    if isinstance(device_map, str):
        if device_map == "auto":
            target = "cuda" if torch.cuda.is_available() else "cpu"
            if target == "cuda" and torch.cuda.device_count() > 1:
                try:
                    from accelerate import dispatch_model, infer_auto_device_map

                    auto_map = infer_auto_device_map(model)
                    dispatch_model(model, device_map=auto_map)
                    return
                except Exception:
                    pass
            model.to(target)
        else:
            model.to(device_map)
        return

    if isinstance(device_map, dict):
        try:
            from accelerate import dispatch_model

            dispatch_model(model, device_map=device_map)
            return
        except Exception:
            named_mods = dict(model.named_modules())
            for mod_name, target_dev in device_map.items():
                target_mod = model if mod_name == "" else named_mods.get(mod_name)
                if target_mod is not None:
                    target_mod.to(target_dev)
            return


@dataclass
class LayerRoutingSnapshot:
    layer_idx: int
    router_logits: torch.Tensor       # [tokens, num_experts]
    expert_l2_norms: Optional[torch.Tensor] = None  # [tokens, num_experts] or [num_experts]



class QwenRMSNorm(nn.Module):
    """Portable RMSNorm matching Qwen3.6 (`rms_norm_eps = 1e-6`)."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        variance = xf.pow(2).mean(dim=-1, keepdim=True)
        normed = xf * torch.rsqrt(variance + self.eps)
        return self.weight * normed.to(orig_dtype)


class SwiGLUExpert(nn.Module):
    """Matches Qwen3.6-35B-A3B expert structure: SiLU(gate(x)) * up(x) -> down."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen36StyleSparseMoeBlock(nn.Module):
    """
    Reference MoE block matching Qwen/Qwen3.6-35B-A3B (`qwen3_5_moe_text`):
      - Linear router: hidden_size -> num_experts (2048 -> 256)
      - Softmax over all experts, top-8 selected and renormalized
      - Always-on shared expert controlled by sigmoid scalar gate
    """

    def __init__(self, hidden_size: int, num_experts: int, top_k: int, moe_inter: int, shared_inter: int) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.gate = nn.Linear(hidden_size, num_experts, bias=False)
        self.experts = nn.ModuleList([SwiGLUExpert(hidden_size, moe_inter) for _ in range(num_experts)])
        self.shared_expert = SwiGLUExpert(hidden_size, shared_inter)
        self.shared_expert_gate = nn.Linear(hidden_size, 1, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        orig_shape = hidden_states.shape
        flat = hidden_states.reshape(-1, orig_shape[-1])  # [T, H]
        router_logits = self.gate(flat)                   # [T, E]
        probs = F.softmax(router_logits, dim=-1, dtype=torch.float32)
        top_weights, top_indices = torch.topk(probs, k=self.top_k, dim=-1)
        top_weights = (top_weights / top_weights.sum(dim=-1, keepdim=True).clamp_min(1e-9)).to(flat.dtype)

        out = torch.zeros_like(flat)
        for k_idx in range(self.top_k):
            expert_ids = top_indices[:, k_idx]
            weights = top_weights[:, k_idx].unsqueeze(-1)
            for exp_id in torch.unique(expert_ids).tolist():
                token_mask = expert_ids == exp_id
                if token_mask.any():
                    out[token_mask] += weights[token_mask] * self.experts[exp_id](flat[token_mask])

        shared_out = torch.sigmoid(self.shared_expert_gate(flat)) * self.shared_expert(flat)
        combined = (out + shared_out).reshape(orig_shape)
        return combined, router_logits


class SyntheticQwen36MoE(nn.Module):
    """
    Miniature structurally faithful Qwen3.6-35B-A3B replica (3:1 hybrid mixer + 256-style MoE + NEXTN MTP head)
    for fast CPU/5090 testing, verification, and dry-run surgical audits without downloading 70GB BF16 shards.
    """

    def __init__(self, cfg: SubstrateConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList()
        for layer_idx in range(cfg.num_hidden_layers):
            attn_type = "full_attention" if cfg.is_full_attention_layer(layer_idx) else "linear_attention"
            block = nn.ModuleDict({
                "norm1": QwenRMSNorm(cfg.hidden_size),
                "mixer_proj": nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False),
                "norm2": QwenRMSNorm(cfg.hidden_size),
                "mlp": Qwen36StyleSparseMoeBlock(
                    hidden_size=cfg.hidden_size,
                    num_experts=cfg.num_experts,
                    top_k=cfg.num_experts_per_tok,
                    moe_inter=cfg.moe_intermediate_size,
                    shared_inter=cfg.shared_expert_intermediate_size,
                ),
            })
            block.attn_type = attn_type  # type: ignore[attr-defined]
            self.layers.append(block)
        self.norm = QwenRMSNorm(cfg.hidden_size)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        # Native NEXTN Multi-Token Prediction (t+2) head
        self.mtp_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.mtp_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        skip_routed_moe_layers: Optional[set[int]] = None,
    ) -> Dict[str, torch.Tensor | List[torch.Tensor]]:
        x = self.embed_tokens(input_ids)
        all_router_logits: List[torch.Tensor] = []
        for idx, layer in enumerate(self.layers):
            x = x + layer["mixer_proj"](layer["norm1"](x))
            normed = layer["norm2"](x)
            moe: Qwen36StyleSparseMoeBlock = layer["mlp"]  # type: ignore[assignment]
            if skip_routed_moe_layers and idx in skip_routed_moe_layers:
                # Late-layer passive prefill skip: run cheap always-on shared expert only
                flat = normed.reshape(-1, normed.shape[-1])
                router_logits = moe.gate(flat)
                shared_only = (torch.sigmoid(moe.shared_expert_gate(flat)) * moe.shared_expert(flat)).reshape(normed.shape)
                x = x + shared_only
            else:
                moe_out, router_logits = moe(normed)
                x = x + moe_out
            all_router_logits.append(router_logits)

        h = self.norm(x)
        logits = self.lm_head(h)
        mtp_logits = self.mtp_head(F.silu(self.mtp_proj(h)))
        return {
            "logits": logits,
            "mtp_logits": mtp_logits,
            "router_logits": all_router_logits,
            "hidden_states": h,
        }


class CorticalSubstrate:
    """
    Unified loader and forward-hook instrumentor for Hugging Face `Qwen/Qwen3.6-35B-A3B`
    (`Qwen3_5MoeForConditionalGeneration`) as well as `SyntheticQwen36MoE`.
    """

    def __init__(
        self,
        model: nn.Module,
        cfg: SubstrateConfig,
        ghost_router_weights: Optional[Dict[int, torch.Tensor]] = None,
        laminar_mask: Optional[Any] = None,
    ) -> None:
        self.model = model
        self.cfg = cfg
        self._hook_handles: List[torch.utils.hooks.RemovableHandle] = []
        self.latest_router_logits: Dict[int, torch.Tensor] = {}
        self.ghost_router_weights: Dict[int, torch.Tensor] = (
            dict(ghost_router_weights) if ghost_router_weights is not None else {}
        )
        self.laminar_mask: Optional[Any] = laminar_mask

    @staticmethod
    def _pin_vision_modules_to_cpu(model: nn.Module) -> List[str]:
        """
        Moves vision/ViT tower submodules onto CPU RAM and updates any Hugging Face
        `accelerate` hooks / `hf_device_map` entries so text-only CHAP profiling
        maximizes GPU VRAM headroom.
        """
        pinned: List[str] = []
        named_mods = dict(model.named_modules())
        cpu_device = torch.device("cpu")

        for prefix in _VISION_MODULE_PREFIXES:
            submod = named_mods.get(prefix)
            if submod is None:
                continue
            submod.to(cpu_device)
            for mod in submod.modules():
                hook = getattr(mod, "_hf_hook", None)
                if hook is not None and hasattr(hook, "execution_device"):
                    hook.execution_device = cpu_device
            pinned.append(prefix)

        hf_map = getattr(model, "hf_device_map", None)
        if isinstance(hf_map, dict):
            for key in list(hf_map.keys()):
                if _is_vision_device_map_key(key):
                    hf_map[key] = "cpu"

        if pinned and torch.cuda.is_available():
            torch.cuda.empty_cache()
        return pinned

    @staticmethod
    def _maybe_enable_grouped_mm_experts(model: nn.Module, allow_cpu: bool = False) -> bool:
        """
        Safely enables Hugging Face's vectorized `grouped_mm` routed-expert kernel when
        supported by PyTorch and compatible with the model's device, dtype, and config.
        """
        if not callable(getattr(model, "set_experts_implementation", None)):
            return False
        grouped_mm_fn = getattr(F, "grouped_mm", None) or getattr(torch, "_grouped_mm", None)
        if grouped_mm_fn is None:
            return False

        model_cfg = getattr(model, "config", None)
        if getattr(model_cfg, "_experts_implementation", None) == "deepgemm_megamoe":
            return False
        text_cfg = getattr(model_cfg, "text_config", None)
        if getattr(text_cfg, "_experts_implementation", None) == "deepgemm_megamoe":
            return False

        for name, param in model.named_parameters():
            if "expert" in name.lower() and "float8" in str(param.dtype):
                return False
        for name, buf in model.named_buffers():
            if "expert" in name.lower() and "float8" in str(buf.dtype):
                return False

        if not allow_cpu and not any(
            p.device.type == "cuda" and p.dtype == torch.bfloat16 for p in model.parameters()
        ):
            return False

        try:
            model.set_experts_implementation("grouped_mm")
            return True
        except Exception:
            return False

    @classmethod
    def from_pretrained_5090(
        cls,
        cfg: SubstrateConfig,
        quant_mode: str = "fp8_or_auto",
        device_map: Union[str, Dict[str, Any]] = "auto",
        pin_vision_to_cpu: bool = True,
    ) -> "CorticalSubstrate":
        """
        Loads Qwen/Qwen3.6-35B-A3B with transformers >= 5.2 (`AutoModelForMultimodalLM` / `AutoModelForCausalLM`).
        Supports Blackwell RTX 5090 / H100 layer-streaming or quantized checkpoints.
        When `pin_vision_to_cpu=True` and `device_map == "auto"` (or a dict), pins ViT/vision
        modules onto CPU RAM to maximize VRAM headroom during text-only CHAP profiling.
        """
        import transformers

        repo_id = cfg.fp8_repo_id if quant_mode == "fp8" else cfg.hf_repo_id
        loader_cls = getattr(transformers, "AutoModelForMultimodalLM", transformers.AutoModelForCausalLM)

        resolved_device_map: Union[str, Dict[str, Any]] = device_map
        should_pin_vision = pin_vision_to_cpu and (device_map == "auto" or isinstance(device_map, dict))
        if should_pin_vision and isinstance(device_map, dict):
            resolved_device_map = dict(device_map)
            for k in list(resolved_device_map.keys()):
                if _is_vision_device_map_key(k):
                    resolved_device_map[k] = "cpu"

        model = loader_cls.from_pretrained(
            repo_id,
            torch_dtype=torch.bfloat16,
            device_map=resolved_device_map,
            trust_remote_code=True,
        )
        if should_pin_vision:
            cls._pin_vision_modules_to_cpu(model)
        cls._maybe_enable_grouped_mm_experts(model)
        model.eval()
        return cls(model=model, cfg=cfg)

    @classmethod
    def from_pruned_checkpoint(
        cls,
        checkpoint_dir: Union[str, Path],
        device_map: Union[str, torch.device, Dict[str, Any], None] = "auto",
        dtype: Optional[torch.dtype] = torch.bfloat16,
        model_factory: Optional[Callable[[Dict[str, Any]], nn.Module]] = None,
        *,
        stream_shards: Optional[bool] = None,
        factory_on_meta: bool = False,
    ) -> "CorticalSubstrate":
        """
        Loads a physically packed Project Armstrong checkpoint produced by
        `CheckpointSurgicalPacker.pack_directory(...)` or `pack_in_memory_substrate(...)`.

        Supports both uniform-cut and heterogeneous Brodmann laminar checkpoints
        (`config.json["armstrong_surgery"]["layer_num_experts"]`), dynamically resizing
        each layer's router gate and experts (both 3D fused `Qwen3_5MoeExperts` and
        `nn.ModuleList` `SyntheticQwen36MoE`), zero-inflation `torch.device("meta")`
        skeleton construction + shard-by-shard `safetensors.safe_open` streaming directly
        into `BitPackedLinear` / `BitPackedEmbedding` / `BitPackedExperts3D` modules on
        `cuda:0` or mmap `cpu`, strict shape validation, and `laminar_mask` /
        `ghost_router_weights` attachment.
        """
        from safetensors.torch import load_file
        from armstrong.cortex.chap_surgery import BrodmannLaminarMask

        ckpt_path = Path(checkpoint_dir)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Pruned checkpoint directory not found: {ckpt_path}")

        cfg_path = ckpt_path / "config.json"
        if cfg_path.exists():
            raw_cfg: Dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8"))
        elif model_factory is not None:
            raw_cfg = {}
        else:
            raise FileNotFoundError(f"Missing config.json in pruned checkpoint: {ckpt_path}")

        surgery_meta: Dict[str, Any] = raw_cfg.get("armstrong_surgery", {}) or {}

        # 1. Load Brodmann laminar mask if present
        mask_filename = str(surgery_meta.get("laminar_mask_file", "armstrong_laminar_mask.json"))
        mask_path = ckpt_path / mask_filename
        laminar_mask: Optional[BrodmannLaminarMask] = (
            BrodmannLaminarMask.load_json(mask_path) if mask_path.exists() else None
        )

        # 2. Load Ghost-Receptor router vectors if present
        ghost_filename = str(surgery_meta.get("ghost_receptors_file", "ghost_receptors.safetensors"))
        ghost_path = ckpt_path / ghost_filename
        ghost_router_weights: Dict[int, torch.Tensor] = {}
        if ghost_path.exists():
            raw_ghosts = load_file(str(ghost_path), device="cpu")
            for g_key, g_tensor in raw_ghosts.items():
                m = _GHOST_LAYER_KEY_RE.match(g_key) or _GHOST_LAYER_FALLBACK_RE.search(g_key)
                if m:
                    ghost_router_weights[int(m.group(1))] = g_tensor

        # 3. Resolve per-layer expert counts (heterogeneous Brodmann or uniform)
        layer_num_experts: Dict[int, int] = {}
        raw_layer_counts = surgery_meta.get("layer_num_experts")
        if isinstance(raw_layer_counts, dict) and raw_layer_counts:
            layer_num_experts = {int(k): int(v) for k, v in raw_layer_counts.items()}
        elif laminar_mask is not None and laminar_mask.layers:
            layer_num_experts = {
                int(l_idx): len(spec.active_experts)
                for l_idx, spec in laminar_mask.layers.items()
            }

        # 4. Build SubstrateConfig from raw_cfg + laminar_mask
        text_cfg: Dict[str, Any] = raw_cfg.get("text_config", raw_cfg) if isinstance(raw_cfg, dict) else {}
        archs = raw_cfg.get("architectures") or []
        default_sub = SubstrateConfig()
        num_layers = int(
            text_cfg.get(
                "num_hidden_layers",
                laminar_mask.num_layers
                if laminar_mask is not None
                else (len(layer_num_experts) if layer_num_experts else default_sub.num_hidden_layers),
            )
        )
        orig_num_experts = int(
            text_cfg.get(
                "num_experts",
                laminar_mask.num_experts_per_layer
                if laminar_mask is not None
                else (max(layer_num_experts.values()) if layer_num_experts else default_sub.num_experts),
            )
        )
        sub_cfg = SubstrateConfig(
            hf_repo_id=laminar_mask.model_id if laminar_mask is not None else str(raw_cfg.get("_name_or_path", ckpt_path)),
            architecture=str(archs[0]) if archs else default_sub.architecture,
            model_type=str(raw_cfg.get("model_type", text_cfg.get("model_type", default_sub.model_type))),
            num_hidden_layers=num_layers,
            hidden_size=int(text_cfg.get("hidden_size", default_sub.hidden_size)),
            num_experts=orig_num_experts,
            num_experts_per_tok=int(text_cfg.get("num_experts_per_tok", default_sub.num_experts_per_tok)),
            moe_intermediate_size=int(text_cfg.get("moe_intermediate_size", default_sub.moe_intermediate_size)),
            shared_expert_intermediate_size=int(
                text_cfg.get("shared_expert_intermediate_size", default_sub.shared_expert_intermediate_size)
            ),
            full_attention_interval=int(text_cfg.get("full_attention_interval", default_sub.full_attention_interval)),
            mtp_num_hidden_layers=int(text_cfg.get("mtp_num_hidden_layers", default_sub.mtp_num_hidden_layers)),
            max_position_embeddings=int(text_cfg.get("max_position_embeddings", default_sub.max_position_embeddings)),
            vocab_size=int(text_cfg.get("vocab_size", default_sub.vocab_size)),
        )

        # 5. Construct empty/uninitialized architecture (on `meta` whenever safe for zero inflation)
        is_synthetic = (
            str(raw_cfg.get("model_type", "")).lower() == "synthetic_qwen36_moe"
            or str(text_cfg.get("model_type", "")).lower() == "synthetic_qwen36_moe"
            or any("synthetic" in str(a).lower() and "qwen36" in str(a).lower() for a in archs)
        )
        built_on_meta = False
        if model_factory is not None:
            if factory_on_meta:
                with torch.device("meta"):
                    model = model_factory(raw_cfg)
                built_on_meta = True
            else:
                model = model_factory(raw_cfg)
        elif is_synthetic:
            model = SyntheticQwen36MoE(sub_cfg)
        else:
            import transformers

            # Pre-initialize torch._dynamo BEFORE entering `with torch.device("meta"):` to avoid
            # PyTorch 2.8 + transformers 5.x circular import in torch._dynamo.variables.torch_function.
            # Use importlib.import_module so `torch` is never bound as a local variable.
            try:
                import importlib

                importlib.import_module("torch._dynamo")
            except Exception:
                pass

            hf_cfg = transformers.AutoConfig.from_pretrained(str(ckpt_path), trust_remote_code=True)
            with torch.device("meta"):
                mm_cls = getattr(transformers, "AutoModelForMultimodalLM", None)
                model = None
                if mm_cls is not None:
                    try:
                        model = mm_cls.from_config(hf_cfg, trust_remote_code=True)
                    except (ValueError, KeyError):
                        model = None
                if model is None:
                    model = transformers.AutoModelForCausalLM.from_config(hf_cfg, trust_remote_code=True)
            built_on_meta = True

        # 6. Dynamically resize per-layer MoE routers & experts
        temp_sub = cls(model=model, cfg=sub_cfg)
        if layer_num_experts:
            for l_idx, mlp, gate in temp_sub.discover_moe_blocks():
                if l_idx in layer_num_experts:
                    _resize_moe_block(mlp, gate, int(layer_num_experts[l_idx]))

        # 7. Discover packed .safetensors shards (single-file or sharded via index.json / glob)
        index_path = ckpt_path / "model.safetensors.index.json"
        key_to_shard: Dict[str, str] = {}
        if index_path.exists():
            index_data = json.loads(index_path.read_text(encoding="utf-8"))
            weight_map = index_data.get("weight_map", {}) or {}
            key_to_shard = {str(k): str(v) for k, v in weight_map.items() if str(v) != ghost_filename}
            shard_names = sorted(set(key_to_shard.values()))
            shard_paths = [ckpt_path / name for name in shard_names]
        elif (ckpt_path / "model.safetensors").exists():
            shard_paths = [ckpt_path / "model.safetensors"]
        else:
            shard_paths = sorted(
                p for p in ckpt_path.glob("*.safetensors")
                if p.name not in {ghost_filename, "ghost_receptors.safetensors"}
            )

        if not shard_paths:
            raise FileNotFoundError(f"No packed .safetensors weight shards found in {ckpt_path}")

        bitpack_meta = surgery_meta.get("bitpack") if isinstance(surgery_meta, dict) else None
        bitpack_enabled = bool(isinstance(bitpack_meta, dict) and bitpack_meta.get("enabled", False))
        sub8b_meta = surgery_meta.get("sub8b") if isinstance(surgery_meta, dict) else None
        sub8b_enabled = bool(isinstance(sub8b_meta, dict) and sub8b_meta.get("enabled", False))
        use_stream = (
            bool(stream_shards)
            if stream_shards is not None
            else (bitpack_enabled or sub8b_enabled or len(shard_paths) > 1)
        )
        has_meta_params = built_on_meta or any(p.is_meta for p in model.parameters())
        bitpack_installed = 0
        preserved_mtp_state_dict: Dict[str, torch.Tensor] = {}

        if use_stream:
            stream_device, needs_post_dispatch = _resolve_stream_target_device(device_map)
            bitpack_installed, preserved_mtp_state_dict, _loaded_keys, streaming_stats = _stream_shards_into_model(
                model=model,
                shard_paths=shard_paths,
                key_to_shard=key_to_shard,
                bitpack_enabled=bitpack_enabled,
                bitpack_meta=bitpack_meta,
                stream_device=stream_device,
                dtype=dtype,
                has_meta_params=has_meta_params,
                sub8b_enabled=sub8b_enabled,
                sub8b_meta=sub8b_meta,
            )
            streaming_stats["built_on_meta"] = bool(built_on_meta)
            if has_meta_params:
                _materialize_meta_buffers(model)
            # Match `_dispatch_model_to_device` dtype/device for non-loaded (e.g. non-persistent) buffers
            target_dev_post = torch.device(stream_device)
            for mod in model.modules():
                for b_name, buf in list(mod._buffers.items()):
                    if buf is None or b_name.endswith("_scales"):
                        continue
                    new_buf = buf
                    if (
                        dtype is not None
                        and new_buf.dtype in _STANDARD_FLOAT_DTYPES
                        and new_buf.dtype != dtype
                    ):
                        new_buf = new_buf.to(dtype=dtype)
                    if not needs_post_dispatch and new_buf.device != target_dev_post:
                        new_buf = new_buf.to(device=target_dev_post)
                    if new_buf is not buf:
                        mod._buffers[b_name] = new_buf
            if needs_post_dispatch:
                _dispatch_model_to_device(model, device_map=device_map, dtype=None)
        else:
            state_dict: Dict[str, torch.Tensor] = {}
            for sp in shard_paths:
                if not sp.exists():
                    raise FileNotFoundError(f"Referenced safetensors shard missing: {sp}")
                state_dict.update(load_file(str(sp), device="cpu"))

            if bitpack_enabled:
                from armstrong.cortex.compression_resilience import BitPackedSafetensorsCodec

                bitpack_installed, state_dict = BitPackedSafetensorsCodec.install_bitpacked_modules(
                    model, bitpack_meta, state_dict
                )

            model_sd = model.state_dict()
            shape_mismatches: List[Tuple[str, Tuple[int, ...], Tuple[int, ...]]] = []
            for k, expected in model_sd.items():
                if k in state_dict and tuple(state_dict[k].shape) != tuple(expected.shape):
                    shape_mismatches.append((k, tuple(expected.shape), tuple(state_dict[k].shape)))
            if shape_mismatches:
                details = "; ".join(f"{k}: expected {exp}, got {got}" for k, exp, got in shape_mismatches[:8])
                raise RuntimeError(f"Strict shape mismatch loading pruned checkpoint: {details}")

            missing_keys, unexpected_keys = model.load_state_dict(
                state_dict, strict=False, assign=has_meta_params
            )
            if unexpected_keys:
                unexpected_mtp = [k for k in unexpected_keys if _is_mtp_key(k)]
                unexpected_other = [k for k in unexpected_keys if k not in set(unexpected_mtp)]
                if unexpected_other:
                    raise RuntimeError(
                        f"Unexpected key(s) in pruned checkpoint state_dict: {unexpected_other[:10]}"
                    )
                preserved_mtp_state_dict = {
                    k: state_dict[k].detach().cpu().contiguous() for k in unexpected_mtp
                }
            if missing_keys:
                tied_keys_attr = getattr(model, "_tied_weights_keys", ()) or ()
                tied_key_set = set(tied_keys_attr.keys() if isinstance(tied_keys_attr, dict) else tied_keys_attr)
                hf_tie = bool(getattr(getattr(model, "config", None), "tie_word_embeddings", False))
                if hf_tie:
                    tied_key_set.add("lm_head.weight")
                if bitpack_enabled:
                    packed_entries_set = set((bitpack_meta.get("entries", {}) or {}).keys())
                    non_tied_missing = [
                        k for k in missing_keys
                        if k not in tied_key_set
                        and not k.endswith(("_packed", "_scales", ".qweight_packed", ".weight_scales"))
                        and not (k.endswith(".bias") and k[: -len(".bias")] in packed_entries_set)
                    ]
                else:
                    non_tied_missing = [k for k in missing_keys if k not in tied_key_set]
                if non_tied_missing:
                    raise RuntimeError(
                        f"Missing key(s) in pruned checkpoint state_dict: {non_tied_missing[:10]}"
                    )
                if hasattr(model, "tie_weights") and (not bitpack_enabled or any(k in tied_key_set for k in missing_keys)):
                    if not bitpack_enabled or not any(
                        type(m).__name__ in ("BitPackedLinear", "BitPackedEmbedding")
                        for m in (getattr(model, "lm_head", None), getattr(model, "get_input_embeddings", lambda: None)())
                        if m is not None
                    ):
                        model.tie_weights()

            if has_meta_params:
                _materialize_meta_buffers(model)

            _dispatch_model_to_device(model, device_map=device_map, dtype=dtype)
            streaming_stats = {
                "stream_shards_used": False,
                "built_on_meta": bool(built_on_meta),
                "num_shards_streamed": len(shard_paths),
                "stream_device": "cpu",
                "max_pending_bitpack_keys": 0,
                "tensors_streamed": 0,
                "bytes_streamed": 0,
                "peak_rss_mb": _get_process_rss_mb(),
                "peak_vram_mb": (
                    round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 3)
                    if torch.cuda.is_available()
                    else 0.0
                ),
            }

        if not bitpack_enabled:
            cls._maybe_enable_grouped_mm_experts(model)
        model.eval()

        # 9. Attach laminar_mask and ghost_router_weights onto CorticalSubstrate
        if laminar_mask is not None and ghost_router_weights:
            ordered_keys = sorted(ghost_router_weights.keys())
            shapes = {tuple(ghost_router_weights[k].shape) for k in ordered_keys}
            if len(shapes) == 1 and ordered_keys == list(range(laminar_mask.num_layers)):
                laminar_mask.ghost_router_weights = torch.stack(
                    [ghost_router_weights[k] for k in ordered_keys], dim=0
                )

        inst = cls(
            model=model,
            cfg=sub_cfg,
            ghost_router_weights=ghost_router_weights,
            laminar_mask=laminar_mask,
        )
        inst.preserved_mtp_state_dict = preserved_mtp_state_dict
        inst.bitpack_enabled = bitpack_enabled
        inst.bitpack_installed_modules = bitpack_installed
        inst.bitpack_format = str(bitpack_meta.get("pack_format")) if bitpack_enabled else None
        inst.bitpack_profile = str(bitpack_meta.get("pack_profile", "routed_only_bf16")) if bitpack_enabled else None
        inst.sub8b_enabled = sub8b_enabled
        inst.sub8b_installed_layers = int(streaming_stats.get("sub8b_layers_installed", 0))
        inst.sub8b_csmoe_refs_bound = int(streaming_stats.get("sub8b_csmoe_refs_bound", 0))
        inst.sub8b_depth_embeddings_installed = int(streaming_stats.get("sub8b_depth_embeddings_installed", 0))
        inst.sub8b_param_reduction_pct = float(sub8b_meta.get("param_reduction_pct", 0.0)) if sub8b_enabled and isinstance(sub8b_meta, dict) else 0.0
        inst.sub8b_logical_params_after = int(sub8b_meta.get("logical_params_after", 0)) if sub8b_enabled and isinstance(sub8b_meta, dict) else 0
        try:
            from armstrong.cortex.checkpoint_health_audit import probe_gdn_kernel_backend

            inst.kernel_backend_probe = probe_gdn_kernel_backend()
        except Exception:
            inst.kernel_backend_probe = {"backend": "reference_pytorch_fallback", "cuda_available": bool(torch.cuda.is_available())}
        inst.shard_streaming_stats = streaming_stats
        if bitpack_enabled:
            bp_entries = bitpack_meta.get("entries", {}) or {}
            def _has_installed_mod(dotted: str) -> bool:
                cur: Any = model
                for seg in dotted.split("."):
                    if not hasattr(cur, seg):
                        return False
                    cur = getattr(cur, seg)
                return type(cur).__name__ in ("BitPackedLinear", "BitPackedEmbedding", "BitPackedExperts3D")
            inst.bitpack_installed_routed_modules = sum(
                1 for p, v in bp_entries.items()
                if v.get("component", "lm_routed_experts") == "lm_routed_experts" and _has_installed_mod(p)
            )
            inst.bitpack_installed_non_routed_modules = sum(
                1 for p, v in bp_entries.items()
                if v.get("component", "lm_routed_experts") != "lm_routed_experts" and _has_installed_mod(p)
            )
        else:
            inst.bitpack_installed_routed_modules = 0
            inst.bitpack_installed_non_routed_modules = 0
        return inst

    def _max_main_language_layers(self) -> Optional[int]:
        model_cfg = getattr(self.model, "config", None)
        if model_cfg is not None:
            text_cfg = getattr(model_cfg, "text_config", model_cfg)
            n = getattr(text_cfg, "num_hidden_layers", None)
            if isinstance(n, int) and n > 0:
                return n
        if isinstance(self.cfg.num_hidden_layers, int) and self.cfg.num_hidden_layers > 0:
            return self.cfg.num_hidden_layers
        return None

    def discover_moe_blocks(self) -> List[Tuple[int, nn.Module, nn.Module]]:
        """
        Locates `(layer_idx, moe_block, router_gate)` across both Hugging Face
        `Qwen3_5MoeForConditionalGeneration` (`model.language_model.layers[i].mlp`)
        and `SyntheticQwen36MoE` (`layers[i]['mlp']`).

        Strictly excludes `mtp.` / NextN multi-token prediction layers, vision towers,
        and any auxiliary layers beyond the main language transformer stack.
        """
        id_to_name: Dict[int, str] = {id(m): name for name, m in self.model.named_modules()}

        candidate_containers: List[Any] = []
        if hasattr(self.model, "model") and hasattr(self.model.model, "language_model"):
            lm = self.model.model.language_model
            if hasattr(lm, "layers"):
                candidate_containers.append(lm.layers)
        if hasattr(self.model, "language_model") and hasattr(self.model.language_model, "layers"):
            candidate_containers.append(self.model.language_model.layers)
        if hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
            candidate_containers.append(self.model.model.layers)
        if hasattr(self.model, "layers"):
            candidate_containers.append(getattr(self.model, "layers"))

        layers = None
        for container in candidate_containers:
            c_name = id_to_name.get(id(container), "")
            if not _is_excluded_layer_path(c_name):
                layers = container
                break

        if layers is None:
            raise RuntimeError("Could not locate transformer layer list on substrate model.")

        max_main_layers = self._max_main_language_layers()
        discovered: List[Tuple[int, nn.Module, nn.Module]] = []

        for idx, layer in enumerate(layers):
            if max_main_layers is not None and idx >= max_main_layers:
                continue
            layer_name = id_to_name.get(id(layer), "")
            layer_cls_low = type(layer).__name__.lower()
            if (
                _is_excluded_layer_path(layer_name)
                or getattr(layer, "is_mtp", False)
                or getattr(layer, "is_nextn", False)
                or "mtp" in layer_cls_low
                or "nextn" in layer_cls_low
            ):
                continue

            mlp = layer["mlp"] if isinstance(layer, nn.ModuleDict) else getattr(layer, "mlp", None)
            if mlp is None:
                continue
            mlp_name = id_to_name.get(id(mlp), "")
            mlp_cls_low = type(mlp).__name__.lower()
            if _is_excluded_layer_path(mlp_name) or "mtp" in mlp_cls_low or "nextn" in mlp_cls_low:
                continue

            gate = getattr(mlp, "gate", None)
            if not _is_router_gate_module(gate):
                continue
            gate_name = id_to_name.get(id(gate), "")
            if _is_excluded_layer_path(gate_name):
                continue

            discovered.append((idx, mlp, gate))
        return discovered

    def attach_router_hooks(
        self,
        interceptor: Optional[Callable[[int, torch.Tensor], Optional[torch.Tensor]]] = None,
    ) -> None:
        """
        Attaches forward hooks to every main language layer's router `gate` (both `nn.Linear`
        and Hugging Face `Qwen3_5MoeTopKRouter`).
        Captures raw pre-mask router logits for the ACC Ghost-Receptor Monitor and
        optionally applies non-destructive Cale/CHAP masking on the fly.
        """
        self.clear_hooks()
        for layer_idx, _mlp, gate in self.discover_moe_blocks():
            def _make_hook(l_idx: int, gate_mod: nn.Module):
                def _hook(_module: nn.Module, _inputs: Tuple[torch.Tensor, ...], output: Any):
                    if isinstance(output, tuple) and len(output) >= 1 and isinstance(output[0], torch.Tensor):
                        raw_logits = output[0]
                        self.latest_router_logits[l_idx] = raw_logits.detach()
                        if interceptor is not None:
                            modified = interceptor(l_idx, raw_logits)
                            if modified is not None:
                                if len(output) == 3:
                                    top_k = int(getattr(gate_mod, "top_k", output[2].shape[-1]))
                                    probs = F.softmax(modified.float(), dim=-1)
                                    k_eff = min(top_k, int(probs.shape[-1]))
                                    top_v, top_i = torch.topk(probs, k=k_eff, dim=-1)
                                    top_v = (
                                        top_v / top_v.sum(dim=-1, keepdim=True).clamp_min(1e-9)
                                    ).to(modified.dtype)
                                    return (modified, top_v, top_i)
                                return (modified,) + output[1:]
                        return output

                    self.latest_router_logits[l_idx] = output.detach()
                    if interceptor is not None:
                        modified = interceptor(l_idx, output)
                        if modified is not None:
                            return modified
                    return output
                return _hook

            handle = gate.register_forward_hook(_make_hook(layer_idx, gate))
            self._hook_handles.append(handle)

    def clear_hooks(self) -> None:
        for h in self._hook_handles:
            h.remove()
        self._hook_handles.clear()
