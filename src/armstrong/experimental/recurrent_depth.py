"""
Project Armstrong — Macro-Block Latent Recurrent Depth Engine (Track B).

Loops complete 4-layer 3:1 Gated-DeltaNet + Full-Attention macro-blocks at test time
and during truncated-BPTT training with:
  1. Dual-Schema Hybrid Cache Snapshot/Commit Isolation supporting BOTH:
     - ``transformers==5.2.x`` ``Qwen3_5MoeDynamicCache`` (``key_cache``, ``value_cache``,
       ``conv_states``, ``recurrent_states``/``ssm_states``)
     - ``transformers>=5.27`` ``DynamicCache`` (``LinearAttentionCacheLayerMixin`` + ``DynamicLayer``)
     - Tuple / list / dict KV caches
     ensuring intermediate unrolls ``r < r*`` NEVER inflate KV sequence length or
     double-update Gated-DeltaNet recurrent/conv states.
  2. Full-Attention Value Residuals (anchored at ``r = 1`` on every Full-Attention layer
     ``(layer_idx + 1) % 4 == 0``) + RMS/SwiGLU spike norm clamping so multi-step latent
     unrolls remain bounded and NaN/Inf-free.
  3. Dynamic ``NEXTN`` MTP KL halting (with successive-unroll KL fallback when no MTP
     head is attached) for immediate ``r = 1`` fast-exit on easy tokens.
  4. Truncated BPTT (``k_trunc <= 3``) enforcing ``transformers#47467`` (never enabling
     gradient checkpointing on routed ``Qwen3_5MoeExperts`` blocks).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from armstrong.experimental.tree_search import clone_past_key_values


_DUAL_SCHEMA_LIST_ATTRS: Tuple[str, ...] = (
    "key_cache",
    "value_cache",
    "conv_states",
    "recurrent_states",
    "ssm_states",
)

_DUAL_SCHEMA_SCALAR_ATTRS: Tuple[str, ...] = (
    "_seen_tokens",
    "seen_tokens",
    "has_previous_state",
)


def _is_moe_experts_module(mod: nn.Module) -> bool:
    cls_name = type(mod).__name__.lower()
    if "qwen3_5moeexperts" in cls_name or "moeexperts" in cls_name:
        return True
    if cls_name.endswith("experts") and (
        hasattr(mod, "gate_up_proj") or hasattr(mod, "down_proj")
    ):
        return True
    return False


def assert_no_moe_expert_checkpointing(model: nn.Module) -> None:
    """
    Enforces Hugging Face ``transformers#47467`` invariant:
    routed ``Qwen3_5MoeExperts`` blocks MUST NEVER have gradient checkpointing enabled,
    as checkpointing corrupts backward passes through 3D fused expert dispatch.
    """
    for name, mod in model.named_modules():
        if _is_moe_experts_module(mod):
            if bool(getattr(mod, "gradient_checkpointing", False)):
                raise RuntimeError(
                    f"transformers#47467 violation: gradient_checkpointing is enabled on "
                    f"routed MoE experts module `{name}` ({type(mod).__name__})."
                )


def configure_safe_gradient_checkpointing(model: nn.Module, enable: bool = True) -> List[str]:
    """
    Safely toggles gradient checkpointing ONLY on token-mixer (attention / Gated DeltaNet)
    sublayers while explicitly disabling it on ``Qwen3_5MoeExperts`` modules (`transformers#47467`).
    """
    configured: List[str] = []
    for name, mod in model.named_modules():
        if _is_moe_experts_module(mod):
            if hasattr(mod, "gradient_checkpointing"):
                setattr(mod, "gradient_checkpointing", False)
            continue
        cls_low = type(mod).__name__.lower()
        if any(tok in cls_low for tok in ("attention", "deltanet", "gateddeltanet", "linearattn")):
            if hasattr(mod, "gradient_checkpointing"):
                setattr(mod, "gradient_checkpointing", bool(enable))
                configured.append(name)
    assert_no_moe_expert_checkpointing(model)
    return configured


def _clone_any_tensor_tree(obj: Any) -> Any:
    if obj is None:
        return None
    if isinstance(obj, torch.Tensor):
        return obj.detach().clone()
    if isinstance(obj, list):
        return [_clone_any_tensor_tree(item) for item in obj]
    if isinstance(obj, tuple):
        cloned = tuple(_clone_any_tensor_tree(item) for item in obj)
        if hasattr(obj, "_fields"):
            return type(obj)(*cloned)
        return cloned
    if isinstance(obj, dict):
        return {k: _clone_any_tensor_tree(v) for k, v in obj.items()}
    return copy.deepcopy(obj)


@torch.no_grad()
def snapshot_hybrid_cache(cache: Any) -> Any:
    """
    Creates an isolated deep snapshot of a hybrid Gated-DeltaNet + Full-Attention cache.

    Supports all three cache schemas:
      1. ``transformers==5.2.x`` ``Qwen3_5MoeDynamicCache`` (``key_cache``, ``value_cache``,
         ``conv_states``, ``recurrent_states`` / ``ssm_states``).
      2. ``transformers>=5.27`` ``DynamicCache`` (``cache.layers`` with ``DynamicLayer`` and
         ``LinearAttentionLayer`` / ``LinearAttentionCacheLayerMixin``).
      3. Tuple / list / dict caches (via ``clone_past_key_values``).
    """
    if cache is None:
        return None
    if isinstance(cache, (torch.Tensor, tuple, list, dict)):
        return clone_past_key_values(cache)

    # Schema A: transformers 5.2.x Qwen3_5MoeDynamicCache (explicit attribute cloning + deepcopy fallback)
    if any(hasattr(cache, attr) for attr in ("key_cache", "conv_states", "recurrent_states", "ssm_states")):
        snap = copy.copy(cache)
        for attr in _DUAL_SCHEMA_LIST_ATTRS:
            if hasattr(cache, attr):
                setattr(snap, attr, _clone_any_tensor_tree(getattr(cache, attr)))
        for attr in _DUAL_SCHEMA_SCALAR_ATTRS:
            if hasattr(cache, attr):
                setattr(snap, attr, copy.deepcopy(getattr(cache, attr)))
        if hasattr(cache, "layers"):
            setattr(snap, "layers", _clone_any_tensor_tree(getattr(cache, "layers")))
        return snap

    # Schema B: transformers v5 DynamicCache (layers list with DynamicLayer & LinearAttentionLayer)
    return clone_past_key_values(cache)


@torch.no_grad()
def commit_hybrid_cache_inplace(target_cache: Any, committed_cache: Any) -> Any:
    """
    Copies the final halted unroll's committed cache state back into ``target_cache``
    in-place (when mutable) so both the returned cache and caller's cache handle stay
    synchronized with exact +seq_len progression.
    """
    if target_cache is None or committed_cache is None or target_cache is committed_cache:
        return committed_cache

    if isinstance(target_cache, (tuple, torch.Tensor)):
        return committed_cache

    if isinstance(target_cache, list) and isinstance(committed_cache, list):
        target_cache[:] = committed_cache
        return target_cache

    if isinstance(target_cache, dict) and isinstance(committed_cache, dict):
        target_cache.clear()
        target_cache.update(committed_cache)
        return target_cache

    # Schema A: Qwen3_5MoeDynamicCache
    if any(hasattr(target_cache, attr) for attr in ("key_cache", "conv_states", "recurrent_states", "ssm_states")):
        for attr in _DUAL_SCHEMA_LIST_ATTRS:
            if hasattr(committed_cache, attr):
                setattr(target_cache, attr, _clone_any_tensor_tree(getattr(committed_cache, attr)))
        for attr in _DUAL_SCHEMA_SCALAR_ATTRS:
            if hasattr(committed_cache, attr):
                setattr(target_cache, attr, copy.deepcopy(getattr(committed_cache, attr)))
        if hasattr(committed_cache, "layers"):
            setattr(target_cache, "layers", _clone_any_tensor_tree(getattr(committed_cache, "layers")))
        return target_cache

    # Schema B: v5 DynamicCache with `.layers`
    if hasattr(target_cache, "layers") and hasattr(committed_cache, "layers"):
        target_cache.layers = _clone_any_tensor_tree(committed_cache.layers)
        for attr in ("_seen_tokens", "seen_tokens"):
            if hasattr(committed_cache, attr):
                setattr(target_cache, attr, copy.deepcopy(getattr(committed_cache, attr)))
        return target_cache

    return committed_cache


class _SafeRmsSpikeClamp(torch.autograd.Function):
    """Overflow-proof, NaN/Inf-free RMS spike clamp with safe projected backward Jacobian."""

    @staticmethod
    def forward(ctx: Any, hidden_states: torch.Tensor, max_rms: float, eps: float) -> torch.Tensor:
        orig_dtype = hidden_states.dtype
        hf = hidden_states.float()
        finite_mask = torch.isfinite(hf)
        if not finite_mask.all():
            hf_clean = torch.nan_to_num(hf, nan=0.0, posinf=max_rms, neginf=-max_rms)
        else:
            hf_clean = hf

        # Overflow-proof RMS: normalize by per-token abs-max before squaring so |x| >= 1e20 never overflows float32
        abs_max = hf_clean.abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
        scaled = hf_clean / abs_max
        rms = abs_max * torch.sqrt(scaled.pow(2).mean(dim=-1, keepdim=True) + (eps / (abs_max * abs_max)))
        scale = torch.clamp(max_rms / rms.clamp_min(eps), max=1.0)
        out = hf_clean * scale
        ctx.save_for_backward(finite_mask, scale, hf_clean / rms.clamp_min(eps))
        ctx.orig_dtype = orig_dtype
        return out.to(orig_dtype)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> Tuple[torch.Tensor, None, None]:
        finite_mask, scale, unit_h = ctx.saved_tensors
        g = torch.nan_to_num(grad_output.float(), nan=0.0, posinf=0.0, neginf=0.0)
        # Identity pass-through where scale == 1.0; exact unit-RMS projected Jacobian where clamped
        proj = scale * (g - unit_h * (g * unit_h).mean(dim=-1, keepdim=True))
        grad_in = torch.where(scale < 1.0, proj, g)
        grad_in = torch.where(finite_mask, grad_in, torch.zeros_like(grad_in))
        grad_in = torch.nan_to_num(grad_in, nan=0.0, posinf=0.0, neginf=0.0)
        return grad_in.to(ctx.orig_dtype), None, None


def clamp_swiglu_rms_spikes(
    hidden_states: torch.Tensor,
    *,
    max_rms: float = 12.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Smoothly clamps extreme SwiGLU/activation RMS spikes without distorting normal
    representations (``rms <= max_rms`` and finite passes through identically in forward
    and backward, while ``1e6``/``1e18``/``Inf``/``NaN`` spikes remain strictly finite
    in both outputs and gradients).
    """
    return _SafeRmsSpikeClamp.apply(hidden_states, float(max_rms), float(eps))


@dataclass
class RecurrentDepthOutput:
    """Structured output returned by ``MacroBlockRecurrentDepthEngine.forward(...)``."""

    logits: torch.Tensor
    hidden_states: torch.Tensor
    past_key_values: Any = None
    mtp_logits: Optional[torch.Tensor] = None
    unrolls_executed: int = 1
    halted_early: bool = False
    kl_trace: List[float] = field(default_factory=list)
    layer_range: Tuple[int, int] = (24, 36)
    full_attention_anchors: List[int] = field(default_factory=list)
    detached_unrolls: List[int] = field(default_factory=list)
    router_logits: Optional[List[torch.Tensor]] = None

    @property
    def cache(self) -> Any:
        return self.past_key_values


def _resolve_backbone_components(model: nn.Module) -> Dict[str, Any]:
    """
    Resolves layer stack, embeddings, final norm, rotary embeddings, lm_head, and
    optional NEXTN MTP head across:
      - ``Qwen3_5MoeForConditionalGeneration``
      - ``Qwen3_5MoeForCausalLM``
      - ``SyntheticQwen36MoE``
    """
    root_model: nn.Module = model
    if hasattr(model, "base_model") and isinstance(getattr(model, "base_model"), nn.Module):
        root_model = getattr(model, "base_model")
    backbone: nn.Module = root_model
    if hasattr(root_model, "model") and hasattr(root_model.model, "language_model"):
        backbone = root_model.model.language_model
    elif hasattr(root_model, "language_model") and hasattr(root_model.language_model, "layers"):
        backbone = root_model.language_model
    elif hasattr(root_model, "model") and hasattr(root_model.model, "layers"):
        backbone = root_model.model

    layers = getattr(backbone, "layers", None)
    if layers is None:
        raise RuntimeError(f"Could not resolve transformer layers on model {type(model).__name__}.")

    embed_tokens = getattr(backbone, "embed_tokens", getattr(root_model, "embed_tokens", None))
    norm = getattr(backbone, "norm", getattr(root_model, "norm", None))
    rotary_emb = getattr(backbone, "rotary_emb", None)
    lm_head = getattr(model, "lm_head", getattr(root_model, "lm_head", getattr(backbone, "lm_head", None)))
    mtp_proj = getattr(model, "mtp_proj", getattr(root_model, "mtp_proj", getattr(backbone, "mtp_proj", None)))
    mtp_head = getattr(model, "mtp_head", getattr(root_model, "mtp_head", getattr(backbone, "mtp_head", None)))
    config = getattr(backbone, "config", getattr(root_model, "config", getattr(model, "config", None)))
    if config is not None and hasattr(config, "text_config"):
        config = config.text_config

    return {
        "backbone": backbone,
        "layers": layers,
        "embed_tokens": embed_tokens,
        "norm": norm,
        "rotary_emb": rotary_emb,
        "lm_head": lm_head,
        "mtp_proj": mtp_proj,
        "mtp_head": mtp_head,
        "config": config,
    }


def resolve_macro_block_range(
    num_layers: int,
    requested_range: Tuple[int, int] = (24, 36),
    macro_block_size: int = 4,
) -> Tuple[int, int]:
    """
    Validates or auto-adapts ``requested_range`` onto complete 4-layer 3:1
    Gated-DeltaNet + Full-Attention macro-blocks.

    Examples:
      - 40L model + ``(24, 36)`` -> ``(24, 36)`` (blocks ``[24..27], [28..31], [32..35]``)
      - 12L model + ``(24, 36)`` -> ``(4, 12)``  (blocks ``[4..7], [8..11]``; full-attn ``7, 11``)
      -  8L model + ``(24, 36)`` -> ``(4, 8)``   (block  ``[4..7]``; full-attn ``7``)
      -  4L model + ``(24, 36)`` -> ``(0, 4)``   (block  ``[0..3]``; full-attn ``3``)
    """
    if num_layers < 1:
        raise ValueError("Model must have at least 1 transformer layer.")
    if macro_block_size < 1:
        raise ValueError("macro_block_size must be >= 1.")

    req_start, req_end = int(requested_range[0]), int(requested_range[1])
    if (
        0 <= req_start < req_end <= num_layers
        and (req_end - req_start) >= macro_block_size
        and (req_start % macro_block_size == 0)
        and (req_end % macro_block_size == 0)
    ):
        return (req_start, req_end)

    num_blocks = num_layers // macro_block_size
    if num_blocks <= 0:
        return (0, num_layers)
    if num_blocks == 1:
        return (0, macro_block_size)
    if num_blocks == 2:
        return (macro_block_size, 2 * macro_block_size)
    # For 12L (3 blocks) -> (4, 12); for larger miniature models -> last 2 complete macro-blocks
    start_block = max(1, num_blocks - 2)
    return (start_block * macro_block_size, num_blocks * macro_block_size)


def _is_full_attention_layer(layer: nn.Module, layer_idx: int, macro_block_size: int = 4) -> bool:
    block_type = getattr(layer, "block_type", None) or getattr(layer, "attn_type", None)
    if isinstance(block_type, str):
        return block_type == "full_attention"
    return ((layer_idx + 1) % macro_block_size) == 0


class MacroBlockRecurrentDepthEngine(nn.Module):
    """
    Loops complete 4-layer 3:1 Gated-DeltaNet + Full-Attention macro-blocks with:
      - Dual-Schema hybrid cache snapshot/commit isolation (exact +seq_len commit)
      - First-pass (r=1) Full-Attention Value Residuals + SwiGLU/RMS spike clamping
      - Dynamic NEXTN MTP KL adaptive halting (with r=1 fast exit on easy tokens)
      - Truncated BPTT (``k_trunc <= 3``) with ``transformers#47467`` enforcement
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        layer_range: Tuple[int, int] = (24, 36),
        macro_block_size: int = 4,
        max_unrolls: int = 4,
        tau_halt: float = 0.08,
        lambda_v: float = 0.25,
        learnable_lambda_v: bool = True,
        max_rms: float = 12.0,
        k_trunc: int = 3,
        allow_r1_fast_exit: bool = True,
    ) -> None:
        super().__init__()
        if max_unrolls < 1:
            raise ValueError("max_unrolls must be >= 1.")
        if not (1 <= k_trunc <= 3):
            raise ValueError(f"k_trunc must satisfy 1 <= k_trunc <= 3, got {k_trunc}.")
        if not (0.0 <= lambda_v <= 1.0):
            raise ValueError(f"lambda_v must be in [0.0, 1.0], got {lambda_v}.")
        if max_rms <= 0.0:
            raise ValueError("max_rms must be > 0.")

        self.model = model
        self.macro_block_size = int(macro_block_size)
        self.max_unrolls = int(max_unrolls)
        self.tau_halt = float(tau_halt)
        self.max_rms = float(max_rms)
        self.k_trunc = int(k_trunc)
        self.allow_r1_fast_exit = bool(allow_r1_fast_exit)

        comps = _resolve_backbone_components(model)
        self._layers = comps["layers"]
        self._num_layers = len(self._layers)
        self.layer_range = resolve_macro_block_range(
            self._num_layers,
            requested_range=layer_range,
            macro_block_size=self.macro_block_size,
        )
        self.macro_blocks: List[Tuple[int, int]] = [
            (s, min(s + self.macro_block_size, self.layer_range[1]))
            for s in range(self.layer_range[0], self.layer_range[1], self.macro_block_size)
        ]
        self.full_attention_layers: List[int] = [
            idx
            for idx in range(self.layer_range[0], self.layer_range[1])
            if _is_full_attention_layer(self._layers[idx], idx, self.macro_block_size)
        ]

        # Learnable or fixed Value-Residual mixing weight in (0, 1)
        clamped_lv = min(max(float(lambda_v), 1e-4), 1.0 - 1e-4)
        init_logit = torch.logit(torch.tensor(clamped_lv, dtype=torch.float32))
        if learnable_lambda_v:
            self.lambda_v_logit = nn.Parameter(init_logit)
            self._fixed_lambda_v: Optional[float] = None
        else:
            self.register_parameter("lambda_v_logit", None)
            self._fixed_lambda_v = float(lambda_v)

    @property
    def effective_lambda_v(self) -> torch.Tensor:
        if self._fixed_lambda_v is not None:
            return torch.tensor(self._fixed_lambda_v, dtype=torch.float32)
        return torch.sigmoid(self.lambda_v_logit)

    def _project_heads(
        self,
        hidden_states: torch.Tensor,
        comps: Dict[str, Any],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        norm = comps["norm"]
        lm_head = comps["lm_head"]
        h_norm = norm(hidden_states) if norm is not None else hidden_states
        logits = lm_head(h_norm) if lm_head is not None else h_norm

        mtp_logits: Optional[torch.Tensor] = None
        mtp_head = comps["mtp_head"]
        mtp_proj = comps["mtp_proj"]
        if mtp_head is not None:
            mtp_in = F.silu(mtp_proj(h_norm)) if mtp_proj is not None else h_norm
            mtp_logits = mtp_head(mtp_in)
        return logits, mtp_logits

    @staticmethod
    def _compute_kl(log_p_target: torch.Tensor, log_p_prior: torch.Tensor) -> float:
        # F.kl_div(input=log_q, target=log_p, log_target=True) = sum(exp(log_p) * (log_p - log_q))
        kl_tensor = F.kl_div(
            log_p_prior,
            log_p_target,
            reduction="none",
            log_target=True,
        ).sum(dim=-1)
        val = float(kl_tensor.mean().clamp_min(0.0).item())
        return val if torch.isfinite(torch.tensor(val)) else float("inf")

    def _prepare_hf_step_context(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        position_ids: Optional[torch.Tensor],
        cache: Any,
        comps: Dict[str, Any],
    ) -> Dict[str, Any]:
        config = comps["config"]
        rotary_emb = comps["rotary_emb"]
        if rotary_emb is None or config is None:
            return {"is_hf": False}

        from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask

        seq_len = int(inputs_embeds.shape[1])
        batch_size = int(inputs_embeds.shape[0])
        device = inputs_embeds.device

        if position_ids is None:
            past_seen = 0
            if cache is not None and hasattr(cache, "get_seq_length"):
                past_seen = int(cache.get_seq_length())
            pos = torch.arange(seq_len, device=device, dtype=torch.long) + past_seen
            pos = pos.view(1, 1, -1).expand(4, batch_size, -1)
        elif position_ids.ndim == 2:
            pos = position_ids[None, ...].expand(4, position_ids.shape[0], -1)
        else:
            pos = position_ids

        if pos.ndim == 3 and pos.shape[0] == 4:
            text_position_ids = pos[0]
            rotary_position_ids = pos[1:]
        else:
            text_position_ids = pos
            rotary_position_ids = pos

        if isinstance(attention_mask, dict):
            causal_mask_mapping = attention_mask
        else:
            mask_kwargs = {
                "config": config,
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "cache": cache,
                "position_ids": text_position_ids,
            }
            causal_mask_mapping = {
                "full_attention": create_causal_mask(**mask_kwargs),
                "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
            }

        position_embeddings = rotary_emb(inputs_embeds, rotary_position_ids)
        layer_types = getattr(config, "layer_types", None)
        return {
            "is_hf": True,
            "causal_mask_mapping": causal_mask_mapping,
            "position_embeddings": position_embeddings,
            "text_position_ids": text_position_ids,
            "layer_types": layer_types,
        }

    def _run_single_layer(
        self,
        layer_idx: int,
        layer: nn.Module,
        hidden_states: torch.Tensor,
        step_ctx: Dict[str, Any],
        cache: Any,
        use_cache: bool,
        router_logits_out: Optional[List[torch.Tensor]] = None,
    ) -> torch.Tensor:
        if step_ctx.get("is_hf", False):
            layer_types = step_ctx.get("layer_types")
            ltype = (
                layer_types[layer_idx]
                if layer_types is not None and layer_idx < len(layer_types)
                else ("full_attention" if _is_full_attention_layer(layer, layer_idx, self.macro_block_size) else "linear_attention")
            )
            mask = step_ctx["causal_mask_mapping"][ltype]
            out = layer(
                hidden_states,
                position_embeddings=step_ctx["position_embeddings"],
                attention_mask=mask,
                position_ids=step_ctx["text_position_ids"],
                cache=cache if use_cache else None,
                use_cache=use_cache,
            )
            if isinstance(out, tuple):
                return out[0]
            return out

        # SyntheticQwen36MoE ModuleDict layer
        if isinstance(layer, nn.ModuleDict) and "mixer_proj" in layer and "mlp" in layer:
            x = hidden_states + layer["mixer_proj"](layer["norm1"](hidden_states))
            normed = layer["norm2"](x)
            moe_out, r_logits = layer["mlp"](normed)
            if router_logits_out is not None:
                router_logits_out.append(r_logits)
            return x + moe_out

        # Generic callable layer (supports custom mock layers accepting cache/layer_idx)
        try:
            out = layer(hidden_states, past_key_values=cache if use_cache else None)
        except TypeError:
            out = layer(hidden_states)
        return out[0] if isinstance(out, tuple) else out

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        *,
        inputs_embeds: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        past_key_values: Any = None,
        use_cache: bool = True,
        max_unrolls: Optional[int] = None,
        tau_halt: Optional[float] = None,
        force_unrolls: Optional[int] = None,
        commit_cache_inplace: bool = True,
    ) -> RecurrentDepthOutput:
        """
        Executes prelude layers once, loops recurrent 4-layer macro-blocks up to
        ``max_unrolls`` with dual-schema cache rollback/commit isolation, Full-Attention
        Value Residuals, RMS spike clamping, NEXTN MTP KL halting, and truncated BPTT.
        """
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids or inputs_embeds.")

        grad_active = self.training and torch.is_grad_enabled()
        if grad_active:
            assert_no_moe_expert_checkpointing(self.model)

        eff_max_unrolls = int(self.max_unrolls if max_unrolls is None else max_unrolls)
        if eff_max_unrolls < 1:
            raise ValueError("max_unrolls must be >= 1.")
        if force_unrolls is not None:
            eff_max_unrolls = max(1, int(force_unrolls))
        eff_tau = float(self.tau_halt if tau_halt is None else tau_halt)

        comps = _resolve_backbone_components(self.model)
        layers = comps["layers"]
        embed_tokens = comps["embed_tokens"]

        if inputs_embeds is None:
            if embed_tokens is None:
                raise RuntimeError("Model has no embed_tokens module.")
            hidden_states = embed_tokens(input_ids)
        else:
            hidden_states = inputs_embeds

        # Initialize HF DynamicCache when requested and absent
        working_cache = past_key_values
        is_hf_model = comps["rotary_emb"] is not None and comps["config"] is not None
        if use_cache and working_cache is None and is_hf_model:
            from transformers import DynamicCache

            working_cache = DynamicCache(config=comps["config"])

        step_ctx = self._prepare_hf_step_context(
            hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=working_cache,
            comps=comps,
        )

        loop_start, loop_end = self.layer_range
        prelude_router: List[torch.Tensor] = []

        # Sanitize any extreme/non-finite hidden spike at entry (strict identity for normal activations)
        hidden_states = clamp_swiglu_rms_spikes(hidden_states, max_rms=self.max_rms)

        # 1. Run prelude layers [0 .. loop_start - 1] ONCE on an isolated working cache
        #    so caller's cache is only mutated on final commit.
        live_cache = snapshot_hybrid_cache(working_cache) if (use_cache and working_cache is not None) else None
        for idx in range(0, loop_start):
            hidden_states = self._run_single_layer(
                idx, layers[idx], hidden_states, step_ctx, live_cache, use_cache, prelude_router
            )
            hidden_states = clamp_swiglu_rms_spikes(hidden_states, max_rms=self.max_rms)

        # Snapshot pre-loop cache: prelude layers are at t+1, recurrent & postlude layers are STILL at t!
        pre_loop_cache_snapshot = snapshot_hybrid_cache(live_cache) if (use_cache and live_cache is not None) else None

        # Pre-loop baseline distribution for r=1 fast-exit when no MTP head is present
        with torch.no_grad():
            pre_logits, _ = self._project_heads(hidden_states, comps)
            log_p_prev = F.log_softmax(pre_logits[:, -1, :].float(), dim=-1)

        # Full-Attention Value-Residual anchors (captured on unroll r = 1)
        v_proj_anchors: Dict[int, torch.Tensor] = {}
        full_attn_hidden_anchors: Dict[int, torch.Tensor] = {}
        active_v_hooks: List[torch.utils.hooks.RemovableHandle] = []
        current_unroll_box: List[int] = [1]

        # Attach temporary forward hooks on Full-Attention `self_attn.v_proj` modules ONLY when
        # `self_attn` is NOT gradient-checkpointed during training (a transient hook inside a
        # checkpointed mixer disappears before backward recomputation, triggering CheckpointError;
        # `full_attn_hidden_anchors` cleanly supplies the Value/Hidden residual outside the checkpoint).
        for fa_idx in self.full_attention_layers:
            fa_layer = layers[fa_idx]
            self_attn = getattr(fa_layer, "self_attn", None)
            v_proj = getattr(self_attn, "v_proj", None) if self_attn is not None else None
            mixer_is_ckpt = (
                grad_active
                and self_attn is not None
                and (
                    bool(getattr(self_attn, "_armstrong_mixer_ckpt_wrapped", False))
                    or bool(getattr(self_attn, "gradient_checkpointing", False))
                )
            )
            if v_proj is not None and not mixer_is_ckpt:
                def _make_v_hook(target_idx: int):
                    def _hook(_mod: nn.Module, _inp: Tuple[Any, ...], out: torch.Tensor) -> torch.Tensor:
                        r_cur = current_unroll_box[0]
                        if r_cur == 1:
                            v_proj_anchors[target_idx] = out if grad_active else out.detach()
                            return out
                        anchor = v_proj_anchors.get(target_idx)
                        if anchor is None or anchor.shape != out.shape:
                            return out
                        lv = self.effective_lambda_v.to(device=out.device, dtype=out.dtype)
                        return (1.0 - lv) * out + lv * anchor.to(device=out.device, dtype=out.dtype)

                    return _hook

                active_v_hooks.append(v_proj.register_forward_hook(_make_v_hook(fa_idx)))

        kl_trace: List[float] = []
        detached_unrolls: List[int] = []
        unrolls_executed = 0
        halted_early = False
        committed_loop_cache = pre_loop_cache_snapshot
        final_loop_router: List[torch.Tensor] = []

        # Truncated BPTT boundary: detach hidden state before the last k_trunc unrolls
        detach_until_r = max(0, eff_max_unrolls - self.k_trunc) if grad_active else 0

        try:
            for r in range(1, eff_max_unrolls + 1):
                current_unroll_box[0] = r
                unrolls_executed = r

                # Restore pre-loop cache snapshot for this unroll so intermediate unrolls
                # NEVER accumulate KV length or double-update Gated-DeltaNet recurrent states!
                iter_cache = (
                    snapshot_hybrid_cache(pre_loop_cache_snapshot)
                    if (use_cache and pre_loop_cache_snapshot is not None)
                    else None
                )
                iter_router: List[torch.Tensor] = []

                h_iter = hidden_states
                for idx in range(loop_start, loop_end):
                    h_iter = self._run_single_layer(
                        idx, layers[idx], h_iter, step_ctx, iter_cache, use_cache, iter_router
                    )
                    # Clamp SwiGLU/RMS spikes after every layer (identity when rms <= max_rms)
                    h_iter = clamp_swiglu_rms_spikes(h_iter, max_rms=self.max_rms)

                    # Anchor Full-Attention layer output as Value/Hidden residual on r=1
                    if idx in self.full_attention_layers:
                        if r == 1:
                            keep_grad = grad_active and (r > detach_until_r)
                            full_attn_hidden_anchors[idx] = h_iter if keep_grad else h_iter.detach()
                        else:
                            anchor_h = full_attn_hidden_anchors.get(idx)
                            if anchor_h is not None and anchor_h.shape == h_iter.shape:
                                # Apply residual mixing on models without v_proj (e.g. SyntheticQwen36MoE)
                                # or checkpointed mixers, and light stabilization when v_proj hook is active
                                has_v = idx in v_proj_anchors
                                lv = self.effective_lambda_v.to(device=h_iter.device, dtype=h_iter.dtype)
                                mix = (0.25 * lv) if has_v else lv
                                h_iter = (1.0 - mix) * h_iter + mix * anchor_h.to(
                                    device=h_iter.device, dtype=h_iter.dtype
                                )

                hidden_states = h_iter
                committed_loop_cache = iter_cache
                final_loop_router = iter_router

                # Dynamic NEXTN MTP KL / successive-unroll KL adaptive halting
                with torch.no_grad():
                    step_logits, step_mtp = self._project_heads(hidden_states, comps)
                    log_p_r = F.log_softmax(step_logits[:, -1, :].float(), dim=-1)
                    if step_mtp is not None:
                        log_q_mtp = F.log_softmax(step_mtp[:, -1, :].float(), dim=-1)
                        kl_mtp = self._compute_kl(log_p_r, log_q_mtp)
                        kl_step = self._compute_kl(log_p_r, log_p_prev) if r > 1 else kl_mtp
                        kl_val = min(kl_mtp, kl_step) if r > 1 else kl_mtp
                    else:
                        kl_val = self._compute_kl(log_p_r, log_p_prev)
                    kl_trace.append(kl_val)
                    log_p_prev = log_p_r

                can_halt = (force_unrolls is None) and (not grad_active)
                if can_halt and (r > 1 or self.allow_r1_fast_exit) and (kl_val < eff_tau):
                    halted_early = r < eff_max_unrolls
                    break

                # Truncated BPTT detachment for early unrolls (r <= R - k_trunc, k_trunc <= 3)
                if grad_active and r <= detach_until_r and r < eff_max_unrolls:
                    hidden_states = hidden_states.detach()
                    for k_a in list(v_proj_anchors.keys()):
                        v_proj_anchors[k_a] = v_proj_anchors[k_a].detach()
                    detached_unrolls.append(r)
        finally:
            for handle in active_v_hooks:
                handle.remove()

        # 2. Run postlude layers [loop_end .. num_layers - 1] ONCE on the committed cache
        postlude_router: List[torch.Tensor] = []
        for idx in range(loop_end, self._num_layers):
            hidden_states = self._run_single_layer(
                idx, layers[idx], hidden_states, step_ctx, committed_loop_cache, use_cache, postlude_router
            )
            hidden_states = clamp_swiglu_rms_spikes(hidden_states, max_rms=self.max_rms)

        # Commit final cache state back into caller's cache handle if requested
        final_cache = committed_loop_cache
        if use_cache and commit_cache_inplace and past_key_values is not None and committed_loop_cache is not None:
            final_cache = commit_hybrid_cache_inplace(past_key_values, committed_loop_cache)

        final_logits, final_mtp = self._project_heads(hidden_states, comps)
        final_norm_h = comps["norm"](hidden_states) if comps["norm"] is not None else hidden_states
        all_router = prelude_router + final_loop_router + postlude_router

        return RecurrentDepthOutput(
            logits=final_logits,
            hidden_states=final_norm_h,
            past_key_values=final_cache,
            mtp_logits=final_mtp,
            unrolls_executed=unrolls_executed,
            halted_early=halted_early,
            kl_trace=kl_trace,
            layer_range=self.layer_range,
            full_attention_anchors=list(self.full_attention_layers),
            detached_unrolls=detached_unrolls,
            router_logits=all_router if all_router else None,
        )
