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

from armstrong.config import SubstrateConfig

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
    ) -> "CorticalSubstrate":
        """
        Loads a physically packed Project Armstrong checkpoint produced by
        `CheckpointSurgicalPacker.pack_directory(...)`.

        Supports both uniform-cut and heterogeneous Brodmann laminar checkpoints
        (`config.json["armstrong_surgery"]["layer_num_experts"]`), dynamically resizing
        each layer's router gate and experts (both 3D fused `Qwen3_5MoeExperts` and
        `nn.ModuleList` `SyntheticQwen36MoE`), loading single-file or sharded `.safetensors`
        with strict shape validation, and attaching `laminar_mask` and `ghost_router_weights`.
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

        # 5. Construct empty/uninitialized architecture
        is_synthetic = (
            str(raw_cfg.get("model_type", "")).lower() == "synthetic_qwen36_moe"
            or str(text_cfg.get("model_type", "")).lower() == "synthetic_qwen36_moe"
            or any("synthetic" in str(a).lower() and "qwen36" in str(a).lower() for a in archs)
        )
        built_on_meta = False
        if model_factory is not None:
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

        # 7. Load packed .safetensors shards (single-file or sharded via index.json / glob)
        index_path = ckpt_path / "model.safetensors.index.json"
        if index_path.exists():
            index_data = json.loads(index_path.read_text(encoding="utf-8"))
            weight_map = index_data.get("weight_map", {})
            shard_names = sorted(set(weight_map.values()))
            shard_paths = [ckpt_path / name for name in shard_names if name != ghost_filename]
        elif (ckpt_path / "model.safetensors").exists():
            shard_paths = [ckpt_path / "model.safetensors"]
        else:
            shard_paths = sorted(
                p for p in ckpt_path.glob("*.safetensors")
                if p.name not in {ghost_filename, "ghost_receptors.safetensors"}
            )

        if not shard_paths:
            raise FileNotFoundError(f"No packed .safetensors weight shards found in {ckpt_path}")

        state_dict: Dict[str, torch.Tensor] = {}
        for sp in shard_paths:
            if not sp.exists():
                raise FileNotFoundError(f"Referenced safetensors shard missing: {sp}")
            state_dict.update(load_file(str(sp), device="cpu"))

        # Strict shape validation before loading (required especially when `assign=True` on meta tensors)
        bitpack_meta = surgery_meta.get("bitpack") if isinstance(surgery_meta, dict) else None
        bitpack_enabled = bool(isinstance(bitpack_meta, dict) and bitpack_meta.get("enabled", False))
        bitpack_installed = 0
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

        has_meta_params = built_on_meta or any(p.is_meta for p in model.parameters())
        missing_keys, unexpected_keys = model.load_state_dict(
            state_dict, strict=False, assign=has_meta_params
        )
        preserved_mtp_state_dict: Dict[str, torch.Tensor] = {}
        if unexpected_keys:
            # HF Qwen3_5MoeForConditionalGeneration does not instantiate NextN `mtp.*`
            # submodules in Python, while packed checkpoints preserve `mtp.*` tensors for
            # vLLM/SGLang speculative decoding. Retain them intact on CPU for lossless export.
            unexpected_mtp = [k for k in unexpected_keys if k.startswith("mtp.") or ".mtp." in k]
            unexpected_other = [k for k in unexpected_keys if k not in set(unexpected_mtp)]
            if unexpected_other:
                raise RuntimeError(
                    f"Unexpected key(s) in pruned checkpoint state_dict: {unexpected_other[:10]}"
                )
            preserved_mtp_state_dict = {
                k: state_dict[k].detach().cpu().contiguous() for k in unexpected_mtp
            }
        if missing_keys:
            # Allow missing tied weights (e.g. lm_head.weight when tie_word_embeddings=True) and re-tie
            tied_keys_attr = getattr(model, "_tied_weights_keys", ()) or ()
            tied_key_set = set(tied_keys_attr.keys() if isinstance(tied_keys_attr, dict) else tied_keys_attr)
            hf_tie = bool(getattr(getattr(model, "config", None), "tie_word_embeddings", False))
            if hf_tie:
                tied_key_set.add("lm_head.weight")
            if bitpack_enabled:
                # Buffers already bound inside installed BitPackedLinear / BitPackedEmbedding / BitPackedExperts3D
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

        # 8. Cast floating-point weights to dtype & dispatch to device_map
        _dispatch_model_to_device(model, device_map=device_map, dtype=dtype)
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
