from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from armstrong.config import SubstrateConfig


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

    def __init__(self, model: nn.Module, cfg: SubstrateConfig) -> None:
        self.model = model
        self.cfg = cfg
        self._hook_handles: List[torch.utils.hooks.RemovableHandle] = []
        self.latest_router_logits: Dict[int, torch.Tensor] = {}

    @classmethod
    def from_pretrained_5090(
        cls,
        cfg: SubstrateConfig,
        quant_mode: str = "fp8_or_auto",
        device_map: str = "auto",
    ) -> "CorticalSubstrate":
        """
        Loads Qwen/Qwen3.6-35B-A3B with transformers >= 5.2 (`AutoModelForMultimodalLM` / `AutoModelForCausalLM`).
        Supports Blackwell RTX 5090 layer-streaming or quantized checkpoints.
        """
        import transformers

        repo_id = cfg.fp8_repo_id if quant_mode == "fp8" else cfg.hf_repo_id
        loader_cls = getattr(transformers, "AutoModelForMultimodalLM", transformers.AutoModelForCausalLM)
        model = loader_cls.from_pretrained(
            repo_id,
            torch_dtype=torch.bfloat16,
            device_map=device_map,
            trust_remote_code=True,
        )
        model.eval()
        return cls(model=model, cfg=cfg)

    def discover_moe_blocks(self) -> List[Tuple[int, nn.Module, nn.Linear]]:
        """
        Locates `(layer_idx, moe_block, router_gate_linear)` across both Hugging Face
        `Qwen3_5MoeForConditionalGeneration` (`model.language_model.layers[i].mlp`)
        and `SyntheticQwen36MoE` (`layers[i]['mlp']`).
        """
        discovered: List[Tuple[int, nn.Module, nn.Linear]] = []
        layers = None
        if hasattr(self.model, "layers"):
            layers = getattr(self.model, "layers")
        elif hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
            layers = self.model.model.layers
        elif hasattr(self.model, "language_model") and hasattr(self.model.language_model, "layers"):
            layers = self.model.language_model.layers
        elif hasattr(self.model, "model") and hasattr(self.model.model, "language_model"):
            layers = self.model.model.language_model.layers

        if layers is None:
            raise RuntimeError("Could not locate transformer layer list on substrate model.")

        for idx, layer in enumerate(layers):
            mlp = layer["mlp"] if isinstance(layer, nn.ModuleDict) else getattr(layer, "mlp", None)
            if mlp is None:
                continue
            gate = getattr(mlp, "gate", None)
            if isinstance(gate, nn.Linear):
                discovered.append((idx, mlp, gate))
        return discovered

    def attach_router_hooks(
        self,
        interceptor: Optional[Callable[[int, torch.Tensor], Optional[torch.Tensor]]] = None,
    ) -> None:
        """
        Attaches forward hooks to every layer's 2048 -> 256 router `gate`.
        Captures raw pre-mask router logits for the ACC Ghost-Receptor Monitor and
        optionally applies non-destructive Cale/CHAP masking on the fly.
        """
        self.clear_hooks()
        for layer_idx, _mlp, gate in self.discover_moe_blocks():
            def _make_hook(l_idx: int):
                def _hook(_module: nn.Module, _inputs: Tuple[torch.Tensor, ...], output: torch.Tensor):
                    self.latest_router_logits[l_idx] = output.detach()
                    if interceptor is not None:
                        modified = interceptor(l_idx, output)
                        if modified is not None:
                            return modified
                    return output
                return _hook

            handle = gate.register_forward_hook(_make_hook(layer_idx))
            self._hook_handles.append(handle)

    def clear_hooks(self) -> None:
        for h in self._hook_handles:
            h.remove()
        self._hook_handles.clear()
