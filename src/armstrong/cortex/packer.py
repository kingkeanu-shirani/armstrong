from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Tuple
import torch

from armstrong.cortex.chap_surgery import BrodmannLaminarMask

EXPERT_KEY_RE = re.compile(r"layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.")
FUSED_EXPERT_KEY_RE = re.compile(r"layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)$")
ROUTER_KEY_RE = re.compile(r"layers\.(\d+)\.mlp\.gate\.weight$")


class CheckpointSurgicalPacker:
    """
    Physically strips excised expert MLP tensors from Hugging Face `.safetensors` shards
    to cut disk & RTX 5090 VRAM footprint by ~40-50%, while:
      1. Compacting surviving experts `[0 .. K_l - 1]` per layer (or slicing dim 0 on fused MoE tensors),
      2. Re-indexing the active router `gate.weight` rows to match compacted experts, AND
      3. Exporting ALL original 256 router rows per layer into `ghost_receptors.safetensors` (~16 MB)
         so `AccGhostMonitor` retains complete nociceptive sensitivity to excised trivia and math!
    """

    def __init__(self, mask: BrodmannLaminarMask) -> None:
        self.mask = mask

    def pack_state_dict(
        self, state_dict: Dict[str, torch.Tensor]
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, int]]:
        packed: Dict[str, torch.Tensor] = {}
        ghost_bank: Dict[str, torch.Tensor] = {}
        params_before = sum(t.numel() for t in state_dict.values())

        for key, tensor in state_dict.items():
            # Case 1: Router linear gate [256, 2048]
            m_router = ROUTER_KEY_RE.search(key)
            if m_router:
                l_idx = int(m_router.group(1))
                spec = self.mask.layers[l_idx]
                # Save full intact router into Ghost-Receptor bank (~16MB total across 40 layers)
                ghost_bank[f"layer_{l_idx}.full_router_weight"] = tensor.detach().clone()
                # Slice active cortical router to surviving experts only
                packed[key] = tensor[spec.active_experts].contiguous()
                continue

            # Case 2: Unfused per-expert Linear weights `layers.{l}.mlp.experts.{e}.{proj}.weight`
            m_exp = EXPERT_KEY_RE.search(key)
            if m_exp:
                l_idx = int(m_exp.group(1))
                e_idx = int(m_exp.group(2))
                spec = self.mask.layers[l_idx]
                if e_idx not in spec.active_experts:
                    # Physically excise!
                    continue
                new_e_idx = spec.active_experts.index(e_idx)
                new_key = re.sub(
                    rf"layers\.{l_idx}\.mlp\.experts\.{e_idx}\.",
                    f"layers.{l_idx}.mlp.experts.{new_e_idx}.",
                    key,
                )
                packed[new_key] = tensor.contiguous()
                continue

            # Case 3: Fused 3D expert tensors `layers.{l}.mlp.experts.gate_up_proj` [256, ...]
            m_fused = FUSED_EXPERT_KEY_RE.search(key)
            if m_fused:
                l_idx = int(m_fused.group(1))
                spec = self.mask.layers[l_idx]
                packed[key] = tensor[spec.active_experts].contiguous()
                continue

            # Shared experts, DeltaNet / Gated Attention, embeddings, ViT encoder, and MTP head stay 100% intact
            packed[key] = tensor

        params_after = sum(t.numel() for t in packed.values())
        stats = {
            "params_before": int(params_before),
            "params_after": int(params_after),
            "params_excised": int(params_before - params_after),
            "ghost_receptor_params": int(sum(t.numel() for t in ghost_bank.values())),
        }
        return packed, ghost_bank, stats

    def pack_directory(self, model_dir: str | Path, out_dir: str | Path) -> Dict[str, int]:
        src = Path(model_dir)
        dst = Path(out_dir)
        dst.mkdir(parents=True, exist_ok=True)

        from safetensors.torch import load_file, save_file
        shards: List[Path] = sorted(src.glob("*.safetensors"))
        if not shards:
            raise FileNotFoundError(f"No .safetensors shards found in {src}")

        agg_stats = {"params_before": 0, "params_after": 0, "params_excised": 0, "ghost_receptor_params": 0}
        all_ghosts: Dict[str, torch.Tensor] = {}

        for shard in shards:
            sd = load_file(str(shard))
            packed_sd, ghosts, st = self.pack_state_dict(sd)
            save_file(packed_sd, str(dst / shard.name))
            all_ghosts.update(ghosts)
            for k, v in st.items():
                agg_stats[k] += v

        if all_ghosts:
            save_file(all_ghosts, str(dst / "ghost_receptors.safetensors"))

        self.mask.save_json(dst / "armstrong_laminar_mask.json")
        (dst / "armstrong_pack_report.json").write_text(json.dumps(agg_stats, indent=2), encoding="utf-8")
        return agg_stats
