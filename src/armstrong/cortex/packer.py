from __future__ import annotations

import json
import os
import re
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import torch

from armstrong.cortex.chap_surgery import BrodmannLaminarMask, SvdExpertCompressionSpec

EXPERT_KEY_RE = re.compile(r"layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.")
FUSED_EXPERT_KEY_RE = re.compile(
    r"layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)(?:\.(?:weight|weight_scale_inv|scale))?$"
)
ROUTER_KEY_RE = re.compile(r"layers\.(\d+)\.mlp\.gate\.weight$")


def default_num_pack_workers() -> int:
    return min(8, os.cpu_count() or 1)

ANCILLARY_FILENAMES = (
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
    "chat_template.json",
    "processor_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "generation_config.json",
)


class CheckpointSurgicalPacker:
    """
    Physically strips excised expert MLP tensors from Hugging Face `.safetensors` shards,
    exports `ghost_receptors.safetensors`, rebuilds `model.safetensors.index.json`,
    patches `config.json`, and copies tokenizer/processor assets.
    """

    def __init__(
        self,
        mask: BrodmannLaminarMask,
        *,
        surgery_generation: Optional[int] = None,
        svd_compressed_experts: Optional[
            Union[Dict[int, Sequence[Any]], Sequence[Any]]
        ] = None,
        connectome_3d: Optional[Any] = None,
        matryoshka_runtime: Optional[Any] = None,
    ) -> None:
        self.mask = mask
        self.surgery_generation: int = (
            int(surgery_generation)
            if surgery_generation is not None
            else int(getattr(mask, "surgery_generation", 1))
        )
        self._svd_specs_override = svd_compressed_experts
        self.connectome_3d = connectome_3d
        self.matryoshka_runtime = matryoshka_runtime

    def _serialize_svd_metadata(self) -> Dict[str, List[Dict[str, Any]]]:
        raw_source = (
            self._svd_specs_override
            if self._svd_specs_override is not None
            else getattr(self.mask, "svd_compressed_experts", {})
        )
        if not raw_source:
            return {}

        grouped: Dict[int, List[Dict[str, Any]]] = {}
        items_iter: List[Any] = []
        if isinstance(raw_source, dict):
            for _l_idx, specs in raw_source.items():
                items_iter.extend(specs)
        else:
            items_iter.extend(raw_source)

        active_maps: Dict[int, Dict[int, int]] = {
            l_idx: {orig_e: packed_e for packed_e, orig_e in enumerate(spec.active_experts)}
            for l_idx, spec in self.mask.layers.items()
        }

        for item in items_iter:
            if isinstance(item, SvdExpertCompressionSpec):
                rec = item.to_dict()
            elif isinstance(item, dict):
                rec = dict(item)
            else:
                continue
            l_idx = int(rec["layer_idx"])
            orig_e = int(rec["expert_id"])
            remap = active_maps.get(l_idx, {})
            if orig_e not in remap:
                continue
            rec["orig_expert_id"] = orig_e
            rec["packed_expert_id"] = int(remap[orig_e])
            grouped.setdefault(l_idx, []).append(rec)

        return {
            str(l_idx): sorted(
                recs,
                key=lambda r: (int(r["packed_expert_id"]), str(r.get("proj_name", ""))),
            )
            for l_idx, recs in sorted(grouped.items())
            if recs
        }

    def pack_state_dict(
        self, state_dict: Dict[str, torch.Tensor]
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, int]]:
        packed: Dict[str, torch.Tensor] = {}
        ghost_bank: Dict[str, torch.Tensor] = {}
        params_before = sum(t.numel() for t in state_dict.values())

        active_index_maps: Dict[int, Dict[int, int]] = {
            l_idx: {orig_e: new_e for new_e, orig_e in enumerate(spec.active_experts)}
            for l_idx, spec in self.mask.layers.items()
        }

        for key, tensor in state_dict.items():
            # Preserve NEXTN MTP heads, ViT vision weights, and shared experts completely untouched
            if (
                key.startswith("mtp.")
                or ".mtp." in key
                or key.startswith("visual.")
                or ".visual." in key
                or key.startswith("vision_")
                or ".vision_" in key
                or ".shared_expert" in key
            ):
                packed[key] = tensor
                continue

            m_router = ROUTER_KEY_RE.search(key)
            if m_router:
                l_idx = int(m_router.group(1))
                if l_idx not in self.mask.layers:
                    packed[key] = tensor
                    continue
                spec = self.mask.layers[l_idx]
                ghost_bank[f"layer_{l_idx}.full_router_weight"] = tensor.detach().clone()
                packed[key] = tensor[spec.active_experts].contiguous()
                continue

            m_exp = EXPERT_KEY_RE.search(key)
            if m_exp:
                l_idx = int(m_exp.group(1))
                e_idx = int(m_exp.group(2))
                if l_idx not in self.mask.layers:
                    packed[key] = tensor
                    continue
                remap = active_index_maps[l_idx]
                if e_idx not in remap:
                    continue
                new_e_idx = remap[e_idx]
                new_key = re.sub(
                    rf"layers\.{l_idx}\.mlp\.experts\.{e_idx}\.",
                    f"layers.{l_idx}.mlp.experts.{new_e_idx}.",
                    key,
                )
                packed[new_key] = tensor.contiguous()
                continue

            m_fused = FUSED_EXPERT_KEY_RE.search(key)
            if m_fused:
                l_idx = int(m_fused.group(1))
                if l_idx not in self.mask.layers:
                    packed[key] = tensor
                    continue
                spec = self.mask.layers[l_idx]
                if tensor.ndim >= 1 and spec.active_experts and max(spec.active_experts) < tensor.shape[0]:
                    packed[key] = tensor[spec.active_experts].contiguous()
                else:
                    packed[key] = tensor
                continue

            packed[key] = tensor

        params_after = sum(t.numel() for t in packed.values())
        stats = {
            "params_before": int(params_before),
            "params_after": int(params_after),
            "params_excised": int(params_before - params_after),
            "ghost_receptor_params": int(sum(t.numel() for t in ghost_bank.values())),
        }
        return packed, ghost_bank, stats

    def patch_hf_config(self, raw_cfg: Dict[str, Any]) -> Dict[str, Any]:
        cfg = json.loads(json.dumps(raw_cfg))
        per_layer_counts = {
            str(l_idx): len(spec.active_experts)
            for l_idx, spec in sorted(self.mask.layers.items())
        }
        unique_counts = set(per_layer_counts.values())
        target_sub = cfg.get("text_config", cfg)

        if len(unique_counts) == 1:
            uniform_k = next(iter(unique_counts))
            target_sub["num_experts"] = int(uniform_k)
            target_sub["num_experts_per_tok"] = min(
                int(target_sub.get("num_experts_per_tok", 8)), int(uniform_k)
            )

        surgery_meta: Dict[str, Any] = {
            "is_uniform_expert_count": len(unique_counts) == 1,
            "layer_num_experts": per_layer_counts,
            "ghost_receptors_file": "ghost_receptors.safetensors",
            "laminar_mask_file": "armstrong_laminar_mask.json",
            "surgery_generation": int(self.surgery_generation),
            "svd_compressed_experts": self._serialize_svd_metadata(),
        }
        if self.connectome_3d is not None:
            surgery_meta["connectome_3d"] = (
                self.connectome_3d.to_dict()
                if hasattr(self.connectome_3d, "to_dict")
                else dict(self.connectome_3d)
            )
        if self.matryoshka_runtime is not None:
            surgery_meta["matryoshka_order"] = (
                self.matryoshka_runtime.export_metadata()
                if hasattr(self.matryoshka_runtime, "export_metadata")
                else dict(self.matryoshka_runtime)
            )
        cfg["armstrong_surgery"] = surgery_meta
        return cfg

    def pack_directory(
        self,
        model_dir: str | Path,
        out_dir: str | Path,
        num_workers: Optional[int] = None,
        show_progress: bool = False,
    ) -> Dict[str, Any]:
        if num_workers is not None and int(num_workers) < 1:
            raise ValueError("num_workers must be >= 1")

        src = Path(model_dir)
        dst = Path(out_dir)
        if src.resolve() == dst.resolve():
            raise ValueError("out_dir must differ from model_dir to avoid overwriting source shards.")
        dst.mkdir(parents=True, exist_ok=True)

        from safetensors.torch import load_file, save_file

        shards: List[Path] = sorted(
            p for p in src.glob("*.safetensors") if p.name != "ghost_receptors.safetensors"
        )
        if not shards:
            raise FileNotFoundError(f"No .safetensors shards found in {src}")

        eff_workers = max(
            1,
            min(
                int(num_workers) if num_workers is not None else default_num_pack_workers(),
                len(shards),
            ),
        )

        agg_stats: Dict[str, Any] = {
            "params_before": 0,
            "params_after": 0,
            "params_excised": 0,
            "ghost_receptor_params": 0,
            "total_bytes_after": 0,
        }
        all_ghosts: Dict[str, torch.Tensor] = {}
        new_weight_map: Dict[str, str] = {}

        def _process_shard(
            shard_idx: int, shard: Path
        ) -> Tuple[int, str, Dict[str, str], Dict[str, torch.Tensor], Dict[str, int], int]:
            sd = load_file(str(shard))
            packed_sd, ghosts, st = self.pack_state_dict(sd)
            shard_weight_map: Dict[str, str] = {}
            shard_bytes_after = 0
            if packed_sd:
                packed_sd = dict(sorted(packed_sd.items()))
                save_file(packed_sd, str(dst / shard.name))
                for tensor_key, t_val in packed_sd.items():
                    shard_weight_map[tensor_key] = shard.name
                    shard_bytes_after += t_val.numel() * t_val.element_size()
            del sd
            del packed_sd
            return (shard_idx, shard.name, shard_weight_map, ghosts, st, shard_bytes_after)

        pbar = None
        if show_progress:
            try:
                from tqdm import tqdm

                pbar = tqdm(
                    total=len(shards),
                    unit="shards",
                    desc="Packing shards",
                    mininterval=1.0,
                )
            except ImportError:
                pbar = None

        t0 = time.perf_counter()
        results_by_idx: Dict[
            int, Tuple[int, str, Dict[str, str], Dict[str, torch.Tensor], Dict[str, int], int]
        ] = {}
        bytes_processed = 0
        completed_shards = 0

        def _record_progress(shard_bytes: int) -> None:
            nonlocal bytes_processed, completed_shards
            bytes_processed += shard_bytes
            completed_shards += 1
            cur_elapsed = max(time.perf_counter() - t0, 1e-9)
            cur_mb_s = (bytes_processed / (1024.0 * 1024.0)) / cur_elapsed
            if pbar is not None:
                pbar.set_postfix_str(f"{cur_mb_s:.1f} MB/s", refresh=False)
                pbar.update(1)
            elif show_progress:
                print(
                    f"[Armstrong] Packed {completed_shards}/{len(shards)} shards ({cur_mb_s:.1f} MB/s)",
                    file=sys.stderr,
                )

        try:
            if eff_workers == 1:
                for shard_idx, shard in enumerate(shards):
                    res = _process_shard(shard_idx, shard)
                    results_by_idx[res[0]] = res
                    _record_progress(res[5])
            else:
                with ThreadPoolExecutor(max_workers=eff_workers) as executor:
                    futures = [
                        executor.submit(_process_shard, shard_idx, shard)
                        for shard_idx, shard in enumerate(shards)
                    ]
                    for fut in as_completed(futures):
                        res = fut.result()
                        results_by_idx[res[0]] = res
                        _record_progress(res[5])
        finally:
            if pbar is not None:
                pbar.close()

        # Deterministically merge per-shard outputs in strictly sorted shard_idx order
        for shard_idx in range(len(shards)):
            _, _shard_name, shard_weight_map, ghosts, st, shard_bytes_after = results_by_idx[shard_idx]
            new_weight_map.update(shard_weight_map)
            agg_stats["total_bytes_after"] += shard_bytes_after
            all_ghosts.update(ghosts)
            for k, v in st.items():
                agg_stats[k] += v

        if all_ghosts:
            save_file(dict(sorted(all_ghosts.items())), str(dst / "ghost_receptors.safetensors"))

        src_index = src / "model.safetensors.index.json"
        if src_index.exists() or len(shards) > 1:
            index_payload = {
                "metadata": {"total_size": agg_stats["total_bytes_after"]},
                "weight_map": dict(sorted(new_weight_map.items())),
            }
            (dst / "model.safetensors.index.json").write_text(
                json.dumps(index_payload, indent=2), encoding="utf-8"
            )

        src_cfg_path = src / "config.json"
        if src_cfg_path.exists():
            patched_cfg = self.patch_hf_config(json.loads(src_cfg_path.read_text(encoding="utf-8")))
            (dst / "config.json").write_text(json.dumps(patched_cfg, indent=2), encoding="utf-8")

        for fname in ANCILLARY_FILENAMES:
            candidate = src / fname
            if candidate.exists():
                shutil.copy2(candidate, dst / fname)

        self.mask.save_json(dst / "armstrong_laminar_mask.json")

        elapsed = max(time.perf_counter() - t0, 1e-9)
        throughput_mb_s = (agg_stats["total_bytes_after"] / (1024.0 * 1024.0)) / elapsed
        agg_stats["num_workers"] = int(eff_workers)
        agg_stats["shards_packed"] = int(len(shards))
        agg_stats["elapsed_sec"] = round(elapsed, 6)
        agg_stats["throughput_mb_s"] = round(throughput_mb_s, 3)

        (dst / "armstrong_pack_report.json").write_text(json.dumps(agg_stats, indent=2), encoding="utf-8")
        return agg_stats
