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
        pack_format: Optional[str] = None,
        pack_profile: str = "routed_only_bf16",
        pack_group_size: int = 128,
        pack_use_hadamard: bool = True,
        pack_hadamard_seed: int = 1969,
        eora_metadata: Optional[Dict[str, Any]] = None,
        quilt_slot_biases: Optional[Dict[int, torch.Tensor]] = None,
        light_subnet_layers: Optional[Dict[str, Any]] = None,
        more_r2_pool_map: Optional[Dict[int, int]] = None,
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
        self.pack_format: Optional[str] = pack_format
        self.pack_profile: str = str(pack_profile)
        self.pack_group_size: int = int(pack_group_size)
        self.pack_use_hadamard: bool = bool(pack_use_hadamard)
        self.pack_hadamard_seed: int = int(pack_hadamard_seed)
        self.eora_metadata: Optional[Dict[str, Any]] = dict(eora_metadata) if eora_metadata is not None else None
        self.quilt_slot_biases: Dict[int, torch.Tensor] = dict(quilt_slot_biases or {})
        self.light_subnet_layers: Optional[Dict[str, Any]] = dict(light_subnet_layers) if light_subnet_layers is not None else None
        self.more_r2_pool_map: Optional[Dict[int, int]] = {int(k): int(v) for k, v in more_r2_pool_map.items()} if more_r2_pool_map else None
        self._last_bitpack_meta: Optional[Dict[str, Any]] = None
        self._last_bitpack_stats: Optional[Dict[str, Any]] = None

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
        if self._last_bitpack_meta is not None:
            surgery_meta["bitpack"] = self._last_bitpack_meta
        if self.eora_metadata is not None:
            surgery_meta["eora_compensation"] = self.eora_metadata
        if self.quilt_slot_biases:
            surgery_meta["quilt_bias_layers"] = sorted(int(k) for k in self.quilt_slot_biases.keys())
            surgery_meta["quilt_bias_bytes"] = int(sum(int(t.numel()) * int(t.element_size()) for t in self.quilt_slot_biases.values()))
        if self.light_subnet_layers is not None:
            surgery_meta["light_subnet_layers"] = self.light_subnet_layers
        if self.more_r2_pool_map is not None:
            surgery_meta["more_r2_pool_map"] = {str(k): int(v) for k, v in sorted(self.more_r2_pool_map.items())}
        cfg["armstrong_surgery"] = surgery_meta
        return cfg

    def pack_in_memory_substrate(
        self,
        substrate: Any,
        out_dir: str | Path,
        *,
        raw_config: Optional[Dict[str, Any]] = None,
        source_dir: Optional[str | Path] = None,
        export_mask: Optional[BrodmannLaminarMask] = None,
        max_shard_bytes: int = 4_500_000_000,
    ) -> Dict[str, Any]:
        """
        Exports a live ``CorticalSubstrate`` directly to a physically packed directory
        (optionally bit-packed as ``ternary_uint8``, ``mixed2p5_uint8``, or
        ``hybrid_hub4_uint8`` via ``BitPackedSafetensorsCodec``), writing single or sharded
        ``.safetensors``, ``model.safetensors.index.json``, ``ghost_receptors.safetensors``,
        ``config.json``, ``armstrong_laminar_mask.json``, ``bitpack_manifest.json`` (when
        bit-packed), copied tokenizer/processor assets (when ``source_dir`` is given), and
        ``armstrong_pack_report.json``.
        """
        from safetensors.torch import save_file

        dst = Path(out_dir)
        dst.mkdir(parents=True, exist_ok=True)
        sd_raw = {k: v.detach().cpu().contiguous() for k, v in substrate.model.state_dict().items()}
        preserved_mtp = getattr(substrate, "preserved_mtp_state_dict", None) or {}
        for k, v in preserved_mtp.items():
            if k not in sd_raw:
                sd_raw[k] = v.detach().cpu().contiguous()
        packed_sd, ghost_bank, stats = self.pack_state_dict(sd_raw)
        # Preserve original unpruned ghost router weights whenever attached to substrate
        if getattr(substrate, "ghost_router_weights", None):
            for l_idx, g_w in sorted(substrate.ghost_router_weights.items()):
                g_key = f"layer_{int(l_idx)}.full_router_weight"
                cur_g = ghost_bank.get(g_key)
                if cur_g is None or int(g_w.shape[0]) > int(cur_g.shape[0]):
                    ghost_bank[g_key] = g_w.detach().cpu().contiguous()
        for l_idx, q_bias in sorted(self.quilt_slot_biases.items()):
            ghost_bank[f"layer_{int(l_idx)}.quilt_static_bias"] = q_bias.detach().to(dtype=torch.bfloat16).cpu().contiguous()

        bytes_unquant_total = sum(int(t.numel()) * int(t.element_size()) for t in packed_sd.values())
        bytes_unquant_routed = sum(
            int(t.numel()) * int(t.element_size())
            for k, t in packed_sd.items()
            if (".mlp.experts." in k) and (".shared_expert" not in k)
        )
        bitpack_stats: Optional[Dict[str, Any]] = None
        if self.pack_format is not None:
            from armstrong.cortex.compression_resilience import BitPackedSafetensorsCodec

            codec = BitPackedSafetensorsCodec(
                pack_format=self.pack_format,
                pack_profile=self.pack_profile,
                group_size=self.pack_group_size,
                use_hadamard=self.pack_use_hadamard,
                hadamard_seed=self.pack_hadamard_seed,
            )
            packed_sd, bitpack_meta, bitpack_stats = codec.pack_expert_state_dict(packed_sd, self.mask)
            self._last_bitpack_meta = bitpack_meta
            self._last_bitpack_stats = bitpack_stats

        # Write single or sharded .safetensors + model.safetensors.index.json
        sorted_items = sorted(packed_sd.items())
        est_total = sum(int(t.numel()) * int(t.element_size()) for _, t in sorted_items)
        weight_map: Dict[str, str] = {}
        shard_files: List[Path] = []
        if est_total <= max_shard_bytes:
            model_file = dst / "model.safetensors"
            save_file(dict(sorted_items), str(model_file))
            shard_files.append(model_file)
            for k, _ in sorted_items:
                weight_map[k] = model_file.name
        else:
            chunks: List[List[Tuple[str, torch.Tensor]]] = []
            cur_chunk: List[Tuple[str, torch.Tensor]] = []
            cur_bytes = 0
            for k, t in sorted_items:
                b = int(t.numel()) * int(t.element_size())
                if cur_chunk and (cur_bytes + b > max_shard_bytes):
                    chunks.append(cur_chunk)
                    cur_chunk = []
                    cur_bytes = 0
                cur_chunk.append((k, t))
                cur_bytes += b
            if cur_chunk:
                chunks.append(cur_chunk)
            n_shards = len(chunks)
            for idx, chunk in enumerate(chunks, start=1):
                s_name = f"model-{idx:05d}-of-{n_shards:05d}.safetensors"
                s_file = dst / s_name
                save_file(dict(chunk), str(s_file))
                shard_files.append(s_file)
                for k, _ in chunk:
                    weight_map[k] = s_name

        physical_model_bytes = sum(int(sf.stat().st_size) for sf in shard_files)
        total_bytes_after = sum(int(t.numel()) * int(t.element_size()) for t in packed_sd.values())
        (dst / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "metadata": {"total_size": int(total_bytes_after)},
                    "weight_map": dict(sorted(weight_map.items())),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        ghost_bytes = 0
        if ghost_bank:
            g_file = dst / "ghost_receptors.safetensors"
            save_file(dict(sorted(ghost_bank.items())), str(g_file))
            ghost_bytes = int(g_file.stat().st_size)

        if self._last_bitpack_meta is not None:
            manifest_payload = {
                "schema": "armstrong_bitpack_manifest_v2" if self.pack_profile == "option_a" else "armstrong_bitpack_manifest_v1",
                "pack_format": self.pack_format,
                "pack_profile": self.pack_profile,
                "group_size": self.pack_group_size,
                "use_hadamard": self.pack_use_hadamard,
                "hadamard_seed": self.pack_hadamard_seed,
                "stats": bitpack_stats,
                "metadata": self._last_bitpack_meta,
            }
            (dst / "bitpack_manifest.json").write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")

        if raw_config is None:
            cfg_obj = getattr(substrate.model, "config", None)
            if cfg_obj is not None and hasattr(cfg_obj, "to_dict"):
                raw_config = cfg_obj.to_dict()
            else:
                raw_config = {
                    "model_type": substrate.cfg.model_type,
                    "architectures": [substrate.cfg.architecture],
                    "num_hidden_layers": substrate.cfg.num_hidden_layers,
                    "hidden_size": substrate.cfg.hidden_size,
                    "num_experts": substrate.cfg.num_experts,
                    "num_experts_per_tok": substrate.cfg.num_experts_per_tok,
                    "moe_intermediate_size": substrate.cfg.moe_intermediate_size,
                    "shared_expert_intermediate_size": substrate.cfg.shared_expert_intermediate_size,
                    "full_attention_interval": substrate.cfg.full_attention_interval,
                    "mtp_num_hidden_layers": substrate.cfg.mtp_num_hidden_layers,
                    "max_position_embeddings": substrate.cfg.max_position_embeddings,
                    "vocab_size": substrate.cfg.vocab_size,
                }
        if export_mask is not None:
            saved_mask = export_mask
            orig_packer = CheckpointSurgicalPacker(
                export_mask,
                surgery_generation=self.surgery_generation,
                connectome_3d=self.connectome_3d,
                matryoshka_runtime=self.matryoshka_runtime,
                pack_format=self.pack_format,
                pack_profile=self.pack_profile,
                pack_group_size=self.pack_group_size,
                pack_use_hadamard=self.pack_use_hadamard,
                pack_hadamard_seed=self.pack_hadamard_seed,
                eora_metadata=self.eora_metadata,
                quilt_slot_biases=self.quilt_slot_biases,
                light_subnet_layers=self.light_subnet_layers,
                more_r2_pool_map=self.more_r2_pool_map,
            )
            orig_packer._last_bitpack_meta = self._last_bitpack_meta
            patched_cfg = orig_packer.patch_hf_config(raw_config)
        else:
            saved_mask = self.mask
            patched_cfg = self.patch_hf_config(raw_config)
        (dst / "config.json").write_text(json.dumps(patched_cfg, indent=2), encoding="utf-8")
        saved_mask.save_json(dst / "armstrong_laminar_mask.json")

        if source_dir is not None:
            src_path = Path(source_dir)
            if src_path.is_dir():
                for fname in ANCILLARY_FILENAMES:
                    candidate = src_path / fname
                    if candidate.is_file() and candidate.resolve() != (dst / fname).resolve():
                        shutil.copy2(candidate, dst / fname)

        report = {
            **stats,
            "pack_format": self.pack_format or "unpacked_dense",
            "pack_profile": self.pack_profile,
            "bytes_before_bitpack": int(bytes_unquant_total),
            "routed_bytes_before_bitpack": int(bytes_unquant_routed),
            "total_bytes_after": int(total_bytes_after),
            "shard_count": len(shard_files),
            "physical_model_safetensors_bytes": physical_model_bytes,
            "physical_ghost_safetensors_bytes": ghost_bytes,
            "physical_total_safetensors_bytes": physical_model_bytes + ghost_bytes,
            "bitpack_stats": bitpack_stats,
            "eora_compensation": self.eora_metadata,
        }
        (dst / "armstrong_pack_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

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
