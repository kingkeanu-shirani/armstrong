#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Set

from safetensors import safe_open


def validate_checkpoint_dir(checkpoint_dir: str | Path) -> Dict[str, Any]:
    """
    Performs full structural and safetensors integrity verification on a packed
    Project Armstrong checkpoint directory before publishing to Hugging Face Hub.

    Verifies:
      1. Directory exists and is readable.
      2. `config.json` is valid JSON containing `armstrong_surgery` metadata.
      3. `armstrong_laminar_mask.json` is valid JSON with layer counts matching `config.json`.
      4. `ghost_receptors.safetensors` is readable and contains `layer_{l}.full_router_weight`
         for every layer in `armstrong_laminar_mask.json`.
      5. Model `.safetensors` shards exist and are readable; if `model.safetensors.index.json`
         is present, every referenced shard exists, zero dangling shards exist, and every
         shard's keys match `weight_map` exactly.
    """
    ckpt_path = Path(checkpoint_dir)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint directory does not exist: {ckpt_path}")
    if not ckpt_path.is_dir():
        raise ValueError(f"Checkpoint path is not a directory: {ckpt_path}")

    # 1. Validate config.json and armstrong_surgery metadata
    config_path = ckpt_path / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing required config.json in {ckpt_path}")
    try:
        config_data = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {config_path}: {exc}") from exc

    if not isinstance(config_data, dict):
        raise ValueError(f"config.json must be a JSON object: {config_path}")
    surgery_meta = config_data.get("armstrong_surgery")
    if not isinstance(surgery_meta, dict):
        raise ValueError(f"config.json is missing required 'armstrong_surgery' metadata dict: {config_path}")

    cfg_layer_counts = surgery_meta.get("layer_num_experts")
    if not isinstance(cfg_layer_counts, dict) or not cfg_layer_counts:
        raise ValueError(
            f"config.json['armstrong_surgery']['layer_num_experts'] must be a non-empty mapping: {config_path}"
        )

    # 2. Validate armstrong_laminar_mask.json and match against config.json
    mask_filename = str(surgery_meta.get("laminar_mask_file", "armstrong_laminar_mask.json"))
    mask_path = ckpt_path / mask_filename
    if not mask_path.is_file():
        raise FileNotFoundError(f"Missing required laminar mask file: {mask_path}")
    try:
        mask_data = json.loads(mask_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {mask_path}: {exc}") from exc

    if not isinstance(mask_data, dict) or "layers" not in mask_data:
        raise ValueError(f"Malformed armstrong_laminar_mask.json (missing 'layers'): {mask_path}")

    num_layers = int(mask_data["num_layers"])
    num_experts_per_layer = int(mask_data["num_experts_per_layer"])
    mask_layers = mask_data["layers"]
    if not isinstance(mask_layers, dict) or len(mask_layers) != num_layers:
        raise ValueError(
            f"Layer count mismatch in {mask_path}: num_layers={num_layers}, "
            f"len(layers)={len(mask_layers) if isinstance(mask_layers, dict) else 'invalid'}"
        )
    if len(cfg_layer_counts) != num_layers:
        raise ValueError(
            f"Layer count mismatch between config.json ({len(cfg_layer_counts)}) "
            f"and {mask_filename} ({num_layers})."
        )

    expected_layer_indices: List[int] = sorted(int(k) for k in mask_layers.keys())
    for l_idx in expected_layer_indices:
        l_key = str(l_idx)
        if l_key not in cfg_layer_counts:
            raise ValueError(f"Layer {l_idx} present in {mask_filename} but missing from config.json.")
        active_experts = mask_layers[l_key].get("active_experts")
        if not isinstance(active_experts, list):
            raise ValueError(f"Layer {l_idx} in {mask_filename} has invalid 'active_experts'.")
        if int(cfg_layer_counts[l_key]) != len(active_experts):
            raise ValueError(
                f"Layer {l_idx} active expert count mismatch: config.json has {cfg_layer_counts[l_key]}, "
                f"{mask_filename} has {len(active_experts)}."
            )

    # 3. Validate ghost_receptors.safetensors
    ghost_filename = str(surgery_meta.get("ghost_receptors_file", "ghost_receptors.safetensors"))
    ghost_path = ckpt_path / ghost_filename
    if not ghost_path.is_file():
        raise FileNotFoundError(f"Missing required Ghost-Receptor file: {ghost_path}")

    try:
        with safe_open(str(ghost_path), framework="pt") as gf:
            ghost_keys = sorted(gf.keys())
            ghost_key_set = set(ghost_keys)
            expected_ghost_keys = [f"layer_{l_idx}.full_router_weight" for l_idx in expected_layer_indices]
            missing_ghost = [k for k in expected_ghost_keys if k not in ghost_key_set]
            if missing_ghost:
                raise ValueError(
                    f"ghost_receptors.safetensors is missing expected router weights: {missing_ghost[:8]}"
                )
            for k in expected_ghost_keys:
                shape = list(gf.get_slice(k).get_shape())
                if len(shape) != 2 or shape[0] != num_experts_per_layer:
                    raise ValueError(
                        f"Ghost receptor tensor '{k}' has shape {shape}; "
                        f"expected [{num_experts_per_layer}, hidden_size]."
                    )
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Failed to read {ghost_path} as a valid safetensors file: {exc}") from exc

    # 4. Validate model .safetensors shards and optional model.safetensors.index.json
    disk_shards = sorted(
        p.name for p in ckpt_path.glob("*.safetensors") if p.name != ghost_filename
    )
    if not disk_shards:
        raise FileNotFoundError(f"No model .safetensors shards found in {ckpt_path}")

    index_path = ckpt_path / "model.safetensors.index.json"
    has_index_json = index_path.is_file()
    total_model_tensors = 0

    if has_index_json:
        try:
            index_data = json.loads(index_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in {index_path}: {exc}") from exc

        weight_map = index_data.get("weight_map") if isinstance(index_data, dict) else None
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"model.safetensors.index.json must contain a non-empty 'weight_map': {index_path}")

        expected_keys_by_shard: Dict[str, Set[str]] = {}
        for tensor_key, shard_name in weight_map.items():
            if not isinstance(shard_name, str) or not shard_name:
                raise ValueError(f"Invalid shard name for key '{tensor_key}' in {index_path}")
            expected_keys_by_shard.setdefault(shard_name, set()).add(tensor_key)

        referenced_shards = set(expected_keys_by_shard.keys())
        disk_shard_set = set(disk_shards)

        missing_shards = sorted(referenced_shards - disk_shard_set)
        if missing_shards:
            raise FileNotFoundError(
                f"model.safetensors.index.json references missing shard(s): {missing_shards}"
            )
        dangling_shards = sorted(disk_shard_set - referenced_shards)
        if dangling_shards:
            raise ValueError(
                f"Found unreferenced/dangling model shard(s) not in weight_map: {dangling_shards}"
            )

        for shard_name in sorted(referenced_shards):
            shard_file = ckpt_path / shard_name
            try:
                with safe_open(str(shard_file), framework="pt") as sf:
                    actual_keys = set(sf.keys())
            except Exception as exc:
                raise ValueError(f"Failed to read model shard {shard_file}: {exc}") from exc

            expected_keys = expected_keys_by_shard[shard_name]
            missing_keys = sorted(expected_keys - actual_keys)
            extra_keys = sorted(actual_keys - expected_keys)
            if missing_keys or extra_keys:
                raise ValueError(
                    f"Key mismatch in shard '{shard_name}': "
                    f"missing_from_shard={missing_keys[:5]} (n={len(missing_keys)}), "
                    f"extra_in_shard={extra_keys[:5]} (n={len(extra_keys)})"
                )
            total_model_tensors += len(actual_keys)
    else:
        for shard_name in disk_shards:
            shard_file = ckpt_path / shard_name
            try:
                with safe_open(str(shard_file), framework="pt") as sf:
                    shard_keys = list(sf.keys())
            except Exception as exc:
                raise ValueError(f"Failed to read model shard {shard_file}: {exc}") from exc
            if not shard_keys:
                raise ValueError(f"Model shard {shard_file} contains zero tensors.")
            total_model_tensors += len(shard_keys)

    all_files = sorted(p for p in ckpt_path.rglob("*") if p.is_file())
    total_bytes = sum(p.stat().st_size for p in all_files)

    return {
        "valid": True,
        "checkpoint_dir": str(ckpt_path.resolve()),
        "num_layers": num_layers,
        "num_experts_per_layer": num_experts_per_layer,
        "is_uniform_expert_count": bool(surgery_meta.get("is_uniform_expert_count", False)),
        "model_shards": disk_shards,
        "shard_count": len(disk_shards),
        "has_index_json": has_index_json,
        "total_model_tensors": total_model_tensors,
        "ghost_receptor_file": ghost_filename,
        "ghost_receptor_count": len(ghost_keys),
        "ghost_receptor_keys": ghost_keys,
        "total_bytes": int(total_bytes),
        "files_verified": [str(p.relative_to(ckpt_path)) for p in all_files],
    }


def upload_checkpoint_dir(
    checkpoint_dir: str | Path,
    repo_id: str,
    private: bool = True,
    token: str | None = None,
    commit_message: str = "Upload verified Project Armstrong pruned checkpoint",
) -> Dict[str, Any]:
    """Validates and uploads a packed checkpoint directory using `huggingface_hub` v2.x `HfApi`."""
    from huggingface_hub import HfApi

    manifest = validate_checkpoint_dir(checkpoint_dir)
    resolved_token = token or os.environ.get("HF_TOKEN")
    api = HfApi(token=resolved_token)

    repo_url = api.create_repo(
        repo_id=repo_id,
        repo_type="model",
        private=private,
        exist_ok=True,
    )
    commit_info = api.upload_folder(
        repo_id=repo_id,
        folder_path=str(Path(checkpoint_dir)),
        repo_type="model",
        commit_message=commit_message,
    )
    return {
        "dry_run": False,
        "repo_id": repo_id,
        "repo_url": str(repo_url),
        "private": private,
        "commit_url": str(getattr(commit_info, "commit_url", "")),
        "manifest": manifest,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify and upload a packed Project Armstrong checkpoint to Hugging Face Hub (v2.x)."
    )
    parser.add_argument("--checkpoint-dir", required=True, help="Path to packed Armstrong checkpoint directory.")
    parser.add_argument("--repo-id", default=None, help="Target Hugging Face model repo ID (e.g. org/armstrong-18b).")
    parser.add_argument(
        "--private",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Create/upload as a private Hugging Face repository (default: True).",
    )
    parser.add_argument("--token", default=None, help="Hugging Face API token (falls back to HF_TOKEN env var).")
    parser.add_argument(
        "--commit-message",
        default="Upload verified Project Armstrong pruned checkpoint",
        help="Commit message for the Hub upload.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run full local integrity verification and print manifest JSON without network calls.",
    )
    args = parser.parse_args()

    if args.dry_run:
        manifest = validate_checkpoint_dir(args.checkpoint_dir)
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "repo_id": args.repo_id,
                    "private": bool(args.private),
                    "commit_message": args.commit_message,
                    "manifest": manifest,
                },
                indent=2,
            )
        )
        return

    if not args.repo_id:
        parser.error("--repo-id is required unless --dry-run is specified.")

    result = upload_checkpoint_dir(
        checkpoint_dir=args.checkpoint_dir,
        repo_id=args.repo_id,
        private=bool(args.private),
        token=args.token,
        commit_message=args.commit_message,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
