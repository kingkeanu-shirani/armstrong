#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Set

from safetensors import safe_open


def configure_transfer_environment(enable_hf_transfer: bool = False) -> Dict[str, Any]:
    """
    Configures high-bandwidth transfer environment variables for `huggingface_hub` v2.x.

    Sets `HF_XET_HIGH_PERFORMANCE=1` when `enable_hf_transfer=True`, and only sets
    `HF_HUB_ENABLE_HF_TRANSFER=1` when both requested and the `hf_transfer` package is
    installed so `huggingface_hub` v2.x will never fail with an ImportError.
    """
    hf_transfer_installed = importlib.util.find_spec("hf_transfer") is not None
    if enable_hf_transfer:
        os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
        if hf_transfer_installed:
            os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    return {
        "enable_hf_transfer_requested": bool(enable_hf_transfer),
        "hf_transfer_installed": hf_transfer_installed,
        "HF_XET_HIGH_PERFORMANCE": os.environ.get("HF_XET_HIGH_PERFORMANCE", "0"),
        "HF_HUB_ENABLE_HF_TRANSFER": os.environ.get("HF_HUB_ENABLE_HF_TRANSFER", "0"),
    }


def build_pre_upload_summary(manifest: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "shard_count": manifest["shard_count"],
        "model_shards_total_bytes": manifest["model_shards_total_bytes"],
        "model_shards_total_mb": manifest["model_shards_total_mb"],
        "ghost_receptors_bytes": manifest["ghost_receptors_bytes"],
        "ghost_receptors_mb": manifest["ghost_receptors_mb"],
        "total_files": len(manifest["files_verified"]),
        "total_bytes": manifest["total_bytes"],
        "total_mb": manifest["total_mb"],
        "shard_sizes_bytes": manifest["shard_sizes_bytes"],
    }


def _log_pre_upload_summary(manifest: Dict[str, Any], transfer_config: Dict[str, Any]) -> None:
    print(
        f"[Armstrong HF Upload] Pre-upload check: {manifest['shard_count']} model shard(s) "
        f"({manifest['model_shards_total_mb']:.3f} MB), "
        f"{manifest['ghost_receptor_file']} ({manifest['ghost_receptors_mb']:.3f} MB), "
        f"{len(manifest['files_verified'])} total files ({manifest['total_mb']:.3f} MB).",
        file=sys.stderr,
    )
    for shard_name, size_bytes in manifest["shard_sizes_bytes"].items():
        size_mb = size_bytes / (1024.0 * 1024.0)
        print(f"  - {shard_name}: {size_mb:.3f} MB ({size_bytes} bytes)", file=sys.stderr)
    print(
        f"[Armstrong HF Upload] Transfer config: "
        f"HF_XET_HIGH_PERFORMANCE={transfer_config['HF_XET_HIGH_PERFORMANCE']}, "
        f"HF_HUB_ENABLE_HF_TRANSFER={transfer_config['HF_HUB_ENABLE_HF_TRANSFER']} "
        f"(hf_transfer_installed={transfer_config['hf_transfer_installed']})",
        file=sys.stderr,
    )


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
    shard_sizes_bytes = {
        shard_name: int((ckpt_path / shard_name).stat().st_size)
        for shard_name in disk_shards
    }
    model_shards_total_bytes = int(sum(shard_sizes_bytes.values()))
    ghost_receptors_bytes = int(ghost_path.stat().st_size)

    return {
        "valid": True,
        "checkpoint_dir": str(ckpt_path.resolve()),
        "num_layers": num_layers,
        "num_experts_per_layer": num_experts_per_layer,
        "is_uniform_expert_count": bool(surgery_meta.get("is_uniform_expert_count", False)),
        "model_shards": disk_shards,
        "shard_count": len(disk_shards),
        "shard_sizes_bytes": shard_sizes_bytes,
        "model_shards_total_bytes": model_shards_total_bytes,
        "model_shards_total_mb": round(model_shards_total_bytes / (1024.0 * 1024.0), 3),
        "has_index_json": has_index_json,
        "total_model_tensors": total_model_tensors,
        "ghost_receptor_file": ghost_filename,
        "ghost_receptor_count": len(ghost_keys),
        "ghost_receptor_keys": ghost_keys,
        "ghost_receptors_bytes": ghost_receptors_bytes,
        "ghost_receptors_mb": round(ghost_receptors_bytes / (1024.0 * 1024.0), 3),
        "total_bytes": int(total_bytes),
        "total_mb": round(total_bytes / (1024.0 * 1024.0), 3),
        "files_verified": [str(p.relative_to(ckpt_path)) for p in all_files],
    }


def verify_health_report_for_publish(
    checkpoint_dir: str | Path,
    health_report_path: str | Path | None = None,
) -> Dict[str, Any]:
    """Fail-closed publish gate (Issues 4.2 & 6.3): refuses publishing unless a passing
    health report exists for the EXACT content-addressed weights in `checkpoint_dir`.
    """
    from armstrong.cortex.checkpoint_health_audit import audit_checkpoint_reports
    from armstrong.rsi.ring0_evaluator import compute_checkpoint_weights_digest

    ckpt_path = Path(checkpoint_dir)
    rep_path = Path(health_report_path) if health_report_path is not None else (ckpt_path / "checkpoint_health_report.json")
    if not rep_path.is_file():
        raise ValueError(
            f"Refusing to publish {ckpt_path}: missing required passing health report at {rep_path}."
        )
    try:
        raw = json.loads(rep_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Refusing to publish {ckpt_path}: corrupted health report JSON at {rep_path}: {exc}") from exc
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"Refusing to publish {ckpt_path}: empty health report at {rep_path}.")

    actual_digest = compute_checkpoint_weights_digest(ckpt_path)
    reported_digest = str(raw.get("weights_digest", "")).strip().lower()
    if not reported_digest or reported_digest != actual_digest:
        raise ValueError(
            f"Refusing to publish {ckpt_path}: health report weights_digest mismatch "
            f"(report={reported_digest!r} vs actual={actual_digest!r})."
        )

    audit = audit_checkpoint_reports(
        stage1_proof2_report=raw.get("stage1_proof2_report"),
        stage2_omega_report=raw.get("stage2_omega_report"),
        live_metrics=raw.get("live_metrics"),
    )
    if not audit.healthy or raw.get("healthy") is False:
        raise ValueError(
            f"Refusing to publish {ckpt_path}: checkpoint failed health audit: {audit.reasons}"
        )
    return {
        "health_report_path": str(rep_path.resolve()),
        "weights_digest": actual_digest,
        "healthy": True,
        "audit": audit.to_dict(),
    }


def upload_checkpoint_dir(
    checkpoint_dir: str | Path,
    repo_id: str,
    private: bool = True,
    token: str | None = None,
    commit_message: str = "Upload verified Project Armstrong pruned checkpoint",
    enable_hf_transfer: bool = False,
    health_report_path: str | Path | None = None,
) -> Dict[str, Any]:
    """Validates checkpoint integrity AND passing health report for exact weights before publishing."""
    from armstrong.integrity.anti_regression_gates import validate_anchor_repo_allowed

    validate_anchor_repo_allowed(repo_id)
    transfer_config = configure_transfer_environment(enable_hf_transfer=enable_hf_transfer)

    manifest = validate_checkpoint_dir(checkpoint_dir)
    health_gate = verify_health_report_for_publish(checkpoint_dir, health_report_path=health_report_path)

    from huggingface_hub import HfApi

    pre_upload_summary = build_pre_upload_summary(manifest)
    _log_pre_upload_summary(manifest, transfer_config)

    resolved_token = token or os.environ.get("HF_TOKEN")
    api = HfApi(token=resolved_token)

    repo_url = api.create_repo(
        repo_id=repo_id,
        repo_type="model",
        private=private,
        exist_ok=True,
    )
    t0 = time.perf_counter()
    commit_info = api.upload_folder(
        repo_id=repo_id,
        folder_path=str(Path(checkpoint_dir)),
        repo_type="model",
        commit_message=commit_message,
    )
    elapsed_sec = max(time.perf_counter() - t0, 1e-9)
    total_mb = manifest["total_bytes"] / (1024.0 * 1024.0)
    upload_mb_s = total_mb / elapsed_sec
    print(
        f"[Armstrong HF Upload] Upload complete in {elapsed_sec:.3f}s "
        f"({total_mb:.3f} MB @ {upload_mb_s:.3f} MB/s).",
        file=sys.stderr,
    )
    return {
        "dry_run": False,
        "repo_id": repo_id,
        "repo_url": str(repo_url),
        "private": private,
        "commit_url": str(getattr(commit_info, "commit_url", "")),
        "elapsed_sec": round(elapsed_sec, 6),
        "total_mb": round(total_mb, 3),
        "upload_mb_s": round(upload_mb_s, 3),
        "transfer_config": transfer_config,
        "pre_upload_summary": pre_upload_summary,
        "health_gate": health_gate,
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
    parser.add_argument(
        "--enable-hf-transfer",
        action="store_true",
        help="Enable high-bandwidth transfer settings (HF_XET_HIGH_PERFORMANCE=1 and HF_HUB_ENABLE_HF_TRANSFER=1 if installed).",
    )
    parser.add_argument(
        "--health-report",
        default=None,
        help="Path to passing checkpoint health report JSON bound to this checkpoint's weights_digest.",
    )
    args = parser.parse_args()

    if args.dry_run:
        transfer_config = configure_transfer_environment(enable_hf_transfer=bool(args.enable_hf_transfer))
        manifest = validate_checkpoint_dir(args.checkpoint_dir)
        health_gate = verify_health_report_for_publish(args.checkpoint_dir, health_report_path=args.health_report)
        pre_upload_summary = build_pre_upload_summary(manifest)
        _log_pre_upload_summary(manifest, transfer_config)
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "repo_id": args.repo_id,
                    "private": bool(args.private),
                    "commit_message": args.commit_message,
                    "transfer_config": transfer_config,
                    "pre_upload_summary": pre_upload_summary,
                    "health_gate": health_gate,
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
        enable_hf_transfer=bool(args.enable_hf_transfer),
        health_report_path=args.health_report,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
