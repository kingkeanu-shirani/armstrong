"""
Project Armstrong — Local Pretrained Anchor Resolver (Ring-1).

Scans local Hugging Face / WSL2 / project checkpoint directories for complete
local weight shard sets (verifying real `.safetensors` / `.bin` files exist,
never mistaking metadata-only caches for loaded weights).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import os
from pathlib import Path
import random
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_CACHE_DIRS: Tuple[str, ...] = (
    "~/armstrong_recovery/models",
    "~/armstrong_recovery/checkpoints",
    "~/.cache/huggingface/hub",
    "/tmp/hf_nvme",
    "checkpoints",
)
_WEIGHT_EXTS: Tuple[str, ...] = (".safetensors", ".bin")
_NON_MODEL_WEIGHT_NAMES = frozenset({"ghost_receptors.safetensors"})
_MODEL_DIR_KEYWORDS: Tuple[str, ...] = ("qwen3", "qwen3.5", "qwen3_5", "qwen3.6", "qwen3_6", "armstrong")
_SPACE_RE = re.compile(r"\s+")


def _norm_text_sha256(text: str) -> str:
    norm = _SPACE_RE.sub(" ", str(text).strip().lower())
    return hashlib.sha256(norm.encode("utf-8", errors="ignore")).hexdigest()


def _probe_cuda_status() -> Dict[str, Any]:
    cuda_ok = bool(torch.cuda.is_available())
    device_name: Optional[str] = None
    sm_tag: Optional[str] = None
    total_vram_gib: float = 0.0
    if cuda_ok:
        try:
            props = torch.cuda.get_device_properties(0)
            device_name = str(props.name)
            sm_tag = f"sm_{props.major}{props.minor}"
            total_vram_gib = round(float(props.total_memory) / float(1024 ** 3), 3)
        except (RuntimeError, AssertionError, ValueError):
            pass
    return {
        "cuda_available": cuda_ok,
        "device_name": device_name,
        "compute_capability": sm_tag,
        "is_blackwell_sm120": sm_tag == "sm_120",
        "total_vram_gib": total_vram_gib,
        "nvidia_dev_present": Path("/dev/nvidia0").exists(),
    }


def _inspect_candidate_model_dir(cand_dir: Path) -> Optional[Dict[str, Any]]:
    if not cand_dir.is_dir():
        return None
    name_low = cand_dir.name.lower()
    # Ignore HF dataset caches
    if name_low.startswith("datasets--"):
        return None

    # Resolve HF hub snapshot directory if present
    scan_dirs: List[Path] = [cand_dir]
    snap_root = cand_dir / "snapshots"
    if snap_root.is_dir():
        snaps = sorted((p for p in snap_root.iterdir() if p.is_dir()), key=lambda p: p.name)
        if snaps:
            scan_dirs = [snaps[-1]]

    active_dir = scan_dirs[0]
    cfg_path = active_dir / "config.json"
    idx_path = active_dir / "model.safetensors.index.json"
    if not cfg_path.is_file() and not idx_path.is_file():
        return None

    weight_files: List[Path] = []
    for ext in _WEIGHT_EXTS:
        for p in active_dir.glob(f"*{ext}"):
            if p.name in _NON_MODEL_WEIGHT_NAMES:
                continue
            if p.is_file() or p.is_symlink():
                try:
                    if p.stat().st_size > 0:
                        weight_files.append(p)
                except OSError:
                    continue

    expected_shards = 0
    if idx_path.is_file():
        try:
            idx_obj = json.loads(idx_path.read_text(encoding="utf-8"))
            wmap = idx_obj.get("weight_map", {})
            if isinstance(wmap, dict) and wmap:
                expected_shards = len(set(str(v) for v in wmap.values()))
        except (OSError, json.JSONDecodeError, ValueError):
            expected_shards = 0

    total_bytes = 0
    for wf in weight_files:
        try:
            total_bytes += int(wf.stat().st_size)
        except OSError:
            continue

    num_layers: Optional[int] = None
    model_type: Optional[str] = None
    if cfg_path.is_file():
        try:
            cfg_obj = json.loads(cfg_path.read_text(encoding="utf-8"))
            model_type = str(cfg_obj.get("model_type", "")) or None
            tcfg = cfg_obj.get("text_config", cfg_obj)
            if isinstance(tcfg, dict) and tcfg.get("num_hidden_layers") is not None:
                num_layers = int(tcfg["num_hidden_layers"])
        except (OSError, json.JSONDecodeError, ValueError, TypeError):
            pass

    shard_count = len(weight_files)
    is_complete = shard_count > 0 and (expected_shards == 0 or shard_count >= expected_shards)
    return {
        "name": cand_dir.name,
        "path": str(active_dir),
        "model_type": model_type,
        "num_layers": num_layers,
        "expected_shards": expected_shards,
        "present_weight_shards": shard_count,
        "total_weight_bytes": total_bytes,
        "total_weight_gib": round(total_bytes / float(1024 ** 3), 4),
        "is_complete_weights": is_complete,
        "metadata_only": shard_count == 0,
    }


@dataclass
class LocalAnchorProbe:
    """Result of probing local caches for pretrained Qwen3 / Qwen3.6 anchor weights."""

    selected_mode: str
    selected_path: Optional[str]
    selected_reason: str
    cuda_status: Dict[str, Any]
    roots_probed: List[str]
    candidates_found: List[Dict[str, Any]] = field(default_factory=list)
    requires_wake_micro_bootstrap: bool = True
    cloud_api_called: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def probe_local_pretrained_anchors(
    *,
    repo_root: Optional[Path] = None,
    extra_dirs: Sequence[Path | str] = (),
    compact_max_gib: float = 8.0,
) -> LocalAnchorProbe:
    """
    Probes local Hugging Face / WSL2 / project checkpoint directories for complete
    cached pretrained Qwen3 / Qwen3.6 causal or MoE anchors without any network access.
    """
    base_root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[3]
    cuda_status = _probe_cuda_status()

    raw_roots: List[Path] = []
    for entry in DEFAULT_CACHE_DIRS:
        p = Path(os.path.expanduser(entry))
        if not p.is_absolute():
            p = base_root / p
        raw_roots.append(p)
    for entry in extra_dirs:
        raw_roots.append(Path(os.path.expanduser(str(entry))))

    seen_roots: set[str] = set()
    roots_probed: List[str] = []
    candidates: List[Dict[str, Any]] = []

    for r in raw_roots:
        r_str = str(r)
        if r_str in seen_roots:
            continue
        seen_roots.add(r_str)
        roots_probed.append(r_str)
        if not r.is_dir():
            continue
        # Check if root itself is a checkpoint dir
        self_info = _inspect_candidate_model_dir(r)
        if self_info is not None:
            candidates.append(self_info)
            continue
        for child in sorted(r.iterdir(), key=lambda p: p.name):
            if not child.is_dir():
                continue
            low = child.name.lower()
            if not any(kw in low for kw in _MODEL_DIR_KEYWORDS):
                continue
            info = _inspect_candidate_model_dir(child)
            if info is not None:
                candidates.append(info)

    complete = [c for c in candidates if c["is_complete_weights"]]
    # Prefer 40L clean base on CUDA sm_120 (or large VRAM GPU), else compact CPU-runnable anchor
    if cuda_status["cuda_available"] and cuda_status["total_vram_gib"] >= 15.0:
        large_40l = [
            c for c in complete
            if (c.get("num_layers") or 0) >= 40
            and ("v070" not in c["name"].lower())
        ]
        if large_40l:
            pick = large_40l[0]
            mode = "local_pretrained_40l_cuda" if cuda_status["is_blackwell_sm120"] else "local_pretrained_40l_gpu"
            return LocalAnchorProbe(
                selected_mode=mode,
                selected_path=pick["path"],
                selected_reason=f"Complete local 40L clean anchor verified ({pick['present_weight_shards']} shards, {pick['total_weight_gib']} GiB).",
                cuda_status=cuda_status,
                roots_probed=roots_probed,
                candidates_found=candidates,
                requires_wake_micro_bootstrap=False,
            )

    compact = sorted(
        (c for c in complete if float(c["total_weight_gib"]) <= float(compact_max_gib)),
        key=lambda c: float(c["total_weight_gib"]),
    )
    if compact:
        pick = compact[0]
        return LocalAnchorProbe(
            selected_mode="local_pretrained_compact",
            selected_path=pick["path"],
            selected_reason=f"Complete compact local anchor verified ({pick['present_weight_shards']} shards, {pick['total_weight_gib']} GiB <= {compact_max_gib} GiB).",
            cuda_status=cuda_status,
            roots_probed=roots_probed,
            candidates_found=candidates,
            requires_wake_micro_bootstrap=False,
        )

    meta_only_cnt = sum(1 for c in candidates if c["metadata_only"])
    host_tag = f"cuda={cuda_status['cuda_available']}" + (
        f"/{cuda_status['compute_capability']}" if cuda_status["compute_capability"] else "/cpu_only"
    )
    reason = (
        f"no_complete_local_weight_shards_found (metadata_only_dirs={meta_only_cnt}, {host_tag})"
    )
    return LocalAnchorProbe(
        selected_mode="no_local_pretrained_anchor",
        selected_path=None,
        selected_reason=reason,
        cuda_status=cuda_status,
        roots_probed=roots_probed,
        candidates_found=candidates,
        requires_wake_micro_bootstrap=False,
    )


def verify_corpus_disjoint_from_eval_prompts(
    corpus_examples: Sequence[Dict[str, str]],
    eval_prompts: Sequence[str],
) -> Dict[str, Any]:
    """
    Strictly verifies zero exact/normalized prompt overlap between training/calibration
    examples and caller-provided evaluation prompts. Raises ``ValueError`` if overlap > 0.
    """
    corpus_hashes = {_norm_text_sha256(ex["prompt"].split("\nANSWER:")[0].split("\nOUTPUT_GRID=")[0]) for ex in corpus_examples}
    eval_hashes = {_norm_text_sha256(p) for p in eval_prompts if str(p).strip()}
    raw_corpus_hashes = {_norm_text_sha256(ex["prompt"]) for ex in corpus_examples}
    overlap = (corpus_hashes | raw_corpus_hashes) & eval_hashes
    result = {
        "corpus_unique_prompts": len(corpus_hashes),
        "eval_unique_prompts": len(eval_hashes),
        "overlap_count": len(overlap),
        "passed": len(overlap) == 0,
    }
    if overlap:
        raise ValueError(
            f"Corpus leaked {len(overlap)} overlapping prompt(s) into eval split!"
        )
    return result


__all__ = [
    "DEFAULT_CACHE_DIRS",
    "LocalAnchorProbe",
    "probe_local_pretrained_anchors",
    "verify_corpus_disjoint_from_eval_prompts",
]
