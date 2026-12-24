#!/usr/bin/env python3
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time
from typing import Callable, List, Optional, Tuple
import torch

from armstrong.config import ArmstrongConfig
from armstrong.cortex.chap_surgery import ChapSaliencyProfiler
from armstrong.cortex.substrate import CorticalSubstrate
from armstrong.probes import read_jsonl

try:
    from tqdm import tqdm as _tqdm
except ImportError:  # pragma: no cover
    _tqdm = None


def _make_progress_bar(
    split: str, total_batches: int, initial_batch: int = 0
) -> Tuple[Callable[[int, int, int], None], Callable[[], None]]:
    start_t = time.perf_counter()
    state = {"tokens": 0, "last_log": start_t}
    pbar = (
        _tqdm(
            total=total_batches,
            initial=initial_batch,
            desc=f"[Armstrong] CHAP {split}",
            unit="batch",
            mininterval=2.0,
        )
        if _tqdm is not None
        else None
    )

    def _cb(batch_done: int, total: int, batch_tokens: int) -> None:
        state["tokens"] += int(batch_tokens)
        now = time.perf_counter()
        elapsed = max(now - start_t, 1e-6)
        tok_s = state["tokens"] / elapsed
        peak_vram_gb = (
            torch.cuda.max_memory_allocated() / (1024 ** 3)
            if torch.cuda.is_available()
            else 0.0
        )
        if pbar is not None:
            pbar.set_postfix(
                tok_s=f"{tok_s:.0f}",
                peak_vram_gb=f"{peak_vram_gb:.2f}",
                refresh=False,
            )
            delta = batch_done - pbar.n
            if delta > 0:
                pbar.update(delta)
        elif (now - state["last_log"]) >= 2.0 or batch_done >= total:
            state["last_log"] = now
            done_since_start = max(batch_done - initial_batch, 1)
            eta_s = elapsed * max(total - batch_done, 0) / done_since_start
            print(
                f"[Armstrong] CHAP {split}: {batch_done}/{total} | "
                f"{tok_s:.0f} tok/s | ETA {eta_s:.1f}s | peak_vram_gb={peak_vram_gb:.2f}"
            )

    def _close() -> None:
        if pbar is not None:
            pbar.close()

    return _cb, _close


def _load_weighted_batches(jsonl_path: Path, tokenizer, batch_size: int = 4, max_len: int = 512, device: str = "cuda"):
    rows = read_jsonl(jsonl_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    batches, masks = [], []
    for i in range(0, len(rows), batch_size):
        chunk = rows[i : i + batch_size]
        texts = [r["text"] for r in chunk]
        prompts = [r.get("prompt", "") for r in chunk]

        enc = tokenizer(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        weight_mask = enc["attention_mask"].float() * 0.25  # Low weight on prompt framing

        # Emphasize target completion tokens (1.0) where recall / arithmetic / deduction actually occurs
        for b_row, p_str in enumerate(prompts):
            if p_str:
                p_len = len(tokenizer(p_str, truncation=True, max_length=max_len, add_special_tokens=True)["input_ids"])
                valid_len = int(enc["attention_mask"][b_row].sum().item())
                # Handle right-padded vs left-padded tokenizers cleanly
                pad_offset = int((enc["attention_mask"][b_row] == 0).sum().item()) if enc["attention_mask"][b_row, 0] == 0 else 0
                start_target = min(pad_offset + p_len, pad_offset + valid_len)
                weight_mask[b_row, start_target : pad_offset + valid_len] = 1.0

        batches.append(enc["input_ids"].to(device))
        masks.append(weight_mask.to(device))
    return batches, masks


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile Qwen/Qwen3.6-35B-A3B with CHAP & export Brodmann Mask.")
    parser.add_argument("--config", default="configs/armstrong_5090.yaml")
    parser.add_argument("--probes-dir", default="probes")
    parser.add_argument("--quant-mode", default="fp8", choices=["fp8", "bf16_auto"])
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--out-mask", default="artifacts/brodmann_chap_mask.json")
    parser.add_argument(
        "--activation-norm-mode",
        choices=["exact_swiglu", "weight_frobenius"],
        default=None,
        help="Override chap_surgery.activation_norm_mode (default: config value, 'exact_swiglu').",
    )
    parser.add_argument(
        "--no-renormalize-topk",
        action="store_true",
        help="Disable top-k gate renormalization during CHAP profiling.",
    )
    parser.add_argument(
        "--no-active-token-avg",
        action="store_true",
        help="Average CHAP saliency over total split tokens instead of per-expert active hit counts.",
    )
    parser.add_argument(
        "--outlier-lock-ratio",
        type=float,
        default=None,
        help="Override chap_surgery.outlier_expert_lock_ratio (default: config value, 0.02).",
    )
    parser.add_argument(
        "--checkpoint-path",
        default=None,
        help="Optional path to save/resume atomic CHAP profiling checkpoints (.pt).",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=25,
        help="Save CHAP profiling checkpoint every N batches when --checkpoint-path is set.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume CHAP profiling from --checkpoint-path if it exists.",
    )
    args = parser.parse_args()

    from transformers import AutoTokenizer

    cfg = ArmstrongConfig.from_yaml(args.config)
    if args.activation_norm_mode is not None:
        cfg.chap.activation_norm_mode = args.activation_norm_mode
    if args.no_renormalize_topk:
        cfg.chap.renormalize_topk_gates = False
    if args.no_active_token_avg:
        cfg.chap.average_over_active_tokens = False
    if args.outlier_lock_ratio is not None:
        cfg.chap.outlier_expert_lock_ratio = args.outlier_lock_ratio
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(cfg.substrate.hf_repo_id, trust_remote_code=True)
    substrate = CorticalSubstrate.from_pretrained_5090(cfg.substrate, quant_mode=args.quant_mode)

    profiler = ChapSaliencyProfiler(cfg.substrate, cfg.chap)
    probes_dir = Path(args.probes_dir)
    config_fingerprint = profiler.compute_config_fingerprint(
        extra={
            "quant_mode": args.quant_mode,
            "batch_size": args.batch_size,
            "max_len": args.max_len,
            "probes_dir": str(probes_dir),
        }
    )

    completed_splits: List[str] = []
    resume_split: Optional[str] = None
    resume_batch: int = 0
    if args.resume and args.checkpoint_path and Path(args.checkpoint_path).exists():
        meta = profiler.load_checkpoint(args.checkpoint_path, expected_fingerprint=config_fingerprint)
        completed_splits = list(meta.get("completed_splits", []))
        resume_split = meta.get("split") or None
        resume_batch = int(meta.get("next_batch_offset", 0))
        print(
            f"[Armstrong] Resumed CHAP checkpoint from {args.checkpoint_path} "
            f"(completed={completed_splits}, split={resume_split}, next_batch={resume_batch})"
        )

    for split in ("reason", "trivia", "arith"):
        if split in completed_splits:
            print(f"[Armstrong] Skipping completed split='{split}'.")
            continue
        batches, masks = _load_weighted_batches(
            probes_dir / f"D_{split}.jsonl",
            tokenizer,
            batch_size=args.batch_size,
            max_len=args.max_len,
            device=device,
        )
        start_b = resume_batch if split == resume_split else 0
        print(
            f"[Armstrong] Profiling split='{split}' across {len(batches)} weighted batches "
            f"(start_batch={start_b})..."
        )
        progress_cb, close_cb = _make_progress_bar(split, len(batches), initial_batch=start_b)
        try:
            profiler.accumulate_split(
                substrate,
                batches,
                split,
                token_masks=masks,
                start_batch=start_b,
                checkpoint_path=args.checkpoint_path,
                checkpoint_every_batches=args.checkpoint_every if args.checkpoint_path else 0,
                completed_splits=completed_splits,
                config_fingerprint=config_fingerprint,
                progress_callback=progress_cb,
            )
        finally:
            close_cb()
        completed_splits.append(split)
        if args.checkpoint_path:
            profiler.save_checkpoint(
                args.checkpoint_path,
                split=split,
                next_batch_offset=0,
                completed_splits=completed_splits,
                config_fingerprint=config_fingerprint,
            )

    mask = profiler.build_brodmann_mask()
    mask.save_json(args.out_mask)
    print(f"[Armstrong] Saved Brodmann Laminar Mask to {args.out_mask}")
    print(json.dumps(mask.summary(), indent=2))


if __name__ == "__main__":
    main()
