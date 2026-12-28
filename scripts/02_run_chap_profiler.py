#!/usr/bin/env python3
"""
Project Armstrong — Developmental MoE Saliency Profiler (Step 4.1 / Issue 3.2).

Defaults to non-contrastive REAP saliency with the 85/38/75 laminar schedule reading
`data/clean_v110/chap_1969.jsonl` (`prompt` field). Contrastive CHAP subtraction
requires passing `--contrastive-chap` explicitly.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import torch

from armstrong.config import ArmstrongConfig
from armstrong.cortex.chap_surgery import ChapSaliencyProfiler
from armstrong.cortex.local_anchor_loader import probe_local_pretrained_anchors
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
            desc=f"[Armstrong] REAP/CHAP {split}",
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
            pbar.set_postfix(tok_s=f"{tok_s:.0f}", peak_vram_gb=f"{peak_vram_gb:.2f}", refresh=False)
            delta = batch_done - pbar.n
            if delta > 0:
                pbar.update(delta)
        elif (now - state["last_log"]) >= 2.0 or batch_done >= total:
            state["last_log"] = now
            done_since_start = max(batch_done - initial_batch, 1)
            eta_s = elapsed * max(total - batch_done, 0) / done_since_start
            print(
                f"[Armstrong] {split}: {batch_done}/{total} | "
                f"{tok_s:.0f} tok/s | ETA {eta_s:.1f}s | peak_vram_gb={peak_vram_gb:.2f}"
            )

    def _close() -> None:
        if pbar is not None:
            pbar.close()

    return _cb, _close


def load_chap_prompt_batches(
    rows: Sequence[Dict[str, Any]],
    tokenizer: Any,
    *,
    batch_size: int = 4,
    max_len: int = 512,
    device: str = "cpu",
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """Tokenizes `chap_1969.jsonl` rows using their `prompt` field (falling back to `text`)."""
    if getattr(tokenizer, "pad_token_id", None) is None and hasattr(tokenizer, "eos_token"):
        tokenizer.pad_token = tokenizer.eos_token

    batches: List[torch.Tensor] = []
    masks: List[torch.Tensor] = []
    for i in range(0, len(rows), max(1, int(batch_size))):
        chunk = rows[i : i + max(1, int(batch_size))]
        texts = [str(r.get("prompt") or r.get("text") or "").strip() for r in chunk]
        enc = tokenizer(texts, padding=True, truncation=True, max_length=int(max_len), return_tensors="pt")
        batches.append(enc["input_ids"].to(device))
        masks.append(enc["attention_mask"].float().to(device))
    return batches, masks


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Profile Qwen/Qwen3.6-35B-A3B with non-contrastive REAP (default) or explicit --contrastive-chap."
    )
    parser.add_argument("--config", default="configs/armstrong_5090.yaml")
    parser.add_argument(
        "--data-jsonl",
        default="data/clean_v110/chap_1969.jsonl",
        help="Calibration JSONL containing `prompt` fields (default: data/clean_v110/chap_1969.jsonl).",
    )
    parser.add_argument(
        "--contrastive-chap",
        action="store_true",
        help="Enable legacy contrastive CHAP subtraction (default: False, non-contrastive REAP).",
    )
    parser.add_argument("--lambda-trivia", type=float, default=None)
    parser.add_argument("--lambda-arith", type=float, default=None)
    parser.add_argument("--quant-mode", default="fp8", choices=["fp8", "bf16_auto"])
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out-mask", default="artifacts/exploratory_pruning_v111/reap_laminar_85_38_75_mask.json")
    parser.add_argument("--activation-norm-mode", choices=["exact_swiglu", "weight_frobenius"], default=None)
    parser.add_argument("--no-renormalize-topk", action="store_true")
    parser.add_argument("--no-active-token-avg", action="store_true")
    parser.add_argument("--outlier-lock-ratio", type=float, default=None)
    parser.add_argument("--checkpoint-path", default=None)
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    from transformers import AutoTokenizer

    cfg = ArmstrongConfig.from_yaml(args.config)
    if args.contrastive_chap:
        cfg.chap.use_contrastive_chap = True
        cfg.chap.lambda_trivia = float(args.lambda_trivia if args.lambda_trivia is not None else 0.75)
        cfg.chap.lambda_arith = float(args.lambda_arith if args.lambda_arith is not None else 0.75)
    else:
        cfg.chap.use_contrastive_chap = False
        cfg.chap.lambda_trivia = 0.0
        cfg.chap.lambda_arith = 0.0

    if args.activation_norm_mode is not None:
        cfg.chap.activation_norm_mode = args.activation_norm_mode
    if args.no_renormalize_topk:
        cfg.chap.renormalize_topk_gates = False
    if args.no_active_token_avg:
        cfg.chap.average_over_active_tokens = False
    if args.outlier_lock_ratio is not None:
        cfg.chap.outlier_expert_lock_ratio = args.outlier_lock_ratio

    anchor_probe = probe_local_pretrained_anchors()
    if anchor_probe.selected_path:
        cfg.substrate.hf_repo_id = anchor_probe.selected_path

    data_path = Path(args.data_jsonl)
    if not data_path.is_file():
        raise FileNotFoundError(f"Calibration dataset not found: {data_path}")
    rows = read_jsonl(data_path, limit=args.limit)
    if not rows:
        raise ValueError(f"Calibration dataset is empty: {data_path}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(cfg.substrate.hf_repo_id, trust_remote_code=True)
    substrate = CorticalSubstrate.from_pretrained_5090(cfg.substrate, quant_mode=args.quant_mode)

    profiler = ChapSaliencyProfiler(cfg.substrate, cfg.chap)
    config_fingerprint = profiler.compute_config_fingerprint(
        extra={
            "quant_mode": args.quant_mode,
            "batch_size": args.batch_size,
            "max_len": args.max_len,
            "data_jsonl": str(data_path),
            "use_contrastive_chap": cfg.chap.use_contrastive_chap,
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

    if not cfg.chap.use_contrastive_chap:
        split_rows: Dict[str, List[Dict[str, Any]]] = {"reason": list(rows)}
    else:
        # Disjoint domain partition (no double-counting math into both reason and arith!)
        split_rows = {
            "reason": [r for r in rows if str(r.get("domain", "")).lower() not in ("fact", "trivia", "arith")],
            "trivia": [r for r in rows if str(r.get("domain", "")).lower() in ("fact", "trivia")],
            "arith": [r for r in rows if str(r.get("domain", "")).lower() == "arith"],
        }

    for split, s_rows in split_rows.items():
        if split in completed_splits or not s_rows:
            continue
        batches, masks = load_chap_prompt_batches(
            s_rows, tokenizer, batch_size=args.batch_size, max_len=args.max_len, device=device
        )
        start_b = resume_batch if split == resume_split else 0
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

    mask = profiler.build_brodmann_mask()
    out_p = Path(args.out_mask)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    mask.save_json(out_p)
    print(f"[Armstrong] Saved mask ({'contrastive_chap' if cfg.chap.use_contrastive_chap else 'non_contrastive_reap_85_38_75'}) to {out_p}")
    print(json.dumps(mask.summary(), indent=2))


if __name__ == "__main__":
    main()
