#!/usr/bin/env python3
from __future__ import annotations
import argparse
import json
from pathlib import Path
import torch

from armstrong.config import ArmstrongConfig
from armstrong.cortex.chap_surgery import ChapSaliencyProfiler
from armstrong.cortex.substrate import CorticalSubstrate


def _load_weighted_batches(jsonl_path: Path, tokenizer, batch_size: int = 4, max_len: int = 512, device: str = "cuda"):
    rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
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
    for split in ("reason", "trivia", "arith"):
        batches, masks = _load_weighted_batches(
            probes_dir / f"D_{split}.jsonl",
            tokenizer,
            batch_size=args.batch_size,
            max_len=args.max_len,
            device=device,
        )
        print(f"[Armstrong] Profiling split='{split}' across {len(batches)} weighted batches...")
        profiler.accumulate_split(substrate, batches, split, token_masks=masks)

    mask = profiler.build_brodmann_mask()
    mask.save_json(args.out_mask)
    print(f"[Armstrong] Saved Brodmann Laminar Mask to {args.out_mask}")
    print(json.dumps(mask.summary(), indent=2))


if __name__ == "__main__":
    main()
