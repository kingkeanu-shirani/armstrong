#!/usr/bin/env python3
from __future__ import annotations
import argparse
import json
from pathlib import Path
import torch

from armstrong.config import ArmstrongConfig
from armstrong.cortex.chap_surgery import ChapSaliencyProfiler
from armstrong.cortex.substrate import CorticalSubstrate


def _load_tokenized_batches(jsonl_path: Path, tokenizer, batch_size: int = 4, max_len: int = 256, device: str = "cuda"):
    texts = [json.loads(line)["text"] for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    batches = []
    for i in range(0, len(texts), batch_size):
        enc = tokenizer(
            texts[i : i + batch_size],
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        batches.append(enc["input_ids"].to(device))
    return batches


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile Qwen/Qwen3.6-35B-A3B with CHAP & export Brodmann Mask.")
    parser.add_argument("--config", default="configs/armstrong_5090.yaml")
    parser.add_argument("--probes-dir", default="probes")
    parser.add_argument("--quant-mode", default="fp8", choices=["fp8", "bf16_auto"])
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--out-mask", default="artifacts/brodmann_chap_mask.json")
    args = parser.parse_args()

    from transformers import AutoTokenizer

    cfg = ArmstrongConfig.from_yaml(args.config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(cfg.substrate.hf_repo_id, trust_remote_code=True)
    substrate = CorticalSubstrate.from_pretrained_5090(cfg.substrate, quant_mode=args.quant_mode)

    profiler = ChapSaliencyProfiler(cfg.substrate, cfg.chap)
    probes_dir = Path(args.probes_dir)
    for split in ("reason", "trivia", "arith"):
        batches = _load_tokenized_batches(probes_dir / f"D_{split}.jsonl", tokenizer, batch_size=args.batch_size, device=device)
        print(f"[Armstrong] Profiling split='{split}' across {len(batches)} batches...")
        profiler.accumulate_split(substrate, batches, split)

    mask = profiler.build_brodmann_mask()
    mask.save_json(args.out_mask)
    print(f"[Armstrong] Saved Brodmann Laminar Mask to {args.out_mask}")
    print(json.dumps(mask.summary(), indent=2))


if __name__ == "__main__":
    main()
