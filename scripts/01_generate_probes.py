#!/usr/bin/env python3
from __future__ import annotations
import argparse
from armstrong.probes import write_probes_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Build D_reason, D_trivia, and D_arith CHAP JSONL probes.")
    parser.add_argument("--out-dir", default="probes")
    parser.add_argument("--count-per-split", type=int, default=500)
    parser.add_argument("--seed", type=int, default=1969)
    args = parser.parse_args()

    paths = write_probes_jsonl(args.out_dir, count_per_split=args.count_per_split, seed=args.seed)
    for name, path in paths.items():
        print(f"[Armstrong] Generated {name} probes -> {path}")


if __name__ == "__main__":
    main()
