#!/usr/bin/env python3
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from armstrong.cortex.chap_surgery import BrodmannLaminarMask
from armstrong.cortex.packer import CheckpointSurgicalPacker, default_num_pack_workers


def main() -> None:
    parser = argparse.ArgumentParser(description="Strip excised expert MLPs and export Ghost Receptors.")
    parser.add_argument("--model-dir", required=True, help="Directory with original Qwen3.6-35B-A3B safetensors shards.")
    parser.add_argument("--mask", required=True, help="Path to brodmann_chap_mask.json.")
    parser.add_argument("--out-dir", required=True, help="Output directory for pruned Armstrong checkpoint.")
    parser.add_argument(
        "--num-workers",
        type=int,
        default=default_num_pack_workers(),
        help="Number of parallel worker threads for multi-shard packing (default: min(8, cpu_count)).",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable tqdm shard packing progress bar.",
    )
    args = parser.parse_args()

    mask = BrodmannLaminarMask.load_json(args.mask)
    packer = CheckpointSurgicalPacker(mask)
    report = packer.pack_directory(
        args.model_dir,
        args.out_dir,
        num_workers=args.num_workers,
        show_progress=not args.no_progress,
    )
    print(
        f"[Armstrong] Surgical Packing Complete "
        f"({report['shards_packed']} shards, {report['num_workers']} workers, "
        f"{report['elapsed_sec']:.3f}s, {report['throughput_mb_s']:.3f} MB/s):"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
