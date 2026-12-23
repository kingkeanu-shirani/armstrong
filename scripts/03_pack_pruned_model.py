#!/usr/bin/env python3
from __future__ import annotations
import argparse
import json
from armstrong.cortex.chap_surgery import BrodmannLaminarMask
from armstrong.cortex.packer import CheckpointSurgicalPacker


def main() -> None:
    parser = argparse.ArgumentParser(description="Strip excised expert MLPs and export Ghost Receptors.")
    parser.add_argument("--model-dir", required=True, help="Directory with original Qwen3.6-35B-A3B safetensors shards.")
    parser.add_argument("--mask", required=True, help="Path to brodmann_chap_mask.json.")
    parser.add_argument("--out-dir", required=True, help="Output directory for pruned Armstrong checkpoint.")
    args = parser.parse_args()

    mask = BrodmannLaminarMask.load_json(args.mask)
    packer = CheckpointSurgicalPacker(mask)
    report = packer.pack_directory(args.model_dir, args.out_dir)
    print("[Armstrong] Surgical Packing Complete:")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
