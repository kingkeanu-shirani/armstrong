#!/usr/bin/env python3
from __future__ import annotations
import argparse
import json
from armstrong.eval_harness import run_subcortical_gauntlet


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Armstrong disjoint 3-track verification gauntlet.")
    parser.add_argument("--per-track", type=int, default=10)
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()

    rep = run_subcortical_gauntlet(per_track=args.per_track, seed=args.seed)
    print("[Armstrong] Subcortical Organ Gauntlet Report:")
    print(json.dumps({
        "seed": args.seed,
        "per_track": args.per_track,
        "total_items": rep.total_items,
        "tool_augmented_passed": rep.tool_augmented_passed,
        "overall_accuracy": round(rep.overall_accuracy, 4),
        "track_scores": rep.track_scores,
    }, indent=2))


if __name__ == "__main__":
    main()
