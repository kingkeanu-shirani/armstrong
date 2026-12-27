#!/usr/bin/env python3
"""
Project Armstrong — v0.7.0 Pure Endogenous Meta-RSI Ignition & 5-Ablation Campaign Runner.

Executes real multi-seed 5-generation air-gapped endogenous RSI trajectories across all 4 rungs
and all 5 scaling ablations (A–E) on genuine 3:1 hybrid Gated DeltaNet + Full Attention
Hugging Face ``Qwen3_5MoeForCausalLM`` checkpoints, evolving ``MetaRsiGenome`` via
``MetaOperatorBandit`` under a strict 3-part paired McNemar ``mid-p`` promotion gate.

Hard invariants:
  - ZERO ``time.sleep`` or busy-waiting — runs continuous real compute until ``--epoch-minutes``.
  - Strict CPU thread partitioning: ``threads = max(1, 32 // workers)`` on ``OMP_NUM_THREADS``,
    ``MKL_NUM_THREADS``, and ``torch.set_num_threads(threads)``.
  - Atomic ``mkstemp + fsync + os.replace`` checkpointing at least every ``--checkpoint-interval-sec``.
  - Seamless ``--resume`` accumulation of epochs, seeds, ablation pools, incumbent/promoted/killed
    Meta-RSI operators, bandit state, and campaign clock elapsed minutes.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    """Atomically writes JSON using mkstemp + flush + fsync + os.replace."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(out_path.parent),
        prefix=f".{out_path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(payload, fh, indent=2, sort_keys=False)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, out_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return out_path


def append_jsonl_fsync(path: Path, row: Mapping[str, Any]) -> None:
    """Appends one JSONL record and fsyncs to disk."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(row, sort_keys=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def _read_json_safe(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None


def _run_scalar_vault_audit(repo_root: Path, per_track: int = 4) -> Dict[str, Any]:
    """
    Runs strictly scalar-only blind Vault audit (seed=2029 + jitters 1, 2) exclusively via
    ``Ring0Evaluator.measure_incumbent_baseline`` without exposing any 2029 prompts or traces.
    """
    from armstrong.rsi.agi_gauntlet import ArmstrongGauntletSolver, SolverResponse
    from armstrong.rsi.ring0_evaluator import Ring0Evaluator
    from armstrong.runtime.orchestrator import build_omega_solver_hooks

    manifest_path = repo_root / "artifacts" / "ring0_sha256_manifest.json"
    evaluator = Ring0Evaluator(
        repo_root=repo_root,
        manifest_path=manifest_path if manifest_path.is_file() else None,
        per_track=int(per_track),
    )
    t0 = time.perf_counter()
    solver = ArmstrongGauntletSolver(**build_omega_solver_hooks(response_cls=SolverResponse))
    baseline = evaluator.measure_incumbent_baseline(solver, per_track=int(per_track))
    return {
        "audited_at_utc": utc_now_iso(),
        "per_track": int(per_track),
        "composite_score": round(float(baseline.composite_score), 6),
        "jitter_mean_score": round(float(baseline.jitter_mean_score), 6),
        "ece": round(float(baseline.ece), 6),
        "brier": round(float(baseline.brier), 6),
        "track_scores": {str(k): round(float(v), 6) for k, v in baseline.track_scores.items()},
        "elapsed_sec": round(time.perf_counter() - t0, 4),
    }


def _build_results_payload(
    *,
    engine: Any,
    epochs_completed: int,
    prior_elapsed_minutes: float,
    epoch_elapsed_sec: float,
    status: str,
    smoke_mode: bool,
    vault_audits: List[Dict[str, Any]],
    last_iteration_record: Optional[Dict[str, Any]],
    epoch_target_minutes: float,
) -> Dict[str, Any]:
    state = engine.to_state_dict()
    inc_eval = engine.incumbent_eval
    agg_abls = state["ablations_aggregated"]
    total_elapsed_min = round(prior_elapsed_minutes + epoch_elapsed_sec / 60.0, 4)

    endogenous_slope = float(inc_eval.slope_stats["mean"]) if inc_eval is not None else 0.0
    accept_mid_p = float(inc_eval.aggregated_accept_mid_p) if inc_eval is not None else 1.0
    total_meta_seeds = (
        (inc_eval.n_seeds if inc_eval is not None else 0)
        + len(engine.promoted_operators) * engine.seeds_per_eval
        + len(engine.killed_operators) * engine.seeds_per_eval
    )

    connectome_metrics: Dict[str, Any] = {}
    if agg_abls.get("n_seeds", 0) > 0:
        connectome_metrics = {
            "n_ablation_seeds": int(agg_abls["n_seeds"]),
            "trn_drift_reduction_vs_balanced": agg_abls["ablation_b"]["core_vs_balanced_drift_reduction"]["mean"],
            "trn_drift_reduction_vs_random_null": agg_abls["ablation_b"]["core_vs_random_null_drift_reduction"]["mean"],
            "ridge_shared_mse_reduction_pct": agg_abls["ablation_c"]["shared_expert_mse_reduction_pct"]["mean"],
            "ridge_same_lobe_mse_reduction_pct": agg_abls["ablation_c"]["same_lobe_mse_reduction_pct"]["mean"],
            "matryoshka_wall_speedup": agg_abls["ablation_d"]["wall_clock_speedup_ratio"]["mean"],
            "matryoshka_skipped_gemm_pct": agg_abls["ablation_d"]["fast_slice_skipped_expert_gemm_pct"]["mean"],
            "matryoshka_spearman_rho": agg_abls["ablation_d"]["spearman_rank_correlation"]["mean"],
            "dualgpm_reason_nullspace_kl": agg_abls["ablation_e"]["dualgpm_reason_nullspace_kl"]["mean"],
            "dualgpm_off_lobe_delta": agg_abls["ablation_e"]["dualgpm_off_lobe_weight_delta"]["mean"],
        }

    return {
        "schema": "armstrong_v070_meta_rsi_results_v1",
        "version": "v0.7.0-rsi-connectome",
        "status": status,
        "smoke_mode": bool(smoke_mode),
        "updated_at_utc": utc_now_iso(),
        "epochs_completed": int(epochs_completed),
        "iterations_completed": int(engine.iteration),
        "elapsed_minutes": total_elapsed_min,
        "epoch_elapsed_sec": round(epoch_elapsed_sec, 4),
        "epoch_target_minutes": float(epoch_target_minutes),
        "workers": int(engine.workers),
        "threads_per_worker": int(engine.threads_per_worker),
        "num_layers": int(engine.num_layers),
        "num_experts": int(engine.num_experts),
        "seeds_per_eval": int(engine.seeds_per_eval),
        "total_seeds_evaluated": int(total_meta_seeds),
        "total_ablation_seeds": int(len(engine.ablation_pool)),
        "endogenous_slope": round(endogenous_slope, 6),
        "accept_mid_p": accept_mid_p,
        "mcnemar_mid_p": accept_mid_p,
        "connectome_metrics": connectome_metrics,
        "incumbent_genome": state["incumbent_genome"],
        "incumbent_eval": state["incumbent_eval"],
        "promoted_count": len(engine.promoted_operators),
        "killed_count": len(engine.killed_operators),
        "promoted_operators": state["promoted_operators"],
        "killed_operators": state["killed_operators"],
        "bandit": state["bandit"],
        "ablations_aggregated": agg_abls,
        "ablation_pool": state["ablation_pool"],
        "vault_audits": list(vault_audits),
        "last_iteration": last_iteration_record,
        "engine_state": state,
    }


def _build_clock_payload(
    *,
    results_payload: Mapping[str, Any],
    campaign_started_utc: str,
) -> Dict[str, Any]:
    return {
        "schema": "armstrong_v070_campaign_clock_v1",
        "version": "v0.7.0-rsi-connectome",
        "status": results_payload["status"],
        "campaign_started_utc": campaign_started_utc,
        "updated_at_utc": results_payload["updated_at_utc"],
        "epochs_completed": int(results_payload["epochs_completed"]),
        "iterations_completed": int(results_payload["iterations_completed"]),
        "elapsed_minutes": float(results_payload["elapsed_minutes"]),
        "epoch_elapsed_sec": float(results_payload["epoch_elapsed_sec"]),
        "epoch_target_minutes": float(results_payload["epoch_target_minutes"]),
        "total_seeds_evaluated": int(results_payload["total_seeds_evaluated"]),
        "total_ablation_seeds": int(results_payload["total_ablation_seeds"]),
        "endogenous_slope": float(results_payload["endogenous_slope"]),
        "accept_mid_p": float(results_payload["accept_mid_p"]),
        "promoted_operators": int(results_payload["promoted_count"]),
        "killed_operators": int(results_payload["killed_count"]),
    }


def _update_progress_json(
    progress_path: Path,
    results_payload: Mapping[str, Any],
    clock_payload: Mapping[str, Any],
) -> None:
    existing = _read_json_safe(progress_path) or {}
    existing.update(
        {
            "project": existing.get("project", "Project Armstrong"),
            "version": "v0.7.0-rsi-connectome",
            "status": results_payload["status"],
            "updated_at_utc": results_payload["updated_at_utc"],
            "current_epoch": int(results_payload["epochs_completed"]),
            "iterations_completed": int(results_payload["iterations_completed"]),
            "endogenous_slope": float(results_payload["endogenous_slope"]),
            "accept_mid_p": float(results_payload["accept_mid_p"]),
            "scaling_seeds_accumulated": int(results_payload["total_ablation_seeds"]),
            "campaign_clock": dict(clock_payload),
            "v070_meta_rsi": {
                "incumbent_genome_id": results_payload["incumbent_genome"]["genome_id"],
                "promoted_count": int(results_payload["promoted_count"]),
                "killed_count": int(results_payload["killed_count"]),
                "connectome_metrics": dict(results_payload["connectome_metrics"]),
            },
        }
    )
    atomic_write_json(progress_path, existing)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Project Armstrong v0.7.0 Endogenous Meta-RSI Ignition & 5-Ablation Campaign Runner."
    )
    parser.add_argument(
        "--epoch-minutes",
        type=float,
        default=45.0,
        help="Target real compute duration in minutes for this epoch (default: 45.0).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Parallel CPU worker count; sets threads=max(1, 32//workers) (default: 8).",
    )
    parser.add_argument(
        "--seeds-per-eval",
        type=int,
        default=4,
        help="Multi-seed count per candidate Meta-RSI genome evaluation (default: 4).",
    )
    parser.add_argument(
        "--num-layers",
        type=int,
        default=12,
        help="Number of 3:1 hybrid Qwen3.5 MoE transformer layers (default: 12; smoke: 4).",
    )
    parser.add_argument(
        "--num-experts",
        type=int,
        default=32,
        help="Number of routed MoE experts per layer (default: 32; smoke: 16).",
    )
    parser.add_argument(
        "--results-path",
        type=Path,
        default=Path("artifacts/v070_meta_rsi_results.json"),
        help="Output path for atomic Meta-RSI results JSON.",
    )
    parser.add_argument(
        "--ledger-path",
        type=Path,
        default=Path("artifacts/rsi_ledger.jsonl"),
        help="Append-only JSONL ledger path for Meta-RSI generation records.",
    )
    parser.add_argument(
        "--clock-path",
        type=Path,
        default=Path("artifacts/v070_campaign_clock.json"),
        help="Output path for atomic campaign clock JSON.",
    )
    parser.add_argument(
        "--progress-path",
        type=Path,
        default=Path("artifacts/progress.json"),
        help="Output path for Mission Control live progress JSON.",
    )
    parser.add_argument(
        "--checkpoint-interval-sec",
        type=float,
        default=240.0,
        help="Maximum seconds between atomic checkpoint flushes (default: 240.0).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing --results-path, accumulating epochs, seeds, ablations, and operators.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Fast end-to-end 1-iteration 4L/16E smoke run verifying all 5 ablations, 5-gen trajectory, and atomic checkpointing.",
    )
    parser.add_argument(
        "--run-vault-audit",
        action="store_true",
        help="Run optional periodic Ring0Evaluator blind Vault (seed=2029 + jitters 1, 2) scalar check.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    workers = 4 if args.smoke else max(1, int(args.workers))
    threads = min(16, max(1, 32 // workers))
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)

    import torch

    torch.set_num_threads(threads)

    from armstrong.rsi.experimental.meta_ignition import MetaRsiIgnitionEngine

    num_layers = 4 if args.smoke else int(args.num_layers)
    num_experts = 16 if args.smoke else int(args.num_experts)
    seeds_per_eval = 1 if args.smoke else max(1, int(args.seeds_per_eval))
    epoch_budget_sec = 0.0 if args.smoke else max(0.0, float(args.epoch_minutes) * 60.0)
    checkpoint_interval_sec = max(1.0, float(args.checkpoint_interval_sec))

    prior_epochs = 0
    prior_elapsed_minutes = 0.0
    campaign_started_utc = utc_now_iso()
    vault_audits: List[Dict[str, Any]] = []
    engine: Optional[MetaRsiIgnitionEngine] = None

    if args.resume:
        prev = _read_json_safe(args.results_path)
        if prev is not None and isinstance(prev.get("engine_state"), dict):
            engine = MetaRsiIgnitionEngine.from_state_dict(
                prev["engine_state"],
                workers=workers,
                seeds_per_eval=seeds_per_eval,
                num_layers=num_layers,
                num_experts=num_experts,
            )
            prior_epochs = int(prev.get("epochs_completed", 0))
            prior_elapsed_minutes = float(prev.get("elapsed_minutes", 0.0))
            vault_audits = list(prev.get("vault_audits", []))
        prev_clock = _read_json_safe(args.clock_path)
        if prev_clock is not None and prev_clock.get("campaign_started_utc"):
            campaign_started_utc = str(prev_clock["campaign_started_utc"])

    if engine is None:
        engine = MetaRsiIgnitionEngine(
            workers=workers,
            seeds_per_eval=seeds_per_eval,
            num_layers=num_layers,
            num_experts=num_experts,
            num_generations=5,
            accept_items_per_lobe=12,
        )

    epoch_t0 = time.perf_counter()
    last_flush_t = epoch_t0
    last_record: Optional[Dict[str, Any]] = None
    epoch_iters = 0

    def _flush_checkpoint(status_label: str, epochs_done: int) -> Dict[str, Any]:
        elapsed_now = time.perf_counter() - epoch_t0
        payload = _build_results_payload(
            engine=engine,
            epochs_completed=epochs_done,
            prior_elapsed_minutes=prior_elapsed_minutes,
            epoch_elapsed_sec=elapsed_now,
            status=status_label,
            smoke_mode=bool(args.smoke),
            vault_audits=vault_audits,
            last_iteration_record=last_record,
            epoch_target_minutes=float(args.epoch_minutes),
        )
        clock = _build_clock_payload(
            results_payload=payload,
            campaign_started_utc=campaign_started_utc,
        )
        atomic_write_json(args.results_path, payload)
        atomic_write_json(args.clock_path, clock)
        _update_progress_json(args.progress_path, payload, clock)
        return payload

    # Initial incumbent evaluation & baseline flush
    engine.ensure_incumbent_evaluated()

    while True:
        ablation_seeds_this_iter = 1 if args.smoke else max(1, min(2, workers))
        rec = engine.step_iteration(run_ablation_seeds=ablation_seeds_this_iter)
        last_record = rec
        epoch_iters += 1

        append_jsonl_fsync(
            args.ledger_path,
            {
                "timestamp_utc": utc_now_iso(),
                "epoch": prior_epochs + 1,
                "generation": int(rec["iteration"]),
                "operator": rec["operator"],
                "candidate_genome_id": rec["candidate_genome_id"],
                "promoted": bool(rec["promoted"]),
                "verdict": "PROMOTE" if rec["promoted"] else "REJECT",
                "endogenous_slope": float(rec["candidate_slope_mean"]),
                "incumbent_slope": float(rec["incumbent_slope_mean"]),
                "proposal_hit_rate": float(rec["candidate_hit_rate"]),
                "aggregated_net_flips": int(rec["aggregated_net_flips"]),
                "accept_mid_p": float(rec["aggregated_accept_mid_p"]),
                "max_reason_nullspace_kl": float(rec["max_reason_nullspace_kl"]),
                "max_off_lobe_delta": float(rec["max_off_lobe_delta"]),
                "ablation_seeds_added": int(rec["ablation_seeds_added"]),
                "elapsed_sec": float(rec["elapsed_sec"]),
            },
        )

        now = time.perf_counter()
        if args.smoke:
            break
        if (now - last_flush_t) >= checkpoint_interval_sec:
            _flush_checkpoint(status_label="running", epochs_done=prior_epochs)
            last_flush_t = now
        if (now - epoch_t0) >= epoch_budget_sec:
            break

    if args.run_vault_audit:
        vault_audits.append(_run_scalar_vault_audit(REPO_ROOT, per_track=2 if args.smoke else 4))

    final_payload = _flush_checkpoint(
        status_label="smoke_complete" if args.smoke else "epoch_complete",
        epochs_done=prior_epochs + 1,
    )

    summary = {
        "status": final_payload["status"],
        "epochs_completed": final_payload["epochs_completed"],
        "iterations_completed": final_payload["iterations_completed"],
        "epoch_iters": epoch_iters,
        "elapsed_sec": final_payload["epoch_elapsed_sec"],
        "endogenous_slope": final_payload["endogenous_slope"],
        "accept_mid_p": final_payload["accept_mid_p"],
        "promoted_count": final_payload["promoted_count"],
        "killed_count": final_payload["killed_count"],
        "total_ablation_seeds": final_payload["total_ablation_seeds"],
        "results_path": str(args.results_path),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
