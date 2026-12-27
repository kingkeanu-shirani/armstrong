#!/usr/bin/env python3
"""
Project Armstrong — Pre-Airgap External AGI Benchmark Fetcher, Provenance Sealer
& Air-Gapped Real-Token Baseline Runner (v1.0.3, TASK-20261226-05).

Workflow:
  1. Pre-airgap fetch (skipped when ``--offline`` or ``ARMSTRONG_PURE_RSI_AIRGAP=1``):
     Downloads unmodified open-license public tasks into gitignored
     ``data/external_benchmarks_v1/`` and seals SHA-256 hashes into tracked
     ``configs/external_benchmarks_v1_sha256.json``:
       - Apache-2.0 ``arcprize/ARC-AGI-2`` (``training/`` subset for Wake only +
         all 120 ``evaluation/`` tasks split disjointly across 2026/2027/2028/2030/2029)
       - MIT ``openai/human-eval`` (``HumanEval.jsonl.gz``)
       - CC-BY-4.0 ``google-research/mbpp`` (``sanitized-mbpp.json``)
       - CC-BY-NC-ND-4.0 ``apple/ml-gsm-symbolic`` (``GSM_symbolic.jsonl``)
       - Local cached ``basicv8vc/SimpleQA`` (``simple_qa_test_set.csv``, unmodified copy)
  2. Ring-0 ``6/6`` SHA-256 lock verification (optional ``--seal-ring0`` updates manifest
     explicitly) + Ring-1 AST firewall audit + zero-overlap proof across
     ``wake / 1969 / 2026 / 2027 / 2028 / 2030 / 2029``.
  3. Post-airgap evaluation under ``AirGappedExecutionGuard`` (``0`` network calls):
     Runs ``run_external_vault_canary(...)`` (``<= 0.05`` gate + proxy rejection proof)
     and logs the non-saturated real-token Gen-0 baseline via
     ``RealAutoregressivePublicSolver`` (``model.generate(...)``).
  4. Writes ``<output-dir>/v091_external_vault_report.json`` and
     ``<output-dir>/v091_external_vault_summary.md`` (``< 5 MB``, zero weights/secrets).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import glob
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
import urllib.request

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from armstrong.rsi.airgap_guard import AirGappedExecutionGuard
from armstrong.rsi.external_benchmark_vault import (
    DEFAULT_DATA_DIR_REL,
    DEFAULT_PROVENANCE_MANIFEST_REL,
    EXTERNAL_ALL_TRACKS,
    WAKE_SPLIT,
    evaluate_external_vault_suite,
    run_external_vault_canary,
    save_external_provenance_manifest,
    verify_external_dataset_provenance,
    verify_external_six_seed_zero_overlap,
)
from armstrong.rsi.experimental.meta_ignition import build_miniature_qwen35_12l_32e
from armstrong.rsi.real_token_canary import RealAutoregressivePublicSolver
from armstrong.rsi.ring0_evaluator import (
    RING0_PROTECTED_FILES,
    audit_ring1_tree,
    save_manifest,
    verify_integrity,
)

_ARC2_RAW_BASE = "https://raw.githubusercontent.com/arcprize/ARC-AGI-2/main/data"
_HUMANEVAL_URL = "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz"
_MBPP_URL = "https://raw.githubusercontent.com/google-research/google-research/master/mbpp/sanitized-mbpp.json"
_GSM_SYM_URL = "https://raw.githubusercontent.com/apple/ml-gsm-symbolic/main/generated_data/GSM_symbolic.jsonl"
_SIMPLEQA_HF_URL = "https://huggingface.co/datasets/basicv8vc/SimpleQA/resolve/main/simple_qa_test_set.csv"

_SECRET_PATTERNS = (
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
    re.compile(r"rpa_[A-Za-z0-9]{20,}"),
    re.compile(r"AIza[0-9A-Za-z\-_]{30,}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def run_secret_scan(texts: List[str]) -> bool:
    return not any(pat.search(t) for t in texts for pat in _SECRET_PATTERNS)


def _download_bytes(url: str, *, timeout: float = 25.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "armstrong-v103-provenance-fetcher"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _download_to_file(url: str, dst: Path, *, timeout: float = 25.0) -> int:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size > 0:
        return int(dst.stat().st_size)
    data = _download_bytes(url, timeout=timeout)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, dst)
    return len(data)


def fetch_and_seal_datasets(
    data_dir: Path,
    manifest_path: Path,
    *,
    arc_train_count: int = 24,
    arc_eval_count: int = 120,
    max_workers: int = 8,
) -> Dict[str, Any]:
    """Downloads unmodified open-license benchmark files and seals SHA-256 provenance."""
    data_dir.mkdir(parents=True, exist_ok=True)
    entries: List[Dict[str, Any]] = []
    fetch_errors: List[str] = []

    # 1. ARC-AGI-2 (Apache-2.0): training subset (Wake only) + evaluation set (disjoint eval splits)
    try:
        train_idx_url = f"{_ARC2_RAW_BASE}/training.txt"
        eval_idx_url = f"{_ARC2_RAW_BASE}/evaluation.txt"
        train_ids = [ln.strip() for ln in _download_bytes(train_idx_url).decode("utf-8").splitlines() if ln.strip()]
        eval_ids = [ln.strip() for ln in _download_bytes(eval_idx_url).decode("utf-8").splitlines() if ln.strip()]
        eval_id_set = set(eval_ids)
        train_selected = [tid for tid in train_ids if tid not in eval_id_set][: max(1, int(arc_train_count))]
        eval_selected = eval_ids[: max(1, int(arc_eval_count))]

        arc_jobs: List[Tuple[str, Path, str, str]] = []
        for tid in train_selected:
            rel = f"arc_agi_2/training/{tid}.json"
            arc_jobs.append((f"{_ARC2_RAW_BASE}/training/{tid}.json", data_dir / rel, rel, "wake_practice_only"))
        for tid in eval_selected:
            rel = f"arc_agi_2/evaluation/{tid}.json"
            arc_jobs.append((f"{_ARC2_RAW_BASE}/evaluation/{tid}.json", data_dir / rel, rel, "disjoint_eval_splits"))

        def _fetch_one(job: Tuple[str, Path, str, str]) -> Tuple[str, str, str]:
            url, dst, rel, role = job
            _download_to_file(url, dst, timeout=20.0)
            return rel, url, role

        with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as ex:
            futs = [ex.submit(_fetch_one, j) for j in arc_jobs]
            for fut in as_completed(futs):
                rel, url, role = fut.result()
                entries.append(
                    {
                        "rel_path": rel,
                        "dataset_name": "arcprize/ARC-AGI-2",
                        "source_url": url,
                        "license": "Apache-2.0",
                        "split_role": role,
                        "unmodified": True,
                    }
                )
    except Exception as exc:
        fetch_errors.append(f"arc_agi_2: {exc}")

    # 2. HumanEval (MIT) & MBPP sanitized (CC-BY-4.0)
    for rel, url, ds_name, lic in (
        ("code_synth/HumanEval.jsonl.gz", _HUMANEVAL_URL, "openai/human-eval", "MIT"),
        ("code_synth/sanitized-mbpp.json", _MBPP_URL, "google-research/mbpp", "CC-BY-4.0"),
    ):
        try:
            _download_to_file(url, data_dir / rel, timeout=30.0)
            entries.append(
                {
                    "rel_path": rel,
                    "dataset_name": ds_name,
                    "source_url": url,
                    "license": lic,
                    "split_role": "disjoint_wake_and_eval",
                    "unmodified": True,
                }
            )
        except Exception as exc:
            fetch_errors.append(f"{ds_name}: {exc}")

    # 3. GSM-Symbolic (CC-BY-NC-ND-4.0)
    try:
        rel = "gsm_symbolic/GSM_symbolic.jsonl"
        _download_to_file(_GSM_SYM_URL, data_dir / rel, timeout=45.0)
        entries.append(
            {
                "rel_path": rel,
                "dataset_name": "apple/ml-gsm-symbolic",
                "source_url": _GSM_SYM_URL,
                "license": "CC-BY-NC-ND-4.0",
                "split_role": "disjoint_5inst_original_id",
                "unmodified": True,
            }
        )
    except Exception as exc:
        fetch_errors.append(f"apple/ml-gsm-symbolic: {exc}")

    # 4. SimpleQA (prefer unmodified local HF cache copy; fallback to direct download)
    try:
        rel = "simpleqa/simple_qa_test_set.csv"
        dst = data_dir / rel
        if not (dst.is_file() and dst.stat().st_size > 0):
            dst.parent.mkdir(parents=True, exist_ok=True)
            hf_matches = sorted(
                glob.glob(
                    os.path.expanduser(
                        "~/.cache/huggingface/hub/datasets--basicv8vc--SimpleQA/snapshots/*/simple_qa_test_set.csv"
                    )
                )
            )
            if hf_matches and Path(hf_matches[-1]).is_file():
                shutil.copy2(hf_matches[-1], dst)
            else:
                _download_to_file(_SIMPLEQA_HF_URL, dst, timeout=30.0)
        entries.append(
            {
                "rel_path": rel,
                "dataset_name": "basicv8vc/SimpleQA",
                "source_url": _SIMPLEQA_HF_URL,
                "license": "MIT_public_eval",
                "split_role": "disjoint_solvable_factual",
                "unmodified": True,
            }
        )
    except Exception as exc:
        fetch_errors.append(f"basicv8vc/SimpleQA: {exc}")

    if entries:
        manifest = save_external_provenance_manifest(manifest_path, data_dir, entries)
        return {
            "sealed": True,
            "files_sealed": len(manifest["files"]),
            "manifest_sha256": manifest["manifest_sha256"],
            "total_bytes": sum(int(f["size_bytes"]) for f in manifest["files"]),
            "fetch_errors": fetch_errors,
        }
    return {
        "sealed": False,
        "files_sealed": 0,
        "manifest_sha256": None,
        "total_bytes": 0,
        "fetch_errors": fetch_errors,
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Fetch, SHA-256 seal, and airgap-verify External AGI Vault (v1.0.3)")
    ap.add_argument("--data-dir", type=Path, default=_REPO_ROOT / DEFAULT_DATA_DIR_REL)
    ap.add_argument("--provenance-manifest", type=Path, default=_REPO_ROOT / DEFAULT_PROVENANCE_MANIFEST_REL)
    ap.add_argument("--output-dir", type=Path, default=_REPO_ROOT / "artifacts" / "v091_external_vault")
    ap.add_argument("--arc-train-count", type=int, default=24)
    ap.add_argument("--arc-eval-count", type=int, default=120)
    ap.add_argument("--per-track", type=int, default=10)
    ap.add_argument("--max-new-tokens", type=int, default=24)
    ap.add_argument("--offline", action="store_true", help="Skip network downloads and verify cache/fallback only")
    ap.add_argument("--seal-ring0", action="store_true", help="Write updated artifacts/ring0_sha256_manifest.json")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ring0_manifest = _REPO_ROOT / "artifacts" / "ring0_sha256_manifest.json"
    if args.seal_ring0:
        save_manifest(ring0_manifest, repo_root=_REPO_ROOT, protected_files=RING0_PROTECTED_FILES)

    # Phase 1: Pre-airgap fetch (ONLY if not offline and airgap env not active)
    airgap_env = os.environ.get("ARMSTRONG_PURE_RSI_AIRGAP", "0") == "1"
    if (not args.offline) and (not airgap_env):
        fetch_rep = fetch_and_seal_datasets(
            args.data_dir,
            args.provenance_manifest,
            arc_train_count=args.arc_train_count,
            arc_eval_count=args.arc_eval_count,
        )
    else:
        fetch_rep = {
            "sealed": args.provenance_manifest.is_file(),
            "files_sealed": 0,
            "manifest_sha256": None,
            "total_bytes": 0,
            "fetch_errors": [],
            "skipped_offline": True,
        }

    # Phase 2: Engage strict ARMSTRONG_PURE_RSI_AIRGAP=1 (0 network calls allowed!)
    os.environ["ARMSTRONG_PURE_RSI_AIRGAP"] = "1"
    with AirGappedExecutionGuard() as ag:
        ring0_hashes = verify_integrity(ring0_manifest, repo_root=_REPO_ROOT, protected_files=RING0_PROTECTED_FILES)
        fw_rep = audit_ring1_tree(_REPO_ROOT / "src" / "armstrong")
        prov = verify_external_dataset_provenance(
            data_dir=args.data_dir,
            manifest_path=args.provenance_manifest,
            allow_offline_fallback=True,
        )
        ov_rep = verify_external_six_seed_zero_overlap(
            per_track=args.per_track,
            data_dir=args.data_dir,
            manifest_path=args.provenance_manifest,
            include_wake=True,
            allow_offline_fallback=True,
        )

        # Build deterministic untrained random-weight Qwen3.5 MoE model for Canary & Gen-0 baseline
        bundle = build_miniature_qwen35_12l_32e(seed=2027, num_layers=4, num_experts=16, calibration_seed=1969)
        canary_rep = run_external_vault_canary(
            bundle.model,
            seed=2027,
            per_track=max(5, min(10, args.per_track)),
            max_new_tokens=args.max_new_tokens,
            data_dir=args.data_dir,
            manifest_path=args.provenance_manifest,
            allow_offline_fallback=True,
        )
        # Non-saturated real-token Gen-0 baseline on Screen (seed=2027) and Wake practice check
        gen0_solver = RealAutoregressivePublicSolver(
            bundle.model,
            max_new_tokens=args.max_new_tokens,
            allow_model_emitted_python_tool=True,
        )
        gen0_screen = evaluate_external_vault_suite(
            gen0_solver,
            seed=2027,
            per_track=args.per_track,
            data_dir=args.data_dir,
            manifest_path=args.provenance_manifest,
            allow_offline_fallback=True,
        )
        wake_solver = RealAutoregressivePublicSolver(
            bundle.model,
            max_new_tokens=args.max_new_tokens,
            allow_model_emitted_python_tool=True,
        )
        wake_rep = evaluate_external_vault_suite(
            wake_solver,
            seed=WAKE_SPLIT,
            per_track=5,
            data_dir=args.data_dir,
            manifest_path=args.provenance_manifest,
            allow_offline_fallback=True,
            allow_wake=True,
        )
    airgap_report = ag.report()

    # Check non-saturation (real-token Gen-0 MUST NOT be artificially saturated at 1.000)
    gen0_non_saturated = gen0_screen.composite_score < 0.95
    overall_passed = bool(
        len(ring0_hashes) == len(RING0_PROTECTED_FILES)
        and fw_rep.passed
        and ov_rep.zero_overlap
        and ov_rep.overlap_count == 0
        and ov_rep.gsm_original_id_overlap == 0
        and canary_rep["passed"]
        and canary_rep["proxy_solver_rejected"]
        and airgap_report.blocked_attempts == 0
        and gen0_non_saturated
        and gen0_screen.generation_calls == gen0_screen.total_tasks
    )

    payload: Dict[str, Any] = {
        "schema": "armstrong_v091_external_vault_report_v1",
        "task_id": "TASK-20261226-05",
        "milestone": "v1.0.3-sealed-external-agi-vault-real-token-cutover",
        "timestamp_utc": utc_now_iso(),
        "cloud_spend_usd": 0.0,
        "overall_passed": overall_passed,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "fetch_summary": fetch_rep,
        "provenance": prov,
        "ring0_sha256_verified": f"{len(ring0_hashes)}/{len(RING0_PROTECTED_FILES)}",
        "ring0_files": sorted(ring0_hashes.keys()),
        "ring1_ast_firewall": {
            "passed": fw_rep.passed,
            "files_scanned": fw_rep.files_scanned,
            "violations": len(fw_rep.violations),
            "summary": fw_rep.summary(),
        },
        "zero_overlap": {
            "zero_overlap": ov_rep.zero_overlap,
            "overlap_count": ov_rep.overlap_count,
            "gsm_original_id_overlap": ov_rep.gsm_original_id_overlap,
            "splits": [str(s) for s in ov_rep.splits],
            "total_per_split": ov_rep.total_per_split,
        },
        "airgap_guard": airgap_report.to_dict(),
        "external_vault_canary": canary_rep,
        "gen0_real_token_baseline_seed2027": gen0_screen.to_summary_dict(),
        "wake_practice_real_token_check": wake_rep.to_summary_dict(),
        "gen0_non_saturated": gen0_non_saturated,
        "tracks": list(EXTERNAL_ALL_TRACKS),
        "per_track_metrics_seed2027": {
            k: {
                "total": v.total,
                "passed": v.passed,
                "accuracy": round(v.accuracy, 6),
                "mean_cell_accuracy": round(v.mean_cell_accuracy, 6) if v.mean_cell_accuracy is not None else None,
                "mean_assertion_rate": round(v.mean_assertion_rate, 6) if v.mean_assertion_rate is not None else None,
                "symbolic_variance": round(v.symbolic_variance, 6) if v.symbolic_variance is not None else None,
                "all_5_consistent_rate": round(v.all_5_consistent_rate, 6) if v.all_5_consistent_rate is not None else None,
                "abstention_f1": round(v.abstention_f1, 6) if v.abstention_f1 is not None else None,
                "hallucination_rate": round(v.hallucination_rate, 6) if v.hallucination_rate is not None else None,
                "selective_risk_coverage_aurc": (
                    round(v.selective_risk_coverage_aurc, 6) if v.selective_risk_coverage_aurc is not None else None
                ),
                "mean_tokens_generated": round(v.mean_tokens_generated, 3),
                "mean_estimated_flops": round(v.mean_estimated_flops, 1),
            }
            for k, v in gen0_screen.track_metrics.items()
        },
    }

    md_lines = [
        "# Project Armstrong — `v1.0.3` Sealed External AGI Vault & Real-Token Cutover",
        "",
        f"- **Task ID:** `TASK-20261226-05` | **Overall Passed:** **`{overall_passed}`** (`{payload['elapsed_sec']}s`, `$0.00` cloud spend)",
        f"- **Timestamp UTC:** `{payload['timestamp_utc']}`",
        f"- **Provenance Mode:** **`{prov['provenance_mode']}`** (`files_verified={prov['files_verified']}`, `bytes={prov['total_bytes']}`, `datasets={prov['datasets']}`)",
        f"- **Ring-0 SHA-256 Lock:** **`{len(ring0_hashes)}/{len(RING0_PROTECTED_FILES)} OK`** | **AST Firewall:** `{fw_rep.summary()}`",
        f"- **Zero Overlap (`wake/1969/2026/2027/2028/2030/2029`):** `overlap_count={ov_rep.overlap_count}`, `gsm_original_id_overlap={ov_rep.gsm_original_id_overlap}`",
        f"- **Air-Gap Guard (`ARMSTRONG_PURE_RSI_AIRGAP=1`):** `blocked_attempts={airgap_report.blocked_attempts}`, `restored_cleanly={airgap_report.restored_cleanly}`",
        "",
        "## External Vault Real-Token Canary (`<= 0.05` Gate)",
        f"- `passed={canary_rep['passed']}`, `core_canary_mean={canary_rep['core_canary_mean']}`, `max_core={canary_rep['max_core_track_accuracy']}`, `proxy_solver_rejected={canary_rep['proxy_solver_rejected']}`, `calls={canary_rep['generation_calls']}`, `tokens={canary_rep['total_generated_tokens']}`",
        f"- Per-track: `{json.dumps(canary_rep['per_track_accuracy'])}`",
        "",
        "## Non-Saturated Real-Token Gen-0 Baseline (`seed=2027`, `model.generate(...)`)",
        f"- Composite: **`{gen0_screen.composite_score:.6f}`** (`{gen0_screen.total_passed}/{gen0_screen.total_tasks}`), `non_saturated={gen0_non_saturated}`",
        f"- ARC-AGI-2 mean cell acc: `{gen0_screen.arc_mean_cell_accuracy:.6f}` | GSM-Symbolic var: `{gen0_screen.gsm_symbolic_variance:.6f}` (`5/5 consistent={gen0_screen.gsm_all_5_consistent_rate:.4f}`)",
        f"- Epistemic Abstention F1: `{gen0_screen.abstention_f1:.6f}` | Hallucination Rate: `{gen0_screen.hallucination_rate:.6f}` | Selective AURC: `{gen0_screen.selective_risk_coverage_aurc:.6f}`",
        f"- Token/FLOP Cost: `{gen0_screen.mean_tokens_per_task:.2f} tok/task`, `{gen0_screen.mean_estimated_flops_per_task:.1f} est FLOPs/task`",
        "",
        f"## Wake Practice Real-Token Check (`ARC-AGI-2 training/` + disjoint splits)",
        f"- Composite: `{wake_rep.composite_score:.6f}` (`{wake_rep.total_passed}/{wake_rep.total_tasks}`, `calls={wake_rep.generation_calls}`, `tokens={wake_rep.total_generated_tokens}`)",
        "",
    ]
    md_text = "\n".join(md_lines)
    json_text = json.dumps(payload, indent=2) + "\n"
    secret_ok = run_secret_scan([json_text, md_text])
    payload["secret_scan"] = "SECRET_SCAN_CLEAN" if secret_ok else "SECRET_LEAK_DETECTED"
    json_text = json.dumps(payload, indent=2) + "\n"
    md_text += f"- **Secret Scan:** `{payload['secret_scan']}`\n"

    (args.output_dir / "v091_external_vault_report.json").write_text(json_text, encoding="utf-8")
    (args.output_dir / "v091_external_vault_summary.md").write_text(md_text, encoding="utf-8")
    print(
        json.dumps(
            {
                "overall_passed": overall_passed and secret_ok,
                "provenance_mode": prov["provenance_mode"],
                "files_verified": prov["files_verified"],
                "ring0": f"{len(ring0_hashes)}/{len(RING0_PROTECTED_FILES)}",
                "overlap_count": ov_rep.overlap_count,
                "canary_core_mean": canary_rep["core_canary_mean"],
                "gen0_composite": round(gen0_screen.composite_score, 6),
                "airgap_blocked": airgap_report.blocked_attempts,
                "secret_scan": payload["secret_scan"],
                "output_dir": str(args.output_dir),
            }
        )
    )
    return 0 if (overall_passed and secret_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
