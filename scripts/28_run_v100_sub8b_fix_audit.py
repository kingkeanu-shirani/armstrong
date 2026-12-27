#!/usr/bin/env python3
"""
Project Armstrong — v1.0.0-beta Forensic Fix & Sub-8B Architecture Audit Runner.

Executes all 4 TASK-20261226-FIX-01 verification checks locally ($0.00 cloud spend):
  1. Flaw #1: Real autoregressive ``untrained_random_model_canary <= 0.05`` + shortcut detector.
  2. Flaw #2: Real v0.7.0 H100 forensic audit (Stage-1 Ghost FAR=1.0 hijack + Stage-2
     SFT loss tripling + RLVR approx_kl explosion) + GhostPrefillHijackGuard + FlashQLA probe.
  3. Flaw #3: Exact 40L ``v070-rsi`` ``<= 7.60B`` (``< 8.0B``) parameter & ``<= 2.30 GiB``
     Option-A budget + live miniature 12L/32E ``Sub8BStructuralMerger`` vs naive HC-SMoE.
  4. Flaw #4: Disagreement-Gated OPD verification step (``obs_max_abs_grad == 0.0``,
     selective pivot masking, ``approx_kl <= 0.05``, KL reduction) + Plane-1 ROI gate check.
  5. Integrity gates: Ring-0 5/5 SHA-256, Ring-1 AST firewall, secret scan.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from armstrong.cortex.checkpoint_health_audit import (
    GhostPrefillHijackGuard,
    audit_checkpoint_report_files,
    probe_gdn_kernel_backend,
)
from armstrong.cortex.sub8b_merger import (
    Sub8BBudgetConfig,
    Sub8BStructuralMerger,
    compute_sub8b_parameter_budget,
)
from armstrong.rsi.disagreement_opd import run_disagreement_opd_verification_step
from armstrong.rsi.experimental.meta_ignition import build_miniature_qwen35_12l_32e
from armstrong.rsi.real_token_canary import run_untrained_random_model_canary
from armstrong.rsi.ring0_evaluator import RING0_PROTECTED_FILES, audit_ring1_tree, verify_integrity

_SECRET_PATTERNS = (
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
    re.compile(r"rpa_[A-Za-z0-9]{20,}"),
    re.compile(r"AIza[0-9A-Za-z\-_]{30,}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def run_secret_scan(texts: List[str]) -> bool:
    for t in texts:
        for pat in _SECRET_PATTERNS:
            if pat.search(t):
                return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Run v1.0.0-beta TASK-20261226-FIX-01 verification audit.")
    parser.add_argument("--output-dir", type=Path, default=_REPO_ROOT / "artifacts/v100_sub8b_fix")
    args = parser.parse_args()
    t0 = time.perf_counter()

    # 1. Build deterministic miniature 12L/32E Qwen3.5 hybrid MoE bundle (untrained random weights)
    bundle = build_miniature_qwen35_12l_32e(seed=2027, calibration_seed=1969)
    canary = run_untrained_random_model_canary(bundle.model, seed=2027, per_track=6, max_new_tokens=24)

    # 2. Forensic health audit on REAL v0.7.0 H100 reports + Ghost prefill-hijack breaker + FlashQLA probe
    s1_path = _REPO_ROOT / "artifacts/v070_h100_brodmann/stage1_verify/real_weight_proof2_report.json"
    s2_path = _REPO_ROOT / "artifacts/v070_h100_brodmann/stage2_omega/omega_train_and_cut_report.json"
    health = audit_checkpoint_report_files(stage1_proof2_path=s1_path, stage2_omega_path=s2_path)
    breaker = GhostPrefillHijackGuard(window_size=16, max_trigger_fraction=0.80, min_samples_before_trip=6)
    filtered_kinds = []
    for _ in range(12):
        fk, _info = breaker.observe_and_filter(
            "DUAL_GROUNDING", active_trigger_layers=list(range(36)), total_active_sentinels=40
        )
        filtered_kinds.append(fk)
    kernel_probe = probe_gdn_kernel_backend()

    # 3. Sub-8B structural merger (40L exact budget + live 12L/32E REAP + Sub-MoE + CS-MoE + router KL)
    budget_cfg = Sub8BBudgetConfig()
    budget_40l = compute_sub8b_parameter_budget(budget_cfg)
    merger = Sub8BStructuralMerger(budget_cfg=budget_cfg, calibration_seed=1969)
    merge_rep = merger.merge_substrate(bundle.substrate, laminar_mask=bundle.laminar_mask, calibration_tokens=24)

    # 4. Disagreement-Gated OPD verification step
    opd_rep = run_disagreement_opd_verification_step(seed=1969, steps=10)

    # 5. Ring-0 SHA-256 & Ring-1 AST firewall
    manifest_path = _REPO_ROOT / "artifacts/ring0_sha256_manifest.json"
    ring0_hashes = verify_integrity(manifest_path, repo_root=_REPO_ROOT)
    ast_rep = audit_ring1_tree(_REPO_ROOT / "src/armstrong")

    overall_passed = bool(
        canary.passed
        and health.hard_rollback_triggered
        and health.reanchor_recommended
        and health.prefill_skip_hijack_detected
        and breaker.vetoes_issued >= 1
        and merge_rep.passed
        and opd_rep["passed"]
        and len(ring0_hashes) == len(RING0_PROTECTED_FILES)
        and ast_rep.passed
    )

    payload: Dict[str, Any] = {
        "schema": "armstrong_v100_sub8b_fix_audit_v1",
        "task_id": "TASK-20261226-FIX-01",
        "timestamp_utc": utc_now_iso(),
        "cloud_spend_usd": 0.0,
        "overall_passed": overall_passed,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "flaw1_real_token_canary": canary.to_dict(),
        "flaw2_checkpoint_health_audit": {
            "v070_forensic_report": health.to_dict(),
            "ghost_prefill_breaker_vetoes": breaker.vetoes_issued,
            "ghost_prefill_breaker_tripped": breaker.circuit_open,
            "kernel_backend_probe": kernel_probe,
        },
        "flaw3_sub8b_structural_merger": merge_rep.to_dict(),
        "flaw4_disagreement_opd": opd_rep,
        "security_gates": {
            "ring0_sha256_verified": f"{len(ring0_hashes)}/{len(RING0_PROTECTED_FILES)}",
            "ring1_ast_files_scanned": ast_rep.files_scanned,
            "ring1_ast_violations": len(ast_rep.violations),
            "ring1_ast_summary": ast_rep.summary(),
        },
    }

    md = "\n".join(
        [
            "# Project Armstrong — `v1.0.0-beta` Forensic Fix & Sub-8B Architecture Audit",
            "",
            f"- **Task ID:** `TASK-20261226-FIX-01` | **Overall Passed:** **`{overall_passed}`** (`{payload['elapsed_sec']}s`, `$0.00` cloud spend)",
            f"- **Timestamp UTC:** `{payload['timestamp_utc']}`",
            f"- **Ring-0 SHA-256:** `{len(ring0_hashes)}/{len(RING0_PROTECTED_FILES)} OK` | **AST Firewall:** `{ast_rep.summary()}`",
            "",
            "## Flaw #1 — Real Autoregressive Token Canary",
            f"- `untrained_random_model_canary`: **`{canary.core_canary_mean}`** (`<= 0.05` gate: **`{canary.passed}`**), `generation_calls={canary.generation_calls}`, `tokens={canary.total_generated_tokens}`, `shortcut_detector_caught_cheat={canary.shortcut_detector_caught_cheat}`",
            f"- Per-track: `{json.dumps(canary.per_track_accuracy)}`",
            "",
            "## Flaw #2 — v0.7.0 Checkpoint Damage Audit, Ghost Breaker & FlashQLA Probe",
            f"- v0.7.0 forensic verdict: `hard_rollback_triggered={health.hard_rollback_triggered}`, `reanchor_recommended={health.reanchor_recommended}`, `prefill_skip_hijack_detected={health.prefill_skip_hijack_detected}`, `recommended_anchor={health.recommended_anchor}`",
            f"- Trigger reasons: `{'; '.join(health.reasons)}`",
            f"- Ghost prefill-hijack breaker: `vetoes={breaker.vetoes_issued}`, `circuit_open={breaker.circuit_open}`",
            f"- GDN kernel backend: **`{kernel_probe['backend']}`** (`cuda={kernel_probe['cuda_available']}`, `fla={kernel_probe['has_flash_linear_attention']}`, `causal_conv1d={kernel_probe['has_causal_conv1d']}`, setup: `{kernel_probe['setup_script']}`)",
            "",
            "## Flaw #3 — True `< 8.0B` Physical Parameter Merger (REAP + Sub-MoE + CS-MoE)",
            f"- Exact 40L Qwen3.5 budget: **`{budget_40l['total_physical_params_b']}B` total** (`routed={budget_40l['routed_params_b']}B <= 4.50B`, `bases={budget_40l['physical_shared_bases']}`, `csmoe_saved={budget_40l['bases_saved_by_csmoe']}` bases, `under_7.6B={budget_40l['total_under_7p6b']}`, `under_8.0B={budget_40l['total_under_8p0b']}`)",
            f"- Projected Option-A `uint8` disk size: **`{budget_40l['projected_option_a_gib']} GiB`** (`{budget_40l['projected_option_a_gb_decimal']} GB` dec, `<= 2.30 GiB`: `{budget_40l['fits_2p3_gib_guard']}`)",
            f"- Live 12L/32E merge: params `{merge_rep.live_params_before} -> {merge_rep.live_params_after}` (`-{merge_rep.live_param_reduction_pct}%`), Sub-MoE MSE `{merge_rep.submoe_mean_rel_mse}` vs HC-SMoE `{merge_rep.hcsmoe_mean_rel_mse}`, Sub-MoE KL `{merge_rep.submoe_mean_output_kl}` vs HC-SMoE `{merge_rep.hcsmoe_mean_output_kl}`, router KL `{merge_rep.router_kl_before} -> {merge_rep.router_kl_after}` (`-{merge_rep.router_kl_reduction_pct}%`), `ghost_preserved={merge_rep.ghost_receptors_preserved}`",
            "",
            "## Flaw #4 — Disagreement-Gated OPD (ExOPD / Token-Flip Reverse-KL)",
            f"- `passed={opd_rep['passed']}`, `obs_max_abs_grad={opd_rep['obs_max_abs_grad']}`, `pivot_fraction={opd_rep['initial_metrics']['pivot_fraction']}`, `approx_kl: {opd_rep['initial_metrics']['approx_kl_all_tokens']} -> {opd_rep['final_metrics']['approx_kl_all_tokens']}` (`-{opd_rep['kl_reduction_pct']}%`), `kl_ceiling_exceeded={opd_rep['final_metrics']['kl_ceiling_exceeded']}`",
            "",
        ]
    )

    json_text = json.dumps(payload, indent=2) + "\n"
    secret_ok = run_secret_scan([json_text, md])
    payload["security_gates"]["secret_scan"] = "SECRET_SCAN_CLEAN" if secret_ok else "SECRET_LEAK_DETECTED"
    json_text = json.dumps(payload, indent=2) + "\n"

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "sub8b_fix_audit_report.json").write_text(json_text, encoding="utf-8")
    (args.output_dir / "SUB8B_FIX_AUDIT_SUMMARY.md").write_text(md, encoding="utf-8")
    print(json.dumps({"overall_passed": overall_passed, "secret_scan": payload["security_gates"]["secret_scan"], "output_dir": str(args.output_dir)}))
    return 0 if (overall_passed and secret_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
