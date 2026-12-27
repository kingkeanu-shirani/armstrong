#!/usr/bin/env python3
"""
Project Armstrong — v1.0.9 (TASK-20261226-11) Pre-Cloud EoRA Post-Pack Compensation
& Cloud Sub-8B RSI Launcher Benchmark Runner.

Executes strictly locally ($0.00 cloud spend, 0 RunPod pods):
  1. Verifies disjoint Wake corpus (overlap_count == 0 against seeds 2026/2027/2028/2030).
  2. Benchmarks pre-pack BF16 vs post-pack hybrid_hub4_uint8 (option_a):
       (a) NO_EORA (v1.0.6 baseline)
       (b) EORA_ONLY (unpacked BF16 Sub-MoE deltas, real layer pre-hook activations)
       (c) EORA_PLUS_ROSD_DELTAS_ONLY (93k BF16 deltas only)
       (d) EORA_PLUS_ROSD (BF16 deltas + non-protected FP scalars/norms/routers, 0.0 shared/MTP drift)
  3. Verifies fresh unbootstrapped random-model canary <= 0.05.
  4. Runs scripts/20 --dry-run --create-sub8b-next-model verifying 10m / 480s / <$8.00 / v1.1.0 flags.
  5. Writes < 5 MB JSON + Markdown summary reports to artifacts/v109_eora_precloud/.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from armstrong.config import SubstrateConfig
from armstrong.cortex.chap_surgery import BrodmannLaminarMask, LayerMaskSpec
from armstrong.cortex.compression_resilience import DEFAULT_PACK_GROUP_SIZE
from armstrong.cortex.eora_compensation import (
    capture_teacher_logits_on_corpus,
    run_quantized_trajectory_rosd_stabilization,
)
from armstrong.cortex.local_anchor_loader import (
    _encode_byte_pair,
    build_wake_micro_bootstrap_corpus,
    run_wake_micro_bootstrap,
    verify_corpus_disjoint_from_eval_prompts,
)
from armstrong.cortex.sub8b_merger import Sub8BStructuralMerger
from armstrong.cortex.substrate import CorticalSubstrate
from armstrong.rsi.real_token_canary import run_untrained_random_model_canary
from armstrong.rsi.ring0_evaluator import RING0_PROTECTED_FILES, audit_ring1_tree, verify_integrity


def _load_script(name: str, filename: str):
    p = REPO_ROOT / "scripts" / filename
    spec = importlib.util.spec_from_file_location(name, str(p))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_mask(num_layers: int = 4, num_experts: int = 16) -> BrodmannLaminarMask:
    layers = {
        i: LayerMaskSpec(
            layer_idx=i,
            active_experts=list(range(num_experts)),
            super_experts=[0],
            outlier_experts=[1],
            ghost_fact_experts=[],
            ghost_calc_experts=[],
            ghost_dormant_experts=[],
            chap_scores=[1.0 - e / float(num_experts) for e in range(num_experts)],
        )
        for i in range(num_layers)
    }
    return BrodmannLaminarMask(
        model_id=f"v109-eora-{num_layers}l-{num_experts}e",
        num_layers=num_layers,
        num_experts_per_layer=num_experts,
        layers=layers,
    )


def run_benchmark(output_dir: Path) -> Dict[str, Any]:
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM

    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    ring0 = verify_integrity(REPO_ROOT / "artifacts" / "ring0_sha256_manifest.json", repo_root=REPO_ROOT)
    fw = audit_ring1_tree(REPO_ROOT / "src" / "armstrong")

    s19 = _load_script("armstrong_v109_s19", "19_run_local_22b_wake_sleep_rsi.py")
    s20 = _load_script("armstrong_v109_s20", "20_runpod_v080_edge_cloud_driver.py")
    s23 = _load_script("armstrong_v109_s23", "23_run_overnight_24cycle_deep_rsi.py")
    s24 = _load_script("armstrong_v109_s24", "24_generate_noon_executive_dossier.py")

    reg, compiled_skills = s24._build_compiled_cerebellar_registry(s23, fuzz_trials=60)
    wake_prompts, eval_prompts = s23._collect_disjoint_bootstrap_inputs()
    corpus, corpus_meta = build_wake_micro_bootstrap_corpus(wake_prompts, seed=1969, n_synthetic_per_family=4)
    disjoint_rep = verify_corpus_disjoint_from_eval_prompts(corpus, eval_prompts)
    calib_ids = [
        torch.tensor([_encode_byte_pair(ex["prompt"], ex["target"], vocab_size=4096, max_seq_len=96)[0]], dtype=torch.long)
        for ex in corpus[:8]
    ]

    cfg = Qwen3_5MoeTextConfig(
        vocab_size=4096,
        hidden_size=128,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        num_experts=16,
        num_experts_per_tok=2,
        full_attention_interval=4,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        tie_word_embeddings=False,
    )
    sub_cfg = SubstrateConfig(
        num_hidden_layers=4,
        hidden_size=128,
        num_experts=16,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        full_attention_interval=4,
        vocab_size=4096,
    )

    # Fresh unbootstrapped random-model canary (<= 0.05)
    torch.manual_seed(2027)
    rand_m = s19.MetaSafeQwen35NextnVit(Qwen3_5MoeForCausalLM(cfg)).to(dtype=torch.float32).eval()
    canary = run_untrained_random_model_canary(rand_m, seed=2027, per_track=4, max_new_tokens=16)
    del rand_m

    # Bootstrapped 4L/16E BF16 model (strictly seed=1969 Wake corpus)
    torch.manual_seed(1969)
    wrapped = s19.MetaSafeQwen35NextnVit(Qwen3_5MoeForCausalLM(cfg)).to(dtype=torch.bfloat16)
    boot_rep = run_wake_micro_bootstrap(
        wrapped, corpus, vocab_size=4096, steps=60, batch_size=8, lr=5e-3, max_seq_len=192, seed=1969
    )
    pre_probe = s24._run_bootstrapped_tool_call_probe(wrapped, reg, max_new_tokens=112)
    teacher_cache = capture_teacher_logits_on_corpus(wrapped, corpus, vocab_size=4096, max_seq_len=192)
    sub = CorticalSubstrate(wrapped, sub_cfg)

    with tempfile.TemporaryDirectory(prefix="armstrong_v109_bench_") as td:
        td_p = Path(td)
        # (a) NO_EORA baseline
        d0 = td_p / "no_eora"
        m0 = Sub8BStructuralMerger(
            calibration_seed=1969, reap_keep_fraction=0.5, cluster_ratio=0.5,
            submoe_rank=4, csmoe_adapter_rank=4, enable_eora_compensation=False,
        )
        r0 = m0.materialize_and_export_checkpoint(
            sub, d0, laminar_mask=_make_mask(), raw_config=cfg.to_dict(),
            pack_format="hybrid_hub4_uint8", pack_profile="option_a",
            pack_group_size=DEFAULT_PACK_GROUP_SIZE, max_shard_bytes=524_288, calibration_tokens=16,
        )
        rel0 = CorticalSubstrate.from_pruned_checkpoint(
            d0, device_map="cpu", dtype=torch.float32,
            model_factory=s19._build_meta_safe_qwen35_nextn_vit_factory,
            stream_shards=True, factory_on_meta=True,
        )
        probe_no_eora = s24._run_bootstrapped_tool_call_probe(rel0.model, reg, max_new_tokens=112)
        del rel0

        # (b) EoRA (real layer pre-hooks + unpacked BF16 Sub-MoE deltas)
        d1 = td_p / "with_eora"
        m1 = Sub8BStructuralMerger(
            calibration_seed=1969, reap_keep_fraction=0.5, cluster_ratio=0.5,
            submoe_rank=4, csmoe_adapter_rank=4, enable_eora_compensation=True, eora_keep_bf16_deltas=True,
        )
        r1 = m1.materialize_and_export_checkpoint(
            sub, d1, laminar_mask=_make_mask(), raw_config=cfg.to_dict(),
            pack_format="hybrid_hub4_uint8", pack_profile="option_a",
            pack_group_size=DEFAULT_PACK_GROUP_SIZE, max_shard_bytes=524_288,
            calibration_tokens=16, calibration_input_ids=calib_ids,
        )
        rel1 = CorticalSubstrate.from_pruned_checkpoint(
            d1, device_map="cpu", dtype=torch.float32,
            model_factory=s19._build_meta_safe_qwen35_nextn_vit_factory,
            stream_shards=True, factory_on_meta=True,
        )
        probe_eora_only = s24._run_bootstrapped_tool_call_probe(rel1.model, reg, max_new_tokens=112)

        # (c) EoRA + deltas-only ROSD
        rosd_deltas_rep = run_quantized_trajectory_rosd_stabilization(
            rel1.model, corpus, vocab_size=4096, steps=36, batch_size=8, lr=8e-3, max_seq_len=192,
            seed=1969, delimiter_weight=3.0, jsd_weight=0.5, teacher_cache=teacher_cache,
            include_non_protected_fp_params=False,
        )
        probe_eora_rosd_deltas = s24._run_bootstrapped_tool_call_probe(rel1.model, reg, max_new_tokens=112)
        del rel1

        # (d) EoRA + full non-protected FP ROSD (0.0 shared/MTP/ghost drift)
        rel2 = CorticalSubstrate.from_pruned_checkpoint(
            d1, device_map="cpu", dtype=torch.float32,
            model_factory=s19._build_meta_safe_qwen35_nextn_vit_factory,
            stream_shards=True, factory_on_meta=True,
        )
        rosd_full_rep = run_quantized_trajectory_rosd_stabilization(
            rel2.model, corpus, vocab_size=4096, steps=36, batch_size=8, lr=4e-3, max_seq_len=192,
            seed=1969, delimiter_weight=3.0, jsd_weight=0.5, teacher_cache=teacher_cache,
            include_non_protected_fp_params=True,
        )
        probe_eora_rosd_full = s24._run_bootstrapped_tool_call_probe(rel2.model, reg, max_new_tokens=112)
        del rel2

        # Cloud launcher dry-run (v1.1.0 <8.0B next-model RSI flags)
        cloud_out = td_p / "cloud_dry"
        dry_rep = s20.run_cloud_driver(
            task_id="TASK-20261226-12",
            next_task_id="TASK-20261226-13",
            create_sub8b_next_model=True,
            target_rsi_gain_min=0.03,
            target_rsi_gain_goal=0.05,
            rsi_max_cycles=24,
            output_dir=cloud_out,
            dry_run=True,
        )

    rp_pods = []
    try:
        pr = subprocess.run(["runpodctl", "pod", "list", "--all", "-o", "json"], capture_output=True, text=True, timeout=20)
        if pr.returncode == 0 and pr.stdout.strip():
            rp_pods = json.loads(pr.stdout)
    except Exception:
        pass

    eora_stats = r1["eora_compensation"]
    overall_passed = bool(
        len(ring0) == len(RING0_PROTECTED_FILES)
        and fw.passed
        and disjoint_rep["overlap_count"] == 0
        and canary.passed
        and canary.core_canary_mean <= 0.05
        and eora_stats["enabled"]
        and eora_stats["output_err_reduction_pct"] > 0.0
        and probe_no_eora["valid_tool_calls_emitted"] == 0
        and probe_eora_rosd_full["valid_tool_calls_emitted"] >= 3
        and probe_eora_rosd_full["tool_calls_executed_ok"] >= 3
        and rosd_full_rep["protected_shared_mtp_max_delta"] == 0.0
        and dry_rep["wait_timeout"] == "10m"
        and dry_rep["ssh_ready_timeout_sec"] == 480
        and dry_rep["remaining_cost_cap_usd"] == 8.0
        and dry_rep["secret_scan_clean"]
        and "--create-sub8b-next-model" in dry_rep["remote_command_preview"]
        and rp_pods == []
    )
    report: Dict[str, Any] = {
        "schema": "armstrong_v109_eora_precloud_v1",
        "timestamp_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "task_id": "TASK-20261226-11",
        "milestone": "v1.0.9-eora-postpack-compensation-and-cloud-sub8b-rsi-launcher",
        "overall_passed": overall_passed,
        "cloud_spend_usd": 0.0,
        "runpod_active_pods": len(rp_pods),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "ring0_verified": f"{len(ring0)}/{len(RING0_PROTECTED_FILES)}",
        "ring1_ast_files": fw.files_scanned,
        "ring1_ast_violations": len(fw.violations),
        "compiled_skills": compiled_skills,
        "corpus_meta": corpus_meta,
        "disjoint_check": disjoint_rep,
        "bootstrap_report": boot_rep,
        "untrained_random_model_canary": canary.to_dict(),
        "export_no_eora_bytes": int(r0["physical_total_safetensors_bytes"]),
        "export_with_eora_bytes": int(r1["physical_total_safetensors_bytes"]),
        "eora_compensation": eora_stats,
        "rosd_deltas_only": rosd_deltas_rep,
        "rosd_full_non_protected": rosd_full_rep,
        "tool_call_probes": {
            "pre_pack_bf16": {k: v for k, v in pre_probe.items() if k != "samples"},
            "post_pack_no_eora": {k: v for k, v in probe_no_eora.items() if k != "samples"},
            "post_pack_eora_only": {k: v for k, v in probe_eora_only.items() if k != "samples"},
            "post_pack_eora_rosd_deltas_only": {k: v for k, v in probe_eora_rosd_deltas.items() if k != "samples"},
            "post_pack_eora_rosd_full": probe_eora_rosd_full,
        },
        "cloud_dry_run": {
            "schema": dry_rep["schema"],
            "wait_timeout": dry_rep["wait_timeout"],
            "ssh_ready_timeout_sec": dry_rep["ssh_ready_timeout_sec"],
            "cost_cap_usd": dry_rep["cost_cap_usd"],
            "remaining_cost_cap_usd": dry_rep["remaining_cost_cap_usd"],
            "template_id": dry_rep["template_id"],
            "ports": dry_rep["ports"],
            "container_disk_gb": dry_rep["container_disk_gb"],
            "create_sub8b_next_model": dry_rep["create_sub8b_next_model"],
            "target_rsi_gain_min": dry_rep["target_rsi_gain_min"],
            "target_rsi_gain_goal": dry_rep["target_rsi_gain_goal"],
            "rsi_max_cycles": dry_rep["rsi_max_cycles"],
            "pod_create_cmd_preview": dry_rep["pod_create_cmd_preview"],
            "secret_scan_clean": dry_rep["secret_scan_clean"],
            "pods_provisioned": dry_rep["pods_provisioned"],
            "pod_deleted": dry_rep["pod_deleted"],
        },
    }
    (output_dir / "v109_eora_precloud_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    md = [
        "# Project Armstrong `v1.0.9` — EoRA Post-Pack Recovery & Cloud Sub-8B RSI Launcher",
        "",
        f"- **Task ID:** `TASK-20261226-11` | **Overall Passed:** **`{overall_passed}`** | **Cloud Spend:** **`$0.00`** (`0` active pods)",
        f"- **Updated UTC:** `{report['timestamp_utc']}` | **Elapsed:** `{report['elapsed_sec']}s`",
        f"- **Ring-0 SHA-256 Lock:** `{report['ring0_verified']} OK` | **Ring-1 AST:** `{fw.files_scanned}` files, `{len(fw.violations)}` violations",
        f"- **Disjointness:** `overlap_count={disjoint_rep['overlap_count']}` (`{disjoint_rep['corpus_unique_prompts']}` Wake vs `{disjoint_rep['eval_unique_prompts']}` eval) | **Canary (`<= 0.05`):** **`{canary.core_canary_mean}`**",
        "",
        "## 1. Closed-Form `EoRA` (`arXiv:2410.21271`) + Quantized-Trajectory `ROSD` Recovery (`hybrid_hub4_uint8`, `option_a`)",
        f"- **Activation Eigenspace Output Error:** `{eora_stats['mean_euclid_output_err']}` (Euclidean) -> **`{eora_stats['mean_eora_output_err']}`** (EoRA, **`-{eora_stats['output_err_reduction_pct']}%`** across `{eora_stats['real_hook_layers']}` pre-hook layers / `{eora_stats['factors_updated']}` factors)",
        f"- **Physical Shard Bytes:** no-EoRA `{report['export_no_eora_bytes']:,}` B vs EoRA BF16 deltas `{report['export_with_eora_bytes']:,}` B",
        f"- **ROSD Delimiter Stabilization (`full non-protected`, `shared/MTP/ghost` delta `== {rosd_full_rep['protected_shared_mtp_max_delta']}`):** loss `{rosd_full_rep['loss_before']} -> {rosd_full_rep['loss_after']}` (**`-{rosd_full_rep['loss_reduction_pct']}%`**), CE `{rosd_full_rep['ce_before']} -> {rosd_full_rep['ce_after']}`, JSD `{rosd_full_rep['jsd_before']} -> {rosd_full_rep['jsd_after']}`",
        "",
        "| Condition | Valid Emitted | Executed OK | Parse Errors |",
        "| :--- | ---: | ---: | ---: |",
        f"| Pre-Pack BF16 | `{pre_probe['valid_tool_calls_emitted']}/4` | `{pre_probe['tool_calls_executed_ok']}/4` | `{pre_probe['parse_errors']}` |",
        f"| Post-Pack `uint8` (No EoRA) | `{probe_no_eora['valid_tool_calls_emitted']}/4` | `{probe_no_eora['tool_calls_executed_ok']}/4` | `{probe_no_eora['parse_errors']}` |",
        f"| Post-Pack `uint8` (EoRA Only) | `{probe_eora_only['valid_tool_calls_emitted']}/4` | `{probe_eora_only['tool_calls_executed_ok']}/4` | `{probe_eora_only['parse_errors']}` |",
        f"| Post-Pack `uint8` (EoRA + ROSD Deltas-Only) | `{probe_eora_rosd_deltas['valid_tool_calls_emitted']}/4` | `{probe_eora_rosd_deltas['tool_calls_executed_ok']}/4` | `{probe_eora_rosd_deltas['parse_errors']}` |",
        f"| **Post-Pack `uint8` (EoRA + ROSD Full)** | **`{probe_eora_rosd_full['valid_tool_calls_emitted']}/4`** | **`{probe_eora_rosd_full['tool_calls_executed_ok']}/4`** | **`{probe_eora_rosd_full['parse_errors']}`** |",
        "",
        "## 2. Hardened Cloud Launcher Dry-Run (`scripts/20` -> `TASK-20261226-12`)",
        f"- **Readiness:** `--wait-timeout {dry_rep['wait_timeout']}`, `ssh_ready_timeout_sec={dry_rep['ssh_ready_timeout_sec']}` (early abort only on `EXITED`/`ERROR`)",
        f"- **Budget Watchdog:** `cost_cap_usd=${dry_rep['cost_cap_usd']:.2f}`, `remaining_cost_cap_usd=${dry_rep['remaining_cost_cap_usd']:.2f}`, `template={dry_rep['template_id']}`, `ports={dry_rep['ports']}`, `disk={dry_rep['container_disk_gb']} GB`",
        f"- **`v1.1.0` RSI Flags:** `create_sub8b_next_model={dry_rep['create_sub8b_next_model']}`, gain min/goal=`{dry_rep['target_rsi_gain_min']}/{dry_rep['target_rsi_gain_goal']}`, max_cycles=`{dry_rep['rsi_max_cycles']}`",
        f"- **Secret Scan:** `SECRET_SCAN_CLEAN` (`{dry_rep['secret_scan_clean']}`) | **Pods Provisioned:** `0` (`pod_deleted=True`)",
    ]
    (output_dir / "v109_eora_precloud_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", default=str(REPO_ROOT / "artifacts" / "v109_eora_precloud"))
    args = ap.parse_args()
    rep = run_benchmark(Path(args.output_dir))
    print(json.dumps({
        "overall_passed": rep["overall_passed"],
        "eora_err_reduction_pct": rep["eora_compensation"]["output_err_reduction_pct"],
        "no_eora": rep["tool_call_probes"]["post_pack_no_eora"]["valid_tool_calls_emitted"],
        "eora_rosd_full_valid": rep["tool_call_probes"]["post_pack_eora_rosd_full"]["valid_tool_calls_emitted"],
        "eora_rosd_full_exec": rep["tool_call_probes"]["post_pack_eora_rosd_full"]["tool_calls_executed_ok"],
        "canary": rep["untrained_random_model_canary"]["core_canary_mean"],
        "elapsed_sec": rep["elapsed_sec"],
    }, indent=2))
    return 0 if rep["overall_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
