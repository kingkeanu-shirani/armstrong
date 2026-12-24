"""
Project Armstrong — Phase 4 Step 4.2 Cloud Omega RL & Gen-2/Gen-3 Cut Pipeline Test Suite.

Verifies:
  1. `bash -n scripts/11_launch_cloud_omega_rl.sh` syntax, executability, and compliance.
  2. `bash scripts/11_launch_cloud_omega_rl.sh --help` and `--dry-run` (brodmann & uniform128).
  3. `scripts/12_run_omega_train_and_cut.py --help` and strict rejection of `--seed 1969`.
  4. `scripts/12_run_omega_train_and_cut.py --synthetic-smoke` full 4-stage real-PyTorch run:
     - Stage 1: brain_v1 SFT (`obs_max_abs_grad == 0.0`, `#47467`-safe, `read_jsonl` round-trip)
     - Stage 2: AZR + Tree-GRPO/GiGPO RLVR (`obs_max_abs_grad == 0.0`, `#47467`-safe)
     - Stage 3: Full Proof-2 + `--enable-omega` (`CASE`, `MacroBlockRecurrentDepthEngine`,
       `EphemeralTaskLoRA`, `PooledEvolutionarySynthesizer`, 6-track `agi_gauntlet`, `seed=2027`)
     - Stage 4: Gen-2 & Gen-3 Iterative CHAP + SVD + Boundary Distillation + `.safetensors` /
       `ghost_receptors.safetensors` / `model.safetensors.index.json` packing + exact reload via
       `CorticalSubstrate.from_pruned_checkpoint(...)` with strict monotonic parameter reduction.
  5. Real Hugging Face `Qwen3_5MoeForCausalLM` `#47467` token-mixer-only checkpointing audit.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Dict

import pytest
import torch
from transformers.models.qwen3_5_moe import Qwen3_5MoeForCausalLM, Qwen3_5MoeTextConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = REPO_ROOT / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from armstrong.cortex.recurrent_depth import assert_no_moe_expert_checkpointing
from armstrong.cortex.substrate import CorticalSubstrate
from armstrong.training.tree_grpo_loss import configure_qwen35_moe_checkpointing

LAUNCHER_SH = REPO_ROOT / "scripts" / "11_launch_cloud_omega_rl.sh"
PIPELINE_PY = REPO_ROOT / "scripts" / "12_run_omega_train_and_cut.py"


def _subproc_env() -> Dict[str, str]:
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "8"
    env["MKL_NUM_THREADS"] = "8"
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{_SRC_DIR}:{existing_pp}" if existing_pp else str(_SRC_DIR)
    return env


def test_launcher_bash_syntax_and_compliance() -> None:
    assert LAUNCHER_SH.exists(), f"Missing launcher script: {LAUNCHER_SH}"
    assert os.access(LAUNCHER_SH, os.X_OK), f"Launcher script is not executable: {LAUNCHER_SH}"

    proc = subprocess.run(
        ["bash", "-n", str(LAUNCHER_SH)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"bash -n failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    body = LAUNCHER_SH.read_text(encoding="utf-8")
    code_lines = "\n".join(
        line for line in body.splitlines() if not line.lstrip().startswith("#")
    )
    assert "set -euo pipefail" in code_lines
    assert "PYTORCH_CUDA_ALLOC_CONF" in code_lines
    assert "expandable_segments:True" in code_lines
    assert "apt install" not in code_lines
    assert "apt-get install" not in code_lines


def test_launcher_help_and_dry_run_variants() -> None:
    help_proc = subprocess.run(
        ["bash", str(LAUNCHER_SH), "--help"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0, help_proc.stderr
    for flag in (
        "--variant",
        "--checkpoint-dir",
        "--output-dir",
        "--run-gen2-gen3",
        "--synthetic-smoke",
        "--dry-run",
        "--help",
    ):
        assert flag in help_proc.stdout

    dry_brod = subprocess.run(
        ["bash", str(LAUNCHER_SH), "--dry-run"],
        cwd=str(REPO_ROOT),
        env=_subproc_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert dry_brod.returncode == 0, f"dry-run failed:\n{dry_brod.stderr}"
    assert "checkpoints/armstrong-18b-a3b-brodmann" in dry_brod.stdout
    assert "12_run_omega_train_and_cut.py" in dry_brod.stdout
    assert "expandable_segments:True" in dry_brod.stdout

    dry_unif = subprocess.run(
        [
            "bash",
            str(LAUNCHER_SH),
            "--variant",
            "uniform128",
            "--run-gen2-gen3",
            "--dry-run",
        ],
        cwd=str(REPO_ROOT),
        env=_subproc_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert dry_unif.returncode == 0, f"uniform128 dry-run failed:\n{dry_unif.stderr}"
    assert "checkpoints/armstrong-18b-a3b-uniform128" in dry_unif.stdout
    assert "--enable-gen2-gen3-cut" in dry_unif.stdout

    bad_var = subprocess.run(
        ["bash", str(LAUNCHER_SH), "--variant", "unknown_variant", "--dry-run"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_var.returncode != 0


def test_pipeline_help_and_seed_1969_rejection(tmp_path: Path) -> None:
    assert PIPELINE_PY.exists(), f"Missing pipeline script: {PIPELINE_PY}"
    assert os.access(PIPELINE_PY, os.X_OK), f"Pipeline script is not executable: {PIPELINE_PY}"

    help_proc = subprocess.run(
        [sys.executable, str(PIPELINE_PY), "--help"],
        cwd=str(REPO_ROOT),
        env=_subproc_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0, help_proc.stderr
    for flag in (
        "--checkpoint-dir",
        "--output-dir",
        "--synthetic-smoke",
        "--enable-gen2-gen3-cut",
        "--sft-steps",
        "--rlvr-steps",
        "--eval-per-track",
        "--seed",
        "--report-path",
    ):
        assert flag in help_proc.stdout

    bad_seed_proc = subprocess.run(
        [
            sys.executable,
            str(PIPELINE_PY),
            "--synthetic-smoke",
            "--seed",
            "1969",
            "--output-dir",
            str(tmp_path / "bad_seed_run"),
        ],
        cwd=str(REPO_ROOT),
        env=_subproc_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_seed_proc.returncode != 0
    assert "1969" in (bad_seed_proc.stderr + bad_seed_proc.stdout)


def test_pipeline_synthetic_smoke_end_to_end(tmp_path: Path) -> None:
    out_dir = tmp_path / "omega_smoke_out"
    report_path = out_dir / "omega_train_and_cut_report.json"

    proc = subprocess.run(
        [
            sys.executable,
            str(PIPELINE_PY),
            "--synthetic-smoke",
            "--output-dir",
            str(out_dir),
            "--report-path",
            str(report_path),
            "--sft-steps",
            "2",
            "--rlvr-steps",
            "2",
            "--eval-per-track",
            "2",
            "--seed",
            "2027",
        ],
        cwd=str(REPO_ROOT),
        env=_subproc_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"--synthetic-smoke failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
    )
    assert report_path.exists(), f"Missing atomic JSON report at {report_path}"

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["overall_passed"] is True
    assert report["eval_seed"] == 2027
    assert report["calibration_seed"] == 1969
    assert report["obs_max_abs_grad_summary"]["strict_zero_verified"] is True
    assert report["obs_max_abs_grad_summary"]["stage1_sft"] == 0.0
    assert report["obs_max_abs_grad_summary"]["stage2_rlvr"] == 0.0
    assert report["checkpointing_47467_summary"]["stage1_safe"] is True
    assert report["checkpointing_47467_summary"]["stage2_safe"] is True
    assert report["checkpointing_47467_summary"]["stage4_safe"] is True

    # Stage 1 checks
    s1 = report["stages"]["stage1_sft_brain_v1"]
    assert s1["passed"] is True
    assert s1["trajectories_verified"] == 4
    assert s1["steps_run"] == 2
    assert s1["obs_tokens_masked"] > 0
    assert s1["obs_max_abs_grad"] == 0.0
    assert s1["final_cortex_logit_grad_norm"] > 0.0
    assert Path(s1["jsonl_path"]).exists()

    # Stage 2 checks
    s2 = report["stages"]["stage2_azr_tree_grpo"]
    assert s2["passed"] is True
    assert s2["steps_run"] == 2
    assert s2["obs_tokens_masked"] > 0
    assert s2["obs_max_abs_grad"] == 0.0
    assert s2["buffer_sizes"]["B_ded"] >= 2
    assert s2["buffer_sizes"]["B_abd"] >= 2
    assert s2["buffer_sizes"]["B_ind"] >= 2

    # Stage 3 checks
    s3 = report["stages"]["stage3_omega_verification"]
    assert s3["passed"] is True
    assert s3["seed"] == 2027
    omega = s3["omega_verification"]
    for key in (
        "case_dynamic_k",
        "recurrent_depth",
        "ephemeral_task_lora",
        "pooled_evolutionary_synthesizer",
        "agi_gauntlet_omega",
    ):
        assert key in omega, f"Missing Omega verification section: {key}"
    assert omega["recurrent_depth"]["logits_finite"] is True
    assert omega["recurrent_depth"]["cache_isolated"] is True
    assert omega["ephemeral_task_lora"]["zero_residue_ok"] is True
    assert omega["pooled_evolutionary_synthesizer"]["rex_exact_solved"] is True
    assert omega["agi_gauntlet_omega"]["total_tasks"] == 12

    # Stage 4 Gen-2 & Gen-3 checks + physical safetensors reload verification
    s4 = report["stages"]["stage4_gen2_gen3_cut"]
    assert s4["passed"] is True
    assert s4["monotonic_param_reduction"] is True
    assert s4["gen1_total_params"] > s4["gen2_total_params"] > s4["gen3_total_params"]

    for gen_num, gen_key in ((2, "gen2"), (3, "gen3")):
        g_info = s4["generations"][gen_key]
        packed_dir = Path(g_info["packed_dir"])
        assert (packed_dir / "config.json").exists()
        assert (packed_dir / "ghost_receptors.safetensors").exists()
        assert (packed_dir / "model.safetensors.index.json").exists()
        assert (packed_dir / "armstrong_laminar_mask.json").exists()
        assert g_info["reloaded_logits_finite"] is True
        assert g_info["svd_compressed_projections"] > 0
        assert g_info["boundary_distillation"]["checkpointing_47467_audit"]["safe"] is True

        reloaded = CorticalSubstrate.from_pruned_checkpoint(
            packed_dir, device_map="cpu", dtype=torch.float32
        )
        assert reloaded.laminar_mask is not None
        assert reloaded.laminar_mask.surgery_generation == gen_num
        assert len(reloaded.ghost_router_weights) == 8
        # Original 32-expert full router vectors preserved intact!
        for l_idx, g_w in reloaded.ghost_router_weights.items():
            assert tuple(g_w.shape) == (32, 64), f"Layer {l_idx} ghost router shape changed: {g_w.shape}"


def test_hf_qwen35_moe_47467_checkpointing_invariant() -> None:
    """Verifies real Hugging Face Qwen3_5MoeForCausalLM complies strictly with transformers#47467."""
    hf_cfg = Qwen3_5MoeTextConfig(
        vocab_size=128,
        hidden_size=64,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=8,
        num_experts_per_tok=2,
        full_attention_interval=4,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        tie_word_embeddings=False,
    )
    model = Qwen3_5MoeForCausalLM(hf_cfg)
    audit = configure_qwen35_moe_checkpointing(model, use_reentrant=False)
    assert_no_moe_expert_checkpointing(model)
    assert len(audit["wrapped_mixers"]) == 4
    assert len(audit["skipped_experts"]) >= 4
    for name, mod in model.named_modules():
        if "experts" in name.lower():
            assert not bool(getattr(mod, "gradient_checkpointing", False))
