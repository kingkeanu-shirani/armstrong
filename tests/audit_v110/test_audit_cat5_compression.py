"""Phase 4 failing-first regression tests — Category 5 & 6.5 & 7.4 (Compression, Honest Exporter, Real-Weight Tiers).

Self-contained so every test runs directly on parent commit df11903 (failing for the exact
stated defect) and passes on the remediated commit inside a read-only clean clone.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
RECOVERY_PARENT = Path.home() / "armstrong_recovery/models/Qwen3.6-35B-A3B"


def test_issue_5_1_5_2_5_7_6_5_header_derived_physical_budget_verifier_and_no_formula_self_check(tmp_path: Path) -> None:
    """5.1, 5.2, 5.7, 6.5: Delete matches_budget_exact formula self-check; enforce real .safetensors header <8.0B / <=5.50GB / separate BF16 deltas <=0.65B/<=1.30GB."""
    from safetensors.torch import save_file
    from armstrong.cortex import sub8b_merger

    merger_src = (REPO_ROOT / "src/armstrong/cortex/sub8b_merger.py").read_text(encoding="utf-8")
    assert '"matches_budget_exact": total_manifest_params == int(b["total_physical_params"])' not in merger_src, (
        "sub8b_merger.py still contains tautological matches_budget_exact formula self-comparison!"
    )
    assert hasattr(sub8b_merger, "verify_exported_checkpoint_physical_budget"), (
        "sub8b_merger missing header-derived verify_exported_checkpoint_physical_budget(ckpt_dir)"
    )

    # Create a miniature valid exported checkpoint with separate frozen base + BF16 delta shards + ghost_receptors
    ckpt_ok = tmp_path / "ckpt_ok"
    ckpt_ok.mkdir()
    save_file(
        {
            "model.visual.blocks.0.attn.qkv.weight": torch.zeros((16, 16), dtype=torch.int8),
            "mtp.layers.0.mlp.experts.gate_up_proj.qweight": torch.zeros((4, 8, 8), dtype=torch.uint8),
            "mtp.fc.weight": torch.zeros((16, 32), dtype=torch.bfloat16),
            "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight": torch.zeros((16, 16), dtype=torch.int8),
        },
        str(ckpt_ok / "model-base-00001-of-00001.safetensors"),
    )
    save_file(
        {"model.language_model.layers.0.mlp.experts.delta_A": torch.zeros((4, 16, 4), dtype=torch.bfloat16)},
        str(ckpt_ok / "model-deltas-00001-of-00001.safetensors"),
    )
    save_file(
        {"layer_0.full_router_weight": torch.zeros((8, 16), dtype=torch.bfloat16)},
        str(ckpt_ok / "ghost_receptors.safetensors"),
    )
    rep = sub8b_merger.verify_exported_checkpoint_physical_budget(ckpt_ok)
    assert rep["header_derived"] is True
    assert rep["bf16_delta_bits_per_param"] == 16.0
    assert rep["under_8p0b_logical"] is True
    assert rep["under_5p50_gb_decimal"] is True
    assert rep["deltas_separate_from_base"] is True
    assert rep["deltas_under_budget"] is True
    assert rep["passed"] is True

    # Missing separate delta shard OR oversized delta budget MUST fail closed!
    ckpt_mixed = tmp_path / "ckpt_mixed"
    ckpt_mixed.mkdir()
    save_file(
        {"model.language_model.layers.0.mlp.experts.delta_A": torch.zeros((4, 16, 4), dtype=torch.bfloat16)},
        str(ckpt_mixed / "model-base-00001-of-00001.safetensors"),
    )
    rep_bad = sub8b_merger.verify_exported_checkpoint_physical_budget(ckpt_mixed)
    assert rep_bad["passed"] is False, "Delta tensors mixed into frozen base shard must fail physical budget gate!"


def test_issue_5_8_real_ream_router_kl_equal_bit_leapquant_and_uniform_deltas_needles() -> None:
    """5.8: Non-zero REAM unmerged-vs-merged router KL, equal-bit LeapQuant accounting FP32 residual, uniform early/mid/recent DeltaS needles."""
    from armstrong.cortex import ream_meta_expert, state_and_kv_quant

    torch.manual_seed(1969)
    w_orig = torch.randn(16, 32)
    clusters = [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9], [10, 11], [12, 13], [14, 15]]
    centroids = [0, 2, 4, 6, 8, 10, 12, 14]
    _w_s, metrics = ream_meta_expert.slice_non_centroid_gate_rows(w_orig, clusters, centroids)
    assert "kl_sliced_vs_unmerged_cluster_sum" in metrics, (
        "ream_meta_expert.slice_non_centroid_gate_rows still reports tautological kl_sliced_vs_centroid: 0.0 instead of real unmerged router KL!"
    )
    assert float(metrics["kl_sliced_vs_unmerged_cluster_sum"]) > 0.0, (
        "KL between unmerged 256E cluster-summed router distribution and sliced K-centroid router must be > 0.0!"
    )

    # LeapQuant must account for its FP32 error-feedback residual buffer in total memory & compare equal-bit
    lq = state_and_kv_quant.benchmark_leapquant_vs_lrb_64step(num_layers=2, num_heads=2, state_dim=16, steps=16, window_size=4)
    assert "leapquant_fp32_error_feedback_bytes" in lq, (
        "LeapQuant benchmark omits FP32 error-feedback residual buffer bytes from memory accounting!"
    )
    assert int(lq["leapquant_fp32_error_feedback_bytes"]) > 0
    assert "leapquant_total_bytes_including_fp32_fb" in lq
    assert int(lq["leapquant_total_bytes_including_fp32_fb"]) > int(lq["leapquant_bytes"])

    # DeltaS benchmark must support/report uniform early/middle/recent needle depth distribution (1/3 each)
    ds = state_and_kv_quant.benchmark_deltas_vs_recency_carrier_kv(num_pages=24, page_size=8, num_heads=2, head_dim=16)
    assert ds.get("needle_depth_distribution") == "uniform_early_mid_recent", (
        f"DeltaS benchmark still excludes recent pages instead of uniform early/mid/recent: {ds.get('needle_depth_distribution')}"
    )


def test_issue_5_4_eora_excludes_zero_grad_params_and_template_disjoint_prompts() -> None:
    """5.4: EoRA/ROSD verification must exclude zero-grad params from trainable count & test >=50 template-disjoint tool prompts."""
    from armstrong.cortex import eora_compensation

    assert hasattr(eora_compensation, "count_nonzero_grad_trainable_params"), (
        "eora_compensation missing count_nonzero_grad_trainable_params excluding zero-grad/unused MTP params"
    )
    assert hasattr(eora_compensation, "build_template_disjoint_tool_call_eval"), (
        "eora_compensation missing n>=50 template-disjoint tool-call eval builder"
    )
    eval_items = eora_compensation.build_template_disjoint_tool_call_eval(n=50, seed=2027)
    assert len(eval_items) >= 50
    templates = {it["template_id"] for it in eval_items}
    assert len(templates) >= 10, "Template-disjoint tool-call eval must span diverse unseen templates"


def test_issue_7_4_conftest_real_weights_and_untested_gpu_reporting() -> None:
    """7.4: tests/conftest.py must wire real_weights/gpu markers and report skipped GPU tests explicitly as UNTESTED_NO_CUDA."""
    conftest = REPO_ROOT / "tests/conftest.py"
    assert conftest.is_file(), "Missing tests/conftest.py for real_weights and GPU UNTESTED reporting"
    src = conftest.read_text(encoding="utf-8")
    assert "UNTESTED_NO_CUDA" in src, "tests/conftest.py does not report skipped GPU tests as UNTESTED_NO_CUDA"
    assert "real_weights" in src, "tests/conftest.py does not register/handle real_weights marker"


@pytest.mark.real_weights
def test_issue_5_8_real_qwen36_router_ream_kl_nonzero() -> None:
    """5.8 real_weights: Verify real Qwen3.6-35B-A3B layer-0 router produces non-zero REAM cluster-sum KL."""
    if not RECOVERY_PARENT.is_dir():
        pytest.skip("Local ~/armstrong_recovery/models/Qwen3.6-35B-A3B checkpoint not present")
    from safetensors import safe_open
    from armstrong.cortex import ream_meta_expert

    idx = json.loads((RECOVERY_PARENT / "model.safetensors.index.json").read_text(encoding="utf-8"))
    key = "model.language_model.layers.0.mlp.gate.weight"
    with safe_open(str(RECOVERY_PARENT / idx["weight_map"][key]), framework="pt", device="cpu") as sf:
        w0 = sf.get_tensor(key).float()
    assert tuple(w0.shape) == (256, 2048)
    clusters = [[2 * i, 2 * i + 1] for i in range(128)]
    centroids = [2 * i for i in range(128)]
    _w_s, metrics = ream_meta_expert.slice_non_centroid_gate_rows(w0, clusters, centroids)
    assert float(metrics["kl_sliced_vs_unmerged_cluster_sum"]) > 1e-4
