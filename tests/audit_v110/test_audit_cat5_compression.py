"""Behavioral regression tests — Category 5 & 6.5 (Compression Budgets, Physical Size Verifier, EoRA)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

REPO_ROOT = Path(__file__).resolve().parents[2]
RECOVERY_PARENT = Path.home() / "armstrong_recovery/models/Qwen3.6-35B-A3B"


def test_issue_5_1_5_2_5_6_5_7_realistic_projection_defaults_and_retired_419gib() -> None:
    """5.1, 5.2, 5.6, 5.7: Budget defaults use full ViT + full MTP + 16-bit BF16 deltas, labeled projection (not pass gate); 4.19 GiB helpers removed."""
    from armstrong.cortex import compression_resilience, sub8b_merger

    # 5.6: Removed withdrawn 22.89B 4.19 GiB projection helpers
    assert not hasattr(compression_resilience, "project_22p89b_checkpoint_gb")
    assert not hasattr(compression_resilience, "project_22p89b_checkpoint_breakdown")
    assert not hasattr(compression_resilience, "V070_RSI_EXACT_COMPONENT_BYTES")

    cfg = sub8b_merger.Sub8BBudgetConfig()
    assert cfg.vit_keep_fraction == 1.0
    assert cfg.mtp_retained_experts == 256
    assert cfg.routed_delta_bpw == 16.0

    budget = sub8b_merger.compute_sub8b_parameter_budget(cfg)
    assert budget["evidence_class"] == "projection"
    assert budget["is_pass_gate"] is False
    assert float(budget["routed_delta_bpw_assumed"]) == 16.0
    assert int(budget["vit_params"]) >= 440_000_000
    assert int(budget["mtp_compressed_params"]) >= 800_000_000


def test_issue_6_5_physical_size_verifier_subfolders_bin_truncation_dtype_and_merger_deltas(tmp_path: Path) -> None:
    """6.5: Size verifier searches subfolders, counts .bin, rejects truncated files, reads dtype bit width, recognizes gu_da/gu_db/dn_da/dn_db/_ad_a/_ad_b."""
    from armstrong.cortex import sub8b_merger

    # 1. Valid checkpoint with subfolder, BF16 merger delta names in separate delta shard
    ckpt_ok = tmp_path / "ckpt_ok"
    (ckpt_ok / "sub").mkdir(parents=True)
    save_file(
        {
            "model.visual.blocks.0.attn.qkv.weight": torch.zeros((16, 16), dtype=torch.int8),
            "mtp.layers.0.mlp.experts.gate_up_proj.qweight": torch.zeros((4, 8, 8), dtype=torch.uint8),
            "mtp.fc.weight": torch.zeros((16, 32), dtype=torch.bfloat16),
            "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight": torch.zeros((16, 16), dtype=torch.int8),
        },
        str(ckpt_ok / "sub" / "model-base-00001-of-00001.safetensors"),
    )
    save_file(
        {
            "model.language_model.layers.0.mlp.experts.gu_da": torch.zeros((4, 16, 4), dtype=torch.bfloat16),
            "model.language_model.layers.0.mlp.experts.gu_db": torch.zeros((4, 4, 16), dtype=torch.bfloat16),
            "model.language_model.layers.0.mlp.experts.dn_da": torch.zeros((4, 16, 4), dtype=torch.bfloat16),
            "model.language_model.layers.0.mlp.experts.dn_db": torch.zeros((4, 4, 16), dtype=torch.bfloat16),
            "model.language_model.layers.0.mlp.experts.e0_ad_a": torch.zeros((16, 4), dtype=torch.bfloat16),
            "model.language_model.layers.0.mlp.experts.e0_ad_b": torch.zeros((4, 16), dtype=torch.bfloat16),
        },
        str(ckpt_ok / "model-deltas-00001-of-00001.safetensors"),
    )
    save_file(
        {"layer_0.full_router_weight": torch.zeros((8, 16), dtype=torch.bfloat16)},
        str(ckpt_ok / "ghost_receptors.safetensors"),
    )
    rep_ok = sub8b_merger.verify_exported_checkpoint_physical_budget(ckpt_ok)
    assert rep_ok["passed"] is True
    assert rep_ok["header_derived"] is True
    assert rep_ok["bf16_delta_bits_per_param"] == 16.0
    assert int(rep_ok["delta_logical_params"]) == (4 * 16 * 4 * 4) + (16 * 4 * 2)

    # 2. Merger delta name (gu_da) placed inside base shard MUST FAIL
    ckpt_mixed = tmp_path / "ckpt_mixed"
    ckpt_mixed.mkdir()
    save_file(
        {"model.language_model.layers.0.mlp.experts.gu_da": torch.zeros((4, 16, 4), dtype=torch.bfloat16)},
        str(ckpt_mixed / "model-base-00001-of-00001.safetensors"),
    )
    rep_mixed = sub8b_merger.verify_exported_checkpoint_physical_budget(ckpt_mixed)
    assert rep_mixed["passed"] is False
    assert rep_mixed["deltas_separate_from_base"] is False

    # 3. FP32 delta reads 32.0 bits/param from tensor dtype (not hardcoded 16.0); quantized INT8 delta fails BF16 check
    ckpt_fp32_delta = tmp_path / "ckpt_fp32_delta"
    ckpt_fp32_delta.mkdir()
    save_file({"w": torch.zeros((8, 8), dtype=torch.int8)}, str(ckpt_fp32_delta / "model-base-00001-of-00001.safetensors"))
    save_file(
        {"model.language_model.layers.0.mlp.experts.gu_da": torch.zeros((4, 16, 4), dtype=torch.float32)},
        str(ckpt_fp32_delta / "model-deltas-00001-of-00001.safetensors"),
    )
    rep_fp32 = sub8b_merger.verify_exported_checkpoint_physical_budget(ckpt_fp32_delta)
    assert rep_fp32["delta_measured_bits_per_param"] == 32.0

    ckpt_int8_delta = tmp_path / "ckpt_int8_delta"
    ckpt_int8_delta.mkdir()
    save_file({"w": torch.zeros((8, 8), dtype=torch.int8)}, str(ckpt_int8_delta / "model-base-00001-of-00001.safetensors"))
    save_file(
        {"model.language_model.layers.0.mlp.experts.gu_da": torch.zeros((4, 16, 4), dtype=torch.int8)},
        str(ckpt_int8_delta / "model-deltas-00001-of-00001.safetensors"),
    )
    rep_int8 = sub8b_merger.verify_exported_checkpoint_physical_budget(ckpt_int8_delta)
    assert rep_int8["passed"] is False
    assert rep_int8["delta_measured_bits_per_param"] == 8.0

    # 4. Truncated .safetensors file MUST fail closed (raises ValueError)
    ckpt_trunc = tmp_path / "ckpt_trunc"
    ckpt_trunc.mkdir()
    good_sf = ckpt_ok / "model-deltas-00001-of-00001.safetensors"
    raw = good_sf.read_bytes()
    (ckpt_trunc / "model-deltas-00001-of-00001.safetensors").write_bytes(raw[:-16])
    with pytest.raises(ValueError):
        sub8b_merger.verify_exported_checkpoint_physical_budget(ckpt_trunc)

    # 5. .bin weight file in subfolder is counted toward total physical bytes
    ckpt_bin = tmp_path / "ckpt_bin"
    (ckpt_bin / "nested").mkdir(parents=True)
    save_file({"w": torch.zeros((8, 8), dtype=torch.int8)}, str(ckpt_bin / "model-base-00001-of-00001.safetensors"))
    save_file({"gu_da": torch.zeros((4, 4), dtype=torch.bfloat16)}, str(ckpt_bin / "model-deltas-00001-of-00001.safetensors"))
    (ckpt_bin / "nested" / "extra_weights.bin").write_bytes(b"\x00" * 4096)
    rep_bin = sub8b_merger.verify_exported_checkpoint_physical_budget(ckpt_bin)
    assert int(rep_bin["extra_weight_bytes_decimal"]) == 4096
    assert int(rep_bin["total_disk_bytes_decimal"]) >= 4096


def test_issue_5_4_eora_nonzero_grad_counter_and_retired_bootstrap() -> None:
    """5.4: Zero-grad parameter counter excludes unused weights; [[index%5]] bootstrap & unused ROSD helper deleted."""
    from armstrong.cortex import eora_compensation, local_anchor_loader

    assert not hasattr(local_anchor_loader, "build_wake_micro_bootstrap_corpus")
    assert not hasattr(local_anchor_loader, "run_wake_micro_bootstrap")
    assert not hasattr(eora_compensation, "run_quantized_trajectory_rosd_stabilization")

    used = torch.nn.Linear(4, 4, bias=False)
    unused = torch.nn.Linear(4, 4, bias=False)
    m = torch.nn.ModuleDict({"used": used, "unused": unused})
    loss = m["used"](torch.ones(2, 4)).sum()
    loss.backward()
    counts = eora_compensation.count_nonzero_grad_trainable_params(m)
    assert int(counts["nonzero_grad_trainable_params"]) == 16
    assert int(counts["zero_grad_excluded_params"]) == 16


@pytest.mark.real_weights
def test_issue_5_8_real_qwen36_router_ream_kl_nonzero() -> None:
    """5.8 real_weights: Real Qwen3.6-35B-A3B layer-0 router produces non-zero REAM cluster-sum KL."""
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
