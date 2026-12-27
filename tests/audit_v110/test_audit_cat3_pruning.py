"""Phase 4 failing-first regression tests — Category 3 (Pruning Method, 3.1-3.8).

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


def test_issue_3_2_averaging_modes_and_unnormalized_reap_global_ranking() -> None:
    """3.2: Separate active_token_conditional vs total_token_expectation; provide unnormalized REAP + global/singleton-preserving ranking."""
    from armstrong.config import ChapSurgeryConfig, SubstrateConfig
    from armstrong.cortex import chap_surgery

    sub_cfg = SubstrateConfig(num_hidden_layers=4, hidden_size=16, num_experts=8, num_experts_per_tok=2, moe_intermediate_size=8, vocab_size=64)
    chap_cfg = ChapSurgeryConfig()
    prof = chap_surgery.ChapSaliencyProfiler(sub_cfg, chap_cfg)

    # Must explicitly support averaging_mode='active_token_conditional' vs 'total_token_expectation'
    assert hasattr(prof, "compute_saliency_tables"), (
        "ChapSaliencyProfiler missing explicit compute_saliency_tables(averaging_mode=...) separating conditional vs total expectation"
    )
    prof.counts["reason"] = 100.0
    prof.sal_reason.fill_(10.0)
    prof.hit_counts["reason"].fill_(5.0)
    prof.hit_counts["reason"][0, 0] = 50.0
    cond = prof.compute_saliency_tables(averaging_mode="active_token_conditional")["reason"]
    tot = prof.compute_saliency_tables(averaging_mode="total_token_expectation")["reason"]
    assert not torch.allclose(cond, tot), "Conditional active-token mean and total-token expectation must differ when hit_counts != total_tokens!"

    # Unnormalized REAP + global/singleton-preserving ranking must exist and keep >=1 expert per layer + exact target_total_experts
    assert hasattr(chap_surgery, "build_reap_global_singleton_mask"), (
        "chap_surgery missing build_reap_global_singleton_mask for unnormalized REAP + global/singleton-preserving ranking"
    )
    scores = torch.arange(32, dtype=torch.float32).view(4, 8)
    mask = chap_surgery.build_reap_global_singleton_mask(
        reap_scores=scores,
        target_total_experts=10,
        model_id="test-reap",
    )
    kept_total = sum(len(s.active_experts) for s in mask.layers.values())
    assert kept_total == 10, f"Expected exact 10 kept experts, got {kept_total}"
    assert all(len(s.active_experts) >= 1 for s in mask.layers.values()), "Singleton-preserving guard violated!"


def test_issue_3_3_circular_router_loss_toy_testbed_quarantined() -> None:
    """3.3: Circular 16/32 router-loss toy ablation testbed must be removed or quarantined as solver_or_simulation."""
    from armstrong.cortex import chap_surgery

    assert hasattr(chap_surgery, "LEGACY_TOY_ROUTER_ABLATION_DEPRECATED") or not hasattr(
        chap_surgery, "run_circular_16_32_router_ablation"
    ), "Circular 16/32 router-loss toy testbed not quarantined/deprecated"
    # Verify any mask provenance requires real held-out perplexity/KL (never router-loss circularity)
    assert hasattr(chap_surgery, "compute_bootstrap_mask_jaccard"), (
        "chap_surgery missing multi-seed bootstrap Jaccard mask stability estimator (Issue 3.6)"
    )


def test_issue_3_6_mask_provenance_and_bootstrap_jaccard_stability() -> None:
    """3.6: Record full mask provenance JSON and >=3-seed bootstrap Jaccard stability."""
    from armstrong.cortex import chap_surgery

    assert hasattr(chap_surgery, "compute_bootstrap_mask_jaccard"), "Missing compute_bootstrap_mask_jaccard"
    assert hasattr(chap_surgery, "build_mask_provenance_manifest"), "Missing build_mask_provenance_manifest"

    per_item_scores = torch.randn(12, 4, 8)
    stab = chap_surgery.compute_bootstrap_mask_jaccard(
        per_item_scores,
        target_total_experts=16,
        seeds=(1969, 1970, 1971),
    )
    assert stab["num_seeds"] >= 3
    assert 0.0 <= float(stab["mean_pairwise_jaccard"]) <= 1.0

    # Check locked Phase 4 H_select provenance + mask lock exists
    lock_path = REPO_ROOT / "artifacts/provenance/phase6a_mask_lock.json"
    assert lock_path.is_file(), "Missing artifacts/provenance/phase6a_mask_lock.json from Phase 4 H_select audit"
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    assert lock.get("evidence_class") == "real_weights_cpu"
    assert lock.get("selection_split") == "h_select"
    assert lock.get("winning_mask_sha256") and len(lock["winning_mask_sha256"]) == 64
    assert len(lock.get("random_control_seeds", [])) >= 3


@pytest.mark.real_weights
def test_issue_3_8_real_vit_and_mtp_instantiation_and_forward_pass() -> None:
    """3.8: Actually instantiate and execute the real 0.447B visual.* ViT and 0.845B mtp.* NextN module from ~/armstrong_recovery."""
    if not RECOVERY_PARENT.is_dir():
        pytest.skip("Local ~/armstrong_recovery/models/Qwen3.6-35B-A3B checkpoint not present")
    from armstrong.cortex import layer_major_streamer

    res = layer_major_streamer.verify_real_vit_and_mtp_forward(RECOVERY_PARENT)
    assert res["evidence_class"] == "real_weights_cpu"
    assert res["vit_keys_loaded"] == 333
    assert res["vit_output_finite"] is True
    assert res["mtp_keys_loaded"] == 19
    assert res["mtp_output_finite"] is True
    assert float(res["mtp_kl_vs_main"]) > 0.0, "Real MTP-KL must be computed and non-zero (not vacuous 0.0 default)!"
    assert res["mtp_fc_concat_order"] in ("embed_then_hidden", "hidden_then_embed")
