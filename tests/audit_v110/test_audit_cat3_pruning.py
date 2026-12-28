"""Behavioral regression tests — Category 3 (Pruning Method, 3.2-3.8)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
RECOVERY_PARENT = Path.home() / "armstrong_recovery/models/Qwen3.6-35B-A3B"
SCRIPT_02 = REPO_ROOT / "scripts/02_run_chap_profiler.py"
SCRIPT_33 = REPO_ROOT / "scripts/33_run_real_layer_major_hselect_audit.py"


def _load_mod(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_issue_3_2_reap_85_38_75_default_and_scripts02_reads_chap1969(tmp_path: Path) -> None:
    """3.2: Non-contrastive REAP + 85/38/75 is the real default; contrastive CHAP requires explicit opt-in; scripts/02 reads chap_1969.jsonl prompt field."""
    from armstrong.config import ArmstrongConfig, ChapSurgeryConfig, SubstrateConfig
    from armstrong.cortex import chap_surgery

    cfg = ArmstrongConfig()
    assert cfg.chap.use_contrastive_chap is False
    assert abs(cfg.chap.sensory_retention - 0.85) < 1e-6
    assert abs(cfg.chap.associative_retention - 0.38) < 1e-6
    assert abs(cfg.chap.prefrontal_retention - 0.75) < 1e-6

    for yname in ("armstrong_5090.yaml", "cloud_rent_h100.yaml"):
        yc = ArmstrongConfig.from_yaml(REPO_ROOT / "configs" / yname)
        assert yc.chap.use_contrastive_chap is False
        assert abs(yc.chap.sensory_retention - 0.85) < 1e-6
        assert abs(yc.chap.associative_retention - 0.38) < 1e-6
        assert abs(yc.chap.prefrontal_retention - 0.75) < 1e-6

    # Verify scripts/02 reads chap_1969.jsonl and its 'prompt' field
    s02 = _load_mod(SCRIPT_02, "armstrong_s02_t32")
    chap_file = tmp_path / "chap_1969.jsonl"
    chap_file.write_text(
        "\n".join(
            [
                json.dumps({"item_id": "1", "domain": "math", "prompt": "Solve 3x = 9"}),
                json.dumps({"item_id": "2", "domain": "fact", "prompt": "Capital of Japan?"}),
                json.dumps({"item_id": "3", "domain": "code", "prompt": "Write def f(x): return x"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    rows = s02.read_jsonl(chap_file)
    assert len(rows) == 3 and rows[0]["prompt"] == "Solve 3x = 9"

    class _DummyTok:
        def __call__(self, texts, **kwargs):
            return {
                "input_ids": torch.ones((len(texts), 8), dtype=torch.long),
                "attention_mask": torch.ones((len(texts), 8), dtype=torch.long),
            }

    id_batches, mask_batches = s02.load_chap_prompt_batches(rows, _DummyTok(), batch_size=2, max_len=16)
    assert len(id_batches) == 2 and len(mask_batches) == 2

    # Conditional vs total expectation averaging modes must differ when hit_counts != total_tokens
    sub_cfg = SubstrateConfig(num_hidden_layers=4, hidden_size=16, num_experts=8, num_experts_per_tok=2, moe_intermediate_size=8, vocab_size=64)
    prof = chap_surgery.ChapSaliencyProfiler(sub_cfg, ChapSurgeryConfig())
    prof.counts["reason"] = 100.0
    prof.sal_reason.fill_(10.0)
    prof.hit_counts["reason"].fill_(5.0)
    prof.hit_counts["reason"][0, 0] = 50.0
    cond = prof.compute_saliency_tables(averaging_mode="active_token_conditional")["reason"]
    tot = prof.compute_saliency_tables(averaging_mode="total_token_expectation")["reason"]
    assert not torch.allclose(cond, tot)

    # Global/singleton-preserving REAP ranking keeps >=1 expert/layer and exact target count
    scores = torch.arange(32, dtype=torch.float32).view(4, 8)
    mask = chap_surgery.build_reap_global_singleton_mask(reap_scores=scores, target_total_experts=10, model_id="test-reap")
    assert sum(len(s.active_experts) for s in mask.layers.values()) == 10
    assert all(len(s.active_experts) >= 1 for s in mask.layers.values())


def test_issue_3_6_item_level_bootstrap_and_s33_protects_locked_provenance() -> None:
    """3.6: Item-level resampling bootstrap Jaccard works at n>=200 resamples and scripts/33 refuses to overwrite artifacts/provenance."""
    from armstrong.cortex import chap_surgery

    per_item_scores = torch.randn(24, 4, 8)
    stab = chap_surgery.compute_bootstrap_mask_jaccard(
        per_item_scores,
        target_total_experts=16,
        seeds=tuple(range(200)),
    )
    assert stab["num_seeds"] == 200
    assert 0.0 <= float(stab["mean_pairwise_jaccard"]) <= 1.0

    import subprocess
    proc = subprocess.run(
        [sys.executable, str(SCRIPT_33), "--out-dir", str(REPO_ROOT / "artifacts/provenance")],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0, "scripts/33 must refuse to write into locked artifacts/provenance"

    lock = json.loads((REPO_ROOT / "artifacts/provenance/phase6a_mask_lock.json").read_text(encoding="utf-8"))
    assert lock.get("evidence_class") == "real_weights_cpu"
    assert lock.get("selection_split") == "h_select"
    assert len(str(lock.get("winning_mask_sha256", ""))) == 64


@pytest.mark.real_weights
def test_issue_3_8_real_vit_images_and_real_hidden_mtp() -> None:
    """3.8: Real 0.447B ViT runs deterministic real RGB images (output depends on image); MTP requires real 40-layer hidden states."""
    if not RECOVERY_PARENT.is_dir():
        pytest.skip("Local ~/armstrong_recovery/models/Qwen3.6-35B-A3B checkpoint not present")
    from armstrong.cortex import layer_major_streamer

    res = layer_major_streamer.verify_real_vit_and_mtp_forward(RECOVERY_PARENT)
    assert res["evidence_class"] == "real_weights_cpu"
    vit = res["vit"]
    assert vit["vit_keys_loaded"] == 333
    assert vit["vit_output_finite"] is True
    assert vit["input_kind"] == "real_rendered_rgb_images_not_random_noise"
    assert vit["output_depends_on_image"] is True
    assert float(vit["repeatability_max_abs_diff"]) < 1e-4
    assert min(float(v) for v in vit["pairwise_l2_distance"].values()) > 1.0
    mtp = res["mtp"]
    assert mtp["mtp_keys_loaded"] == 19
    assert mtp["by_arm"] == {}, "MTP must not run on synthetic/random hidden states when arm_post_norm_hidden is omitted"

    # Also verify real 40-layer post-norm hidden-state MTP measurements on parent and winner in tracked Step 4 provenance
    step4_path = REPO_ROOT / "artifacts/provenance/step4_exploratory_pruning_v111_summary.json"
    assert step4_path.is_file()
    step4 = json.loads(step4_path.read_text(encoding="utf-8"))
    by_arm = step4["real_vit_and_mtp_3_8"]["mtp"]["by_arm"]
    for arm in ("parent_35p95b", "locked_winner_85_38_75_6092"):
        assert by_arm[arm]["used_real_40l_post_norm_hidden_states"] is True
        assert by_arm[arm]["mtp_output_finite"] is True
        assert float(by_arm[arm]["mean_kl_vs_main_next_token"]) > 0.0
