"""Wave 16B TDD suite: Two-Rung ShLoRA Recovery, FP32 GDN Cache, Tool Schema, S4 Continuity & Multi-Gen Zero-Teacher RSI."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Optional

from cryptography.hazmat.primitives.ciphers.aead import AESGCM
import pytest
import torch
from safetensors.torch import load_file, save_file

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_mod(rel_path: str, name: str):
    p = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, str(p))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_fp32_gdn_recurrent_cache_no_mid_decode_rebuild() -> None:
    """Enforce uninterrupted multi-step decode FP32 Gated DeltaNet recurrent states (no mid-decode cache rebuilds)."""
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM
    from armstrong.cortex.substrate import Fp32RecurrentDynamicCache, build_fp32_recurrent_cache

    cfg = Qwen3_5MoeTextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=8,
        num_experts_per_tok=2,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        layer_types=["linear_attention", "full_attention"],
    )
    gen = torch.Generator().manual_seed(1969)
    model = Qwen3_5MoeForCausalLM(cfg).to(dtype=torch.bfloat16).eval()

    cache = build_fp32_recurrent_cache(model)
    assert isinstance(cache, Fp32RecurrentDynamicCache)
    cache_id = id(cache)

    # Simulate a kernel passing BF16 state into update_recurrent_state: must promote & stay FP32 in-place
    bf16_dummy = torch.randn((2, 2, 8, 8), generator=gen, dtype=torch.bfloat16)
    st0 = cache.update_recurrent_state(bf16_dummy, layer_idx=0)
    assert st0.dtype == torch.float32
    ptr0 = st0.data_ptr()

    bf16_dummy2 = torch.randn((2, 2, 8, 8), generator=gen, dtype=torch.bfloat16)
    st1 = cache.update_recurrent_state(bf16_dummy2, layer_idx=0)
    assert st1.dtype == torch.float32
    assert st1.data_ptr() == ptr0

    # Real multi-step model.generate with uninterrupted FP32 recurrent cache (zero rebuilds)
    gen_cache = build_fp32_recurrent_cache(model)
    gen_cache_id = id(gen_cache)
    observed_ptrs: List[int] = []
    observed_dtypes: List[torch.dtype] = []

    orig_update = gen_cache.update_recurrent_state

    def _spy_update(recurrent_states, layer_idx, state_idx=0, **kwargs):
        out = orig_update(recurrent_states, layer_idx, state_idx=state_idx, **kwargs)
        if layer_idx == 0:
            observed_ptrs.append(out.data_ptr())
            observed_dtypes.append(out.dtype)
        return out

    gen_cache.update_recurrent_state = _spy_update  # type: ignore[method-assign]
    inp = torch.tensor([[3, 4, 5, 6], [7, 8, 9, 10]], dtype=torch.long)
    am = torch.ones_like(inp)
    with torch.no_grad():
        out = model.generate(
            input_ids=inp,
            attention_mask=am,
            past_key_values=gen_cache,
            use_cache=True,
            max_new_tokens=5,
            do_sample=False,
            pad_token_id=0,
            eos_token_id=None,
        )
    assert out.shape == (2, 9)
    assert id(gen_cache) == gen_cache_id
    assert len(observed_dtypes) >= 5
    assert all(dt == torch.float32 for dt in observed_dtypes)
    assert len(set(observed_ptrs)) == 1, f"Mid-decode GDN cache rebuild detected: {observed_ptrs}"


def test_wikitext_wrapper_stripping_and_tool_call_math_probe_canary(tmp_path: Path) -> None:
    """Raw wikitext PPL strips synthetic FINAL_ANSWER wrappers; tool_call math declares schema & passes 0.0 mute canary."""
    from armstrong.cortex.eora_compensation import build_template_disjoint_tool_call_eval
    from armstrong.integrity import verify_mute_model_canary
    from armstrong.rsi.ring0_evaluator import grade_vault_item

    s35 = _load_mod("scripts/35_phase6b_sub8b_gen0.py", "s35_w16b_t2")

    wrapped_wiki = {
        "source": "Salesforce/wikitext:train",
        "domain": "general_text",
        "raw_text": "The observatory opened in 1912 atop the ridge.",
        "prompt": "Solve the following task carefully.\n\nThe observatory opened in 1912 atop the ridge.\n\nRespond with your final answer after FINAL_ANSWER:",
        "target": "",
    }
    stripped = s35.extract_perplexity_sequence_text(wrapped_wiki)
    assert stripped == "The observatory opened in 1912 atop the ridge."
    assert "FINAL_ANSWER:" not in stripped

    wrapped_only = {
        "source": "Salesforce/wikitext:train_long",
        "domain": "long_context",
        "prompt": "Solve the following task carefully.\n\nPure passage text.\n\nRespond with your final answer after FINAL_ANSWER:",
        "target": "",
    }
    assert s35.extract_perplexity_sequence_text(wrapped_only) == "Pure passage text."

    items = build_template_disjoint_tool_call_eval(n=56, seed=2027, include_tool_schema=True)
    assert len(items) == 56
    assert all("<tool_call>" in it["prompt"] and "</tool_call>" in it["prompt"] for it in items)
    assert all("<obs>" in it["prompt"] and "FINAL_ANSWER:" in it["prompt"] for it in items)

    # Whitelisted calculator execution (zero eval())
    obs_val = s35.execute_whitelisted_tool_call('<tool_call>{"name": "calc", "expr": "(17 * 23) + 9"}</tool_call>')
    assert obs_val == "400"
    assert s35.execute_whitelisted_tool_call('<tool_call>{"name": "calc", "expr": "__import__(\'os\').system(\'id\')"}</tool_call>').startswith("ERROR:")

    # Mute-model canary must be strictly 0.0 (including <obs>target</obs> spoofing)
    canary = verify_mute_model_canary(
        lambda fn: sum(1 for it in items[:16] if grade_vault_item(it, fn(it["prompt"]))["correct"]) / 16.0
    )
    assert canary["passed"] is True
    assert canary["obs_spoof_score"] == 0.0


def test_two_rung_shlora_budget_escalation_and_script07_compatibility(tmp_path: Path) -> None:
    """Verify 40L Rung-1 & Rung-2 budgets (<8.0B, <=5.50 GB, <=1.30 GB BF16 deltas), automatic H_select escalation, base SHA invariance & scripts/07 publish checks."""
    from armstrong.cortex.shlora_recovery import (
        compute_shlora_two_rung_40l_budgets,
        partition_experts_routing_balanced,
    )
    from armstrong.cortex.sub8b_merger import verify_exported_checkpoint_physical_budget
    from armstrong.training.tree_grpo_loss import enforce_delta_only_rsi_training_guard

    budgets = compute_shlora_two_rung_40l_budgets()
    r1 = budgets["rung1"]
    r2 = budgets["rung2"]
    assert 0.10 <= r1["bf16_delta_params"] / 1e9 <= 0.14
    assert 0.34 <= r2["bf16_delta_params"] / 1e9 <= 0.40
    for r in (r1, r2):
        assert r["fits_physical_budget"] is True
        assert r["total_logical_params"] < 8_000_000_000
        assert r["total_dir_est_bytes_decimal"] <= 5_500_000_000
        assert r["bf16_delta_bytes_decimal"] <= 1_300_000_000

    # Routing-share balanced ShLoRA partitioning (8-16 experts per group on 34 surviving experts)
    shares = torch.linspace(1.0, 0.05, 34)
    g_assign = partition_experts_routing_balanced(shares, min_group_size=8, max_group_size=16)
    assert len(g_assign) == 34
    n_groups = int(g_assign.max().item()) + 1
    assert 2 <= n_groups <= 5
    for g in range(n_groups):
        cnt = int((g_assign == g).sum().item())
        assert 8 <= cnt <= 16

    # Mini-smoke build + automatic Rung-1 -> Rung-2 escalation when H_select > threshold
    s35 = _load_mod("scripts/35_phase6b_sub8b_gen0.py", "s35_w16b_t3")
    s07 = _load_mod("scripts/07_push_hf_checkpoint.py", "s07_w16b_t3")

    out_dir = tmp_path / "out"
    gen0_dir = tmp_path / "gen0"
    rc = s35.main(
        [
            "--substage",
            "build_and_verify_gen0",
            "--output-dir",
            str(out_dir),
            "--gen0-dir",
            str(gen0_dir),
            "--max-seq-len",
            "32",
            "--batch-size",
            "2",
            "--stage1b-steps",
            "2",
            "--rung2-ppl-threshold",
            "0.01",  # forces Rung-2 escalation on mini-smoke H_select
            "--mini-smoke",
        ]
    )
    assert rc == 0
    summary = json.loads((out_dir / "gen0_build_and_verify_summary.json").read_text(encoding="utf-8"))
    st1b = summary["stage1b_shlora_recovery"]
    assert st1b["rung1_executed"] is True
    assert st1b["rung2_executed"] is True
    assert st1b["base_shards_sha256_unchanged"] is True

    # Every delta tensor is BF16 and matches _DELTA_TRAINABLE_TOKENS
    delta_sd = load_file(str(gen0_dir / "model-deltas-00001-of-00001.safetensors"))
    assert len(delta_sd) > 0
    assert all(t.dtype == torch.bfloat16 for t in delta_sd.values())
    guard = enforce_delta_only_rsi_training_guard(
        trainable_param_names=list(delta_sd.keys()),
        lr=1e-5,
        max_grad_norm=0.1,
        gen0_h_select_ppl=10.0,
        current_h_select_ppl=10.1,
        approx_kl=0.01,
    )
    assert guard["non_delta_violations"] == []

    # Physical header audit + scripts/07 publish validator & health report
    audit = verify_exported_checkpoint_physical_budget(gen0_dir)
    assert audit["passed"] is True
    assert audit["deltas_separate_from_base"] is True
    assert audit["non_bf16_delta_violations"] == []

    v07 = s07.validate_checkpoint_dir(gen0_dir)
    assert v07["valid"] is True
    h07 = s07.verify_health_report_for_publish(gen0_dir)
    assert h07["healthy"] is True


def test_s4_continuity_rule_seals_vault_v2b_but_runs_stage2_rsi(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Critical 16C Continuity Rule: S4 firing seals VAULT_V2-B (PermissionError) but NEVER skips Stage 2 Air-Gapped Delta RSI."""
    s35 = _load_mod("scripts/35_phase6b_sub8b_gen0.py", "s35_w16b_t4")
    out_dir = tmp_path / "out"
    gen0_dir = tmp_path / "gen0"
    fake_parent = tmp_path / "fake_parent_72gb"
    fake_parent.mkdir()
    (fake_parent / "dummy.bin").write_bytes(b"0" * 16)

    monkeypatch.setenv("ARMSTRONG_PURE_RSI_AIRGAP", "1")
    rc = s35.main(
        [
            "--substage",
            "build_and_verify_gen0",
            "--output-dir",
            str(out_dir),
            "--gen0-dir",
            str(gen0_dir),
            "--model-dir",
            str(fake_parent),
            "--parent-htest-ppl",
            "0.01",  # guarantees S4 fires (H_test PPL > 1.5 * 0.01)
            "--max-seq-len",
            "32",
            "--batch-size",
            "2",
            "--stage1b-steps",
            "1",
            "--purge-parent-cache",
            "--run-stage2-rsi",
            "--rsi-generations",
            "2",
            "--mini-smoke",
        ]
    )
    assert rc == 0
    summary = json.loads((out_dir / "gen0_build_and_verify_summary.json").read_text(encoding="utf-8"))
    assert summary["s4_decision"]["s4_fired"] is True
    assert summary["vault_v2b_sealed_due_to_s4"] is True
    assert not fake_parent.exists()

    # VAULT_V2-B evaluation must be blocked loudly when S4 fired
    with pytest.raises(PermissionError, match="VAULT_V2-B"):
        s35.main(
            [
                "--substage",
                "eval_vault_v2b_gen0",
                "--output-dir",
                str(out_dir),
                "--gen0-dir",
                str(gen0_dir),
                "--gen0-summary-json",
                str(out_dir / "gen0_build_and_verify_summary.json"),
            ]
        )

    # Stage 2 RSI MUST still have executed despite S4 firing!
    airgap_p = out_dir / "rsi_airgap_proof.json"
    score_p = out_dir / "rsi_proof_scoreboard.json"
    assert airgap_p.is_file()
    assert score_p.is_file()
    airgap = json.loads(airgap_p.read_text(encoding="utf-8"))
    assert airgap["parent_72gb_deleted"] is True
    assert airgap["external_teacher_vram_bytes"] == 0
    assert airgap["ARMSTRONG_PURE_RSI_AIRGAP"] == "1"
    scoreboard = json.loads(score_p.read_text(encoding="utf-8"))
    assert scoreboard["base_shards_zero_bytes_changed"] is True
    assert len(scoreboard["generations"]) >= 3  # Gen-0 v2, Gen-1, Gen-2


def test_rsi_airgap_proof_and_base_shard_sha256_invariance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Air-gap proof enforces env + deleted parent + 0 external VRAM + exact post-RSI base/ghost SHA-256 invariance."""
    from armstrong.rsi.delta_self_distill import (
        verify_post_rsi_base_shard_invariance,
        write_pre_rsi_airgap_proof,
    )

    ckpt = tmp_path / "gen0"
    ckpt.mkdir()
    save_file({"base.w": torch.ones((4, 4), dtype=torch.bfloat16)}, str(ckpt / "model-base-00001-of-00001.safetensors"))
    save_file({"layer_0.full_router_weight": torch.zeros((8, 4), dtype=torch.bfloat16)}, str(ckpt / "ghost_receptors.safetensors"))
    save_file({"layers.0.shlora.gu_lora_a": torch.zeros((2, 4), dtype=torch.bfloat16)}, str(ckpt / "model-deltas-00001-of-00001.safetensors"))

    parent_dir = tmp_path / "Qwen3.6-35B-A3B"
    parent_dir.mkdir()

    # Must fail if ARMSTRONG_PURE_RSI_AIRGAP != "1"
    monkeypatch.delenv("ARMSTRONG_PURE_RSI_AIRGAP", raising=False)
    with pytest.raises(RuntimeError, match="ARMSTRONG_PURE_RSI_AIRGAP"):
        write_pre_rsi_airgap_proof(ckpt, out_path=tmp_path / "airgap.json", parent_model_dir=tmp_path / "deleted")

    # Must fail if parent_model_dir still exists
    monkeypatch.setenv("ARMSTRONG_PURE_RSI_AIRGAP", "1")
    with pytest.raises(RuntimeError, match="parent"):
        write_pre_rsi_airgap_proof(ckpt, out_path=tmp_path / "airgap.json", parent_model_dir=parent_dir)

    shutil.rmtree(parent_dir)
    proof = write_pre_rsi_airgap_proof(ckpt, out_path=tmp_path / "airgap.json", parent_model_dir=parent_dir)
    assert proof["parent_72gb_deleted"] is True
    assert proof["external_teacher_vram_bytes"] == 0
    assert proof["ARMSTRONG_PURE_RSI_AIRGAP"] == "1"
    assert "model-base-00001-of-00001.safetensors" in proof["pre_rsi_shard_sha256"]
    assert "ghost_receptors.safetensors" in proof["pre_rsi_shard_sha256"]

    # Mutating delta shard is allowed; base/ghost untouched -> PASS
    save_file({"layers.0.shlora.gu_lora_a": torch.ones((2, 4), dtype=torch.bfloat16)}, str(ckpt / "model-deltas-00001-of-00001.safetensors"))
    post = verify_post_rsi_base_shard_invariance(ckpt, proof["pre_rsi_shard_sha256"])
    assert post["zero_bytes_changed"] is True

    # Mutating 1 byte of base shard MUST fail loudly!
    base_p = ckpt / "model-base-00001-of-00001.safetensors"
    raw = bytearray(base_p.read_bytes())
    raw[-1] ^= 0x01
    base_p.write_bytes(bytes(raw))
    with pytest.raises(RuntimeError, match="SHA-256"):
        verify_post_rsi_base_shard_invariance(ckpt, proof["pre_rsi_shard_sha256"])


def test_rosd_bwrap_execution_obs_zero_grad_and_prefix_mask() -> None:
    """ROSD executes code inside bwrap (zero reference labels), masks pre-error prefixes & <obs> spans (obs_max_abs_grad == 0.0)."""
    from armstrong.rsi.delta_self_distill import (
        compute_convex_forward_kl_loss,
        verify_code_rollout_in_bwrap,
    )

    ok_res = verify_code_rollout_in_bwrap("def add(a, b):\n    return a + b\nassert add(2, 3) == 5\n")
    assert ok_res["passed"] is True
    bad_res = verify_code_rollout_in_bwrap("def add(a, b):\n    return a - b\nassert add(2, 3) == 5\n")
    assert bad_res["passed"] is False
    assert "AssertionError" in bad_res["obs_text"] or bad_res["returncode"] != 0

    # Loss masking: pre-error prefix (0..2) masked 0, <obs> tokens (3..5) masked 0 with NaN/inf poisoned logits, post-error (6..9) active!
    bsz, seq_len, vocab = 1, 10, 16
    student_logits = torch.randn((bsz, seq_len, vocab), dtype=torch.float32, requires_grad=True)
    # Poison <obs> span logits with extreme values to verify sanitize-before-log_softmax zero-grad!
    with torch.no_grad():
        student_logits[:, 3:6, :] = float("nan")
    teacher_logits = torch.randn((bsz, seq_len, vocab), dtype=torch.float32)
    ref_logits = torch.randn((bsz, seq_len, vocab), dtype=torch.float32)

    obs_mask = torch.tensor([[1, 1, 1, 0, 0, 0, 1, 1, 1, 1]], dtype=torch.long)
    prefix_active_mask = torch.tensor([[0, 0, 0, 0, 0, 0, 1, 1, 1, 1]], dtype=torch.long)
    sign_mask = torch.tensor([[0, 0, 0, 0, 0, 0, 1, 1, -1, 1]], dtype=torch.long)

    loss, metrics = compute_convex_forward_kl_loss(
        student_logits=student_logits,
        teacher_logits=teacher_logits,
        ref_logits=ref_logits,
        obs_token_mask=obs_mask,
        active_token_mask=prefix_active_mask,
        sign_mask=sign_mask,
        w_pos=1.0,
        w_neg=0.25,
        kl_beta=0.1,
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert student_logits.grad is not None
    assert torch.isfinite(student_logits.grad).all()
    obs_max_grad = float(student_logits.grad[:, 3:6, :].abs().max().item())
    pre_err_max_grad = float(student_logits.grad[:, 0:3, :].abs().max().item())
    post_err_max_grad = float(student_logits.grad[:, 6:10, :].abs().max().item())
    assert obs_max_grad == 0.0
    assert pre_err_max_grad == 0.0
    assert post_err_max_grad > 0.0
    assert metrics["obs_max_abs_grad_checked"] is True


def test_multi_gen_uopsd_convex_kl_disk_rollback_and_paired_mcnemar(tmp_path: Path) -> None:
    """Verify U-OPSD consensus, strictly convex KL w_+ > w_- > 0, >5% PPL on-disk rollback, and paired McNemar promotion."""
    from armstrong.rsi.delta_self_distill import (
        compute_convex_forward_kl_loss,
        compute_paired_mcnemar,
        enforce_disk_rollback_if_degraded,
        select_uopsd_consensus_pair,
    )

    # 1. U-OPSD (G=6, tau>=0.5, prefers shorter non-truncated winner, masks shared agreeing prefix)
    rollouts = [
        {"text": "Step 1: 6*7=42.\nFINAL_ANSWER: 42", "truncated": False, "token_ids": [10, 11, 12, 13]},
        {"text": "Longer trace: 6 times 7 equals 42.\nFINAL_ANSWER: 42", "truncated": False, "token_ids": [10, 11, 99, 98, 97, 13]},
        {"text": "6*7 = 42\nFINAL_ANSWER: 42", "truncated": True, "token_ids": [10, 11, 12]},
        {"text": "Step 1: 6*7=43.\nFINAL_ANSWER: 43", "truncated": False, "token_ids": [10, 11, 20, 21]},
        {"text": "Wrong 41.\nFINAL_ANSWER: 41", "truncated": False, "token_ids": [10, 30, 31]},
        {"text": "Step 1: 6*7=42\nFINAL_ANSWER: 42", "truncated": False, "token_ids": [10, 11, 12, 14, 15]},
    ]
    pair = select_uopsd_consensus_pair(rollouts, min_consensus=0.5)
    assert pair is not None
    assert pair["consensus_answer"] == "42"
    assert pair["consensus_fraction"] >= 0.5
    assert pair["winner"]["text"] == "Step 1: 6*7=42.\nFINAL_ANSWER: 42"  # shortest non-truncated!
    assert pair["disagreeing_start_idx"] == 2  # tokens 0,1 ([10, 11]) agreed and must be masked out!

    # 2. Strictly convex unclipped forward KL requires w_pos > w_neg > 0 and monotone non-decreasing slope at high divergence
    with pytest.raises(ValueError):
        compute_convex_forward_kl_loss(
            student_logits=torch.zeros((1, 2, 4), requires_grad=True),
            teacher_logits=torch.zeros((1, 2, 4)),
            ref_logits=torch.zeros((1, 2, 4)),
            obs_token_mask=torch.ones((1, 2), dtype=torch.long),
            w_pos=0.25,
            w_neg=0.5,
        )
    slopes = []
    for gap in (12.0, 25.0, 50.0):
        sl = torch.tensor([[[-gap, 0.0, 0.0, 0.0]]], dtype=torch.float32, requires_grad=True)
        tl = torch.tensor([[[5.0, 0.0, 0.0, 0.0]]], dtype=torch.float32)
        rl = torch.tensor([[[5.0, 0.0, 0.0, 0.0]]], dtype=torch.float32)
        l_val, _ = compute_convex_forward_kl_loss(
            student_logits=sl,
            teacher_logits=tl,
            ref_logits=rl,
            obs_token_mask=torch.ones((1, 1), dtype=torch.long),
            w_pos=1.0,
            w_neg=0.25,
            kl_beta=0.1,
        )
        assert torch.isfinite(l_val)
        l_val.backward()
        g_norm = float(sl.grad.abs().sum().item())
        assert math.isfinite(g_norm) and g_norm > 1e-3
        slopes.append(g_norm)
    assert slopes[1] >= slopes[0] - 1e-4 and slopes[2] >= slopes[1] - 1e-4

    # 3. >5% H_select PPL degradation MUST restore incumbent delta shard bytes on disk!
    inc_p = tmp_path / "inc_deltas.safetensors"
    cand_p = tmp_path / "cand_deltas.safetensors"
    save_file({"layers.0.shlora.gu_lora_a": torch.zeros((2, 4), dtype=torch.bfloat16)}, str(inc_p))
    save_file({"layers.0.shlora.gu_lora_a": torch.full((2, 4), 7.0, dtype=torch.bfloat16)}, str(cand_p))
    inc_sha = hashlib.sha256(inc_p.read_bytes()).hexdigest()
    assert hashlib.sha256(cand_p.read_bytes()).hexdigest() != inc_sha

    rb = enforce_disk_rollback_if_degraded(
        candidate_delta_path=cand_p,
        incumbent_delta_path=inc_p,
        gen0_h_select_ppl=18.0,
        candidate_h_select_ppl=19.2,  # +6.67% > 5%!
        approx_kl=0.01,
    )
    assert rb["rolled_back_on_disk"] is True
    assert hashlib.sha256(cand_p.read_bytes()).hexdigest() == inc_sha

    # 4. Paired McNemar (n01 > n10 required to promote)
    mc_win = compute_paired_mcnemar([False, False, True, False, True], [True, True, True, False, True])
    assert mc_win["n01"] == 2 and mc_win["n10"] == 0 and mc_win["promote"] is True
    mc_tie = compute_paired_mcnemar([True, False, True, False], [False, True, True, False])
    assert mc_tie["n01"] == 1 and mc_tie["n10"] == 1 and mc_tie["promote"] is False


def test_scripts20_to_scripts35_stub_pod_e2e_v112b(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Stub-pod E2E test of scripts/20 -> scripts/35 --mini-smoke with throwaway vault & SHA-256 verified downloads."""
    s20 = _load_mod("scripts/20_runpod_v080_edge_cloud_driver.py", "s20_w16b_e2e")

    vdir = tmp_path / "throwaway_vault"
    vdir.mkdir()
    key = os.urandom(32)
    key_file = tmp_path / "throwaway_key"
    key_file.write_text(key.hex() + "\n", encoding="utf-8")
    enc_a = vdir / "vault_v2_a.enc"
    nonce = os.urandom(12)
    enc_a.write_bytes(nonce + AESGCM(key).encrypt(nonce, b'{"item_id":"a1","domain":"math","prompt":"1+1?","target":"2"}\n', b"VAULT_V2-A"))
    salt = "stub_w16b_salt"
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "salt": salt,
                "partitions": {
                    "VAULT_V2-A": {"filename": "vault_v2_a.enc", "salted_sha256": hashlib.sha256(salt.encode() + enc_a.read_bytes()).hexdigest()}
                },
            }
        ),
        encoding="utf-8",
    )
    data_dir = tmp_path / "clean_v110"
    data_dir.mkdir()
    (data_dir / "wake.jsonl").write_text(json.dumps({"orig_id": "w1", "domain": "math", "raw_text": "2+2?", "prompt": "2+2?", "target": "4"}) + "\n", encoding="utf-8")

    pod_root = tmp_path / "stub_pod"
    pod_root.mkdir()
    local_out = tmp_path / "local_out"
    local_out.mkdir()
    deleted_pods: List[str] = []
    active_pods: List[Dict[str, str]] = []

    def _stub_subprocess_run(cmd: List[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[0] == "git":
            return subprocess.run(cmd, **kwargs)
        if cmd[0] == "scp":
            src, dst = cmd[-2], cmd[-1]
            if ":" in dst and not dst.startswith("/"):
                rem = Path(dst.split(":", 1)[1])
                rem.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, rem)
            elif ":" in src and not src.startswith("/"):
                rem = Path(src.split(":", 1)[1])
                Path(dst).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(rem, dst)
            else:
                shutil.copy2(src, dst)
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd[0] == "ssh":
            env = dict(os.environ)
            env["ARMSTRONG_PURE_RSI_AIRGAP"] = "1"
            return subprocess.run(["bash", "-lc", cmd[-1]], input=kwargs.get("input"), capture_output=True, text=True, timeout=kwargs.get("timeout", 180), env=env)
        return subprocess.run(cmd, **kwargs)

    def _stub_runpod_cli(args: List[str], env: Optional[Dict[str, str]] = None) -> subprocess.CompletedProcess[str]:
        if args[:2] == ["pod", "list"]:
            return subprocess.CompletedProcess(args, 0, stdout=json.dumps(active_pods), stderr="")
        if args[:2] == ["gpu", "list"]:
            return subprocess.CompletedProcess(args, 0, stdout=json.dumps([{"gpuId": "NVIDIA A100-SXM4-80GB", "available": True, "secureCloud": True, "stockStatus": "High", "securePricePerHr": 2.19}]), stderr="")
        if args[:2] == ["pod", "create"]:
            active_pods.append({"id": "stubpod_w16b"})
            return subprocess.CompletedProcess(args, 0, stdout=json.dumps({"id": "stubpod_w16b"}), stderr="")
        if args[:2] == ["ssh", "info"]:
            return subprocess.CompletedProcess(args, 0, stdout=json.dumps({"ip": "127.0.0.1", "port": 22, "user": "root"}), stderr="")
        if args[:2] == ["pod", "delete"]:
            deleted_pods.append(args[2])
            active_pods.clear()
            return subprocess.CompletedProcess(args, 0, stdout="{}", stderr="")
        raise AssertionError(f"Unexpected args: {args}")

    rem_repo = str(pod_root / "workspace/armstrong")
    rem_out = str(pod_root / "workspace/out/build_and_verify_gen0")
    rem_gen0 = str(pod_root / "workspace/gen0_sub8b")
    rem_vdir = str(pod_root / "vault")
    rem_tok = str(pod_root / "cfg/hf_token")
    rem_vkey = str(pod_root / "cfg/vault_v2_key")
    rem_nvme = str(pod_root / "nvme_cache")

    remote_script = s20.build_remote_execution_script(
        runner_script="scripts/35_phase6b_sub8b_gen0.py",
        substage="build_and_verify_gen0",
        extra_substage_args=("--gen0-dir", rem_gen0, "--max-seq-len", "32", "--batch-size", "2", "--stage1b-steps", "1", "--run-stage2-rsi", "--rsi-generations", "2", "--mini-smoke"),
        vault_partition="A",
        remote_python=sys.executable,
        remote_repo_dir=rem_repo,
        remote_output_dir=rem_out,
        remote_vault_dir=rem_vdir,
        remote_vault_key_file=rem_vkey,
        remote_vault_manifest=str(manifest),
        remote_token_file=rem_tok,
        nvme_cache_dir=rem_nvme,
        min_throughput_mb_s=0.0,
        require_cuda=False,
    )
    # If working tree has uncommitted edits (pre-commit TDD), stage them in a temp clone so git bundle HEAD matches working tree.
    bundle_repo_root = REPO_ROOT
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "scripts/", "src/"], cwd=REPO_ROOT, capture_output=True, text=True, check=False).stdout.strip()
    if dirty:
        tmp_repo = tmp_path / "working_tree_repo"
        subprocess.run(["git", "clone", "--quiet", str(REPO_ROOT), str(tmp_repo)], check=True)
        for rel in ("scripts/34_run_phase6_audit_pod.py", "scripts/35_phase6b_sub8b_gen0.py", "src/armstrong/cortex/substrate.py", "src/armstrong/cortex/eora_compensation.py", "src/armstrong/cortex/shlora_recovery.py", "src/armstrong/cortex/sub8b_merger.py", "src/armstrong/rsi/delta_self_distill.py", "src/armstrong/training/tree_grpo_loss.py"):
            src_f = REPO_ROOT / rel
            if src_f.is_file():
                dst_f = tmp_repo / rel
                dst_f.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_f, dst_f)
        subprocess.run(["git", "-C", str(tmp_repo), "add", "-A"], check=True)
        subprocess.run(["git", "-C", str(tmp_repo), "-c", "user.email=test@armstrong.local", "-c", "user.name=ArmstrongTest", "commit", "-q", "-m", "pre-commit working tree"], check=True)
        bundle_repo_root = tmp_repo

    runner = s20.build_live_ssh_remote_runner(
        runpod_cli=_stub_runpod_cli,
        sub_env={"RUNPOD_API_KEY": "rpa_stub_test_00000000000000000000", "HF_TOKEN": "hf_stub_test_00000000000000000000"},
        hf_token="hf_stub_test_00000000000000000000",
        local_output_dir=local_out,
        max_runtime_sec=180,
        vault_partition="A",
        clean_data_dir=data_dir,
        vault_dir=vdir,
        vault_key_file=key_file,
        vault_manifest_path=manifest,
        remote_repo_dir=rem_repo,
        remote_output_dir=rem_out,
        remote_vault_dir=rem_vdir,
        remote_token_file=rem_tok,
        remote_vault_key_file=rem_vkey,
        ssh_ready_timeout_sec=15,
        ssh_poll_interval_sec=0.05,
        subprocess_run=_stub_subprocess_run,
        repo_root=bundle_repo_root,
    )
    rep = s20.run_cloud_driver(
        runner_script="scripts/35_phase6b_sub8b_gen0.py",
        substage="build_and_verify_gen0",
        extra_substage_args=("--mini-smoke",),
        vault_partition="A",
        clean_data_dir=data_dir,
        vault_dir=vdir,
        vault_key_file=key_file,
        vault_manifest_path=manifest,
        output_dir=local_out,
        dry_run=False,
        runpod_cli=_stub_runpod_cli,
        remote_runner=lambda pod_id, _default_script: runner(pod_id, remote_script),
        env={"RUNPOD_API_KEY": "rpa_stub_test_00000000000000000000", "HF_TOKEN": "hf_stub_test_00000000000000000000"},
    )
    assert rep["status"] == "COMPLETED"
    assert rep["pod_deleted"] is True
    assert deleted_pods == ["stubpod_w16b"]
    dl_files = {f["filename"] for f in rep["remote_result"]["download"]["verified_files"]}
    assert "gen0_build_and_verify_summary.json" in dl_files
    assert "rsi_airgap_proof.json" in dl_files
    assert "rsi_proof_scoreboard.json" in dl_files


def test_bwrap_unavailable_graceful_and_vault_v2b_deferred_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure missing bwrap never crashes RSI (no unsandboxed fallback) and deferred VAULT_V2-B RSA+AES round-trips cleanly."""
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from armstrong.rsi.delta_self_distill import verify_code_rollout_in_bwrap

    monkeypatch.setattr(shutil, "which", lambda _cmd: None)
    r_nb = verify_code_rollout_in_bwrap("print(1)\n")
    assert r_nb["passed"] is False and r_nb["status"] == "BWRAP_UNAVAILABLE"

    s35 = _load_mod("scripts/35_phase6b_sub8b_gen0.py", "s35_w16c_def")
    vdir = tmp_path / "vault"
    vdir.mkdir()
    key = os.urandom(32)
    kf = tmp_path / "vk"
    kf.write_text(key.hex() + "\n", encoding="utf-8")
    nonce = os.urandom(12)
    item = {"item_id": "vb_t1", "domain": "math", "prompt": "What is 6*7?", "target": "42"}
    (vdir / "vault_v2_b.enc").write_bytes(nonce + AESGCM(key).encrypt(nonce, (json.dumps(item) + "\n").encode("utf-8"), b"VAULT_V2-B"))

    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    priv_p = tmp_path / "priv.pem"
    pub_p = tmp_path / "pub.pem"
    priv_p.write_bytes(priv.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    pub_p.write_bytes(priv.public_key().public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo))

    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    save_file({"w": torch.zeros((2, 2), dtype=torch.bfloat16)}, str(ckpt / "model-base-00001-of-00001.safetensors"))

    class _FakeSolver:
        batch_size = 2
        total_emitted = 5
        total_gen_sec = 0.5
        def solve_batch(self, items):
            return [{"decoded_text": "FINAL_ANSWER: 42", "generated_ids": [1, 2], "truncated": False} for _ in items]

    orig_root = s35._REPO_ROOT
    fake_root = tmp_path / "repo"
    (fake_root / "artifacts/provenance").mkdir(parents=True)
    shutil.copy2(pub_p, fake_root / "artifacts/provenance/vault_v2_transcript_pubkey.pem")
    monkeypatch.setattr(s35, "_REPO_ROOT", fake_root)
    try:
        meta = s35._generate_vault_v2b_deferred_encrypted(
            solver=_FakeSolver(), arm="gen0_sub8b", checkpoint_dir=ckpt, mask_path=None,
            vault_dir=vdir, vault_key_file=kf, actual_params=7_134_800_000, max_new_tokens=64, out_dir=tmp_path / "out",
        )
    finally:
        monkeypatch.setattr(s35, "_REPO_ROOT", orig_root)
    assert meta["status"] == "GENERATED_DEFERRED_GRADING"
    scored = s35.run_score_vault_v2b_encrypted(
        s35.parse_args([
            "--substage", "score_vault_v2b_encrypted", "--output-dir", str(tmp_path / "scored"),
            "--vault-dir", str(vdir), "--vault-key-file", str(kf),
            "--deferred-meta-json", str(tmp_path / "out/vault_v2b_gen0_sub8b_deferred_meta.json"),
            "--encrypted-transcript-path", meta["encrypted_transcript_path"],
            "--transcript-privkey-file", str(priv_p),
        ])
    )
    assert scored["correct"] == 1 and scored["sample_size_n"] == 1 and scored["accuracy"] == 1.0
    assert (vdir / "usage_log.jsonl").is_file()


def test_ridge_singleton_index_order_guard() -> None:
    """Prevent CUDA index-out-of-bounds from swapping (tok_m, pos_m) in torch.where(ti_sub == e_loc)."""
    src = (REPO_ROOT / "scripts/35_phase6b_sub8b_gen0.py").read_text(encoding="utf-8")
    assert "tok_m, pos_m = torch.where(ti_sub == e_loc)" in src
    assert "pos_m, tok_m = torch.where(ti_sub == e_loc)" not in src


def test_cold_reload_visual_device_and_no_bwrap_select_filter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent CPU/CUDA model.generate device mismatch and non-bwrap code-item grader crashes."""
    s35 = _load_mod("scripts/35_phase6b_sub8b_gen0.py", "s35_w16c_dev")
    src = (REPO_ROOT / "scripts/35_phase6b_sub8b_gen0.py").read_text(encoding="utf-8")
    assert 'model.model.visual.to(device=device, dtype=dtype)' in src
    assert 'model.model.visual.to(device="cpu", dtype=dtype)' not in src
    assert "vis.to(device=orig_vis_dev)" in src

    data_dir = tmp_path / "data/clean_v110"
    data_dir.mkdir(parents=True)
    sel_rows = [{"item_id": f"sel_{i}", "domain": "code" if i < 13 else "math", "prompt": "p", "target": "1"} for i in range(220)]
    scr_rows = [{"item_id": f"scr_{i}", "domain": "code" if i < 3 else "fact", "prompt": "p", "target": "a"} for i in range(40)]
    (data_dir / "select_2028.jsonl").write_text("\n".join(json.dumps(r) for r in sel_rows) + "\n", encoding="utf-8")
    (data_dir / "screen_2027.jsonl").write_text("\n".join(json.dumps(r) for r in scr_rows) + "\n", encoding="utf-8")
    s34_mod = s35._s34()
    monkeypatch.setattr(s35, "_s34", lambda: s34_mod)
    monkeypatch.setattr(s35, "_REPO_ROOT", tmp_path)

    monkeypatch.setattr(s35, "_bwrap_functional", lambda: True)
    full_256 = s35._load_disjoint_select_256(False)
    assert len(full_256) == 256
    assert sum(1 for r in full_256 if str(r.get("domain", "")).lower() == "code") == 16

    monkeypatch.setattr(s35, "_bwrap_functional", lambda: False)
    nc_240 = s35._load_disjoint_select_256(False)
    assert len(nc_240) == 240
    assert all(str(r.get("domain", "")).lower() != "code" for r in nc_240)

    rsi_src = (REPO_ROOT / "src/armstrong/rsi/delta_self_distill.py").read_text(encoding="utf-8")
    assert 'verify_code_rollout_in_bwrap("pass\\n", timeout_sec=5.0)["passed"]' in rsi_src
    assert len(rsi_src.splitlines()) < 450

