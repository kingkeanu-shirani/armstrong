"""Mutation-sensitive unit tests for Wave 19A (step-0 joint recovery, decision-entry top-K KL,
OG-OPSD outcome-switched FKL/RKL, Agentic-OPD temporal snapshots, Open-Book dual-backup, and 24/7 daemons)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(rel_path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, str(_REPO_ROOT / rel_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_step0_joint_recovery_primitives_and_budget() -> None:
    from armstrong.cortex.shlora_recovery import (
        QuiltMlpOverlay,
        RmsNormDeltaOverlay,
        RouterGateLoRAOverlay,
        ShLoRAExpertsOverlay,
        apply_prop2_shrinkage_to_shlora_deltas,
        compute_q35_sub8b_exact_budget,
        fit_ridge_router_warmstart_delta,
        init_shlora_delta_bank,
    )

    gen = torch.Generator().manual_seed(1969)
    # 1. Closed-form ridge router warm-start strictly lowers KL vs mismatched base gate
    x = torch.randn((48, 16), generator=gen)
    w_full = torch.randn((12, 16), generator=gen)
    surv = [0, 2, 4, 5, 7, 9]
    w_perturbed = w_full[surv] + 0.5 * torch.randn((len(surv), 16), generator=gen)
    d_rt, stats = fit_ridge_router_warmstart_delta(
        x_in=x, full_gate_w=w_full, surviving_ids=surv, base_gate_w=w_perturbed, ridge_lambda=1e-2
    )
    assert d_rt.shape == (len(surv), 16) and d_rt.dtype == torch.bfloat16
    assert stats["kl_after"] < stats["kl_before"]

    # 2. Step-0 joint delta bank includes router row-KD, RMSNorm, rank-4 tilted novice & mixer LoRA
    g_assign = {0: torch.tensor([0, 0, 1, 1]), 1: torch.tensor([0, 0, 1, 1])}
    delta_sd = init_shlora_delta_bank(
        num_layers=2,
        layer_expert_counts={0: 4, 1: 4},
        layer_group_assignments=g_assign,
        hidden_size=16,
        moe_intermediate=8,
        shared_intermediate=8,
        shlora_rank=4,
        mixer_specs={"layers.0.self_attn.q_proj": (16, 16)},
        mixer_rank=2,
        joint_step0=True,
        rmsnorm_specs={"layers.0.input_layernorm": 16},
        quilt_layer_ids=[1],
        tilted_rank=4,
    )
    assert "layers.0.router.row_kd_delta_a" in delta_sd
    assert "rmsnorm.layers.0.input_layernorm.delta_a" in delta_sd
    assert "layers.1.quilt_tilted.lora_a" in delta_sd and delta_sd["layers.1.quilt_tilted.lora_a"].shape == (16, 4)
    assert "mixer.layers.0.self_attn.q_proj.lora_a" in delta_sd
    # Every key matches delta-only RSI allowlist tokens
    for k in delta_sd:
        assert any(tok in k.lower() for tok in ("delta_a", "delta_b", "lora_a", "lora_b")), f"Disallowed key {k}"

    # 3. 40L physical budget for joint r_sh=128 + r_se=128 + r_rt=64 + r_mx=128 + row-KD + RMSNorm + tilted-4 fits strictly <8B & <=5.50GB
    tot_deltas = (
        40 * 5 * ((2 * 512 + 2048) + (2048 + 512)) * 128
        + 40 * 3 * (2048 + 512) * 128
        + 40 * (2048 + 31) * 64
        + 1240 * 2048
        + 40 * 2 * 2048
        + 16 * 2 * 4 * 2048
        + (30 * ((2048 + 8192) + (4096 + 2048)) + 10 * ((2048 + 4096) + 2 * (2048 + 512) + (4096 + 2048))) * 128
    )
    bud = compute_q35_sub8b_exact_budget(total_bases=1240, bf16_delta_params=tot_deltas, mtp_retained_experts=64, visual_bits=4)
    assert bud["fits_physical_budget"] is True and bud["bf16_delta_bytes_decimal"] < 1_100_000_000

    # 4. RmsNormDeltaOverlay & QuiltMlpOverlay tilted-novice gradient flow
    class _Norm(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(16))
        def forward(self, z):
            return z * self.weight
    nd = nn.Parameter(torch.full((16,), 0.25))
    rn = RmsNormDeltaOverlay(_Norm(), nd)
    assert torch.allclose(rn(torch.ones(2, 16)), torch.full((2, 16), 1.25))

    # 5. ShLoRAExpertsOverlay group-batched count tracking & Prop-2 shrinkage
    class _BaseExp(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_experts = 4
            self.gate_up_proj = nn.Parameter(torch.randn(4, 16, 16, generator=gen) * 0.1)
            self.down_proj = nn.Parameter(torch.randn(4, 16, 8, generator=gen) * 0.1)
        def forward(self, hs, idx, w):
            return torch.zeros_like(hs)
    gu_a = nn.Parameter(torch.randn(2, 16, 4, generator=gen) * 0.1)
    gu_b = nn.Parameter(torch.randn(2, 4, 16, generator=gen) * 0.1)
    dn_a = nn.Parameter(torch.randn(2, 16, 4, generator=gen) * 0.1)
    dn_b = nn.Parameter(torch.randn(2, 4, 8, generator=gen) * 0.1)
    ov = ShLoRAExpertsOverlay(_BaseExp(), torch.tensor([0, 0, 1, 1]), gu_a, gu_b, dn_a, dn_b)
    ov.train()
    hs_in = torch.randn(6, 16, generator=gen)
    idx_in = torch.tensor([[0, 1], [0, 1], [0, 1], [0, 1], [2, 3], [0, 1]])
    w_in = torch.full((6, 2), 0.5)
    out = ov(hs_in, idx_in, w_in)
    assert out.shape == (6, 16) and float(ov.group_token_counts[0].item()) > float(ov.group_token_counts[1].item())
    n0_before = float(gu_a[0].norm().item())
    n1_before = float(gu_a[1].norm().item())
    shr = apply_prop2_shrinkage_to_shlora_deltas({"layers.0.shlora.gu_lora_a": gu_a, "layers.0.shlora.dn_lora_a": dn_a}, {0: [320.0, 0.0]}, kappa=32.0)
    assert shr["0"][0] > 0.9 and shr["0"][1] == 0.0
    assert float(gu_a[1].abs().max().item()) == 0.0 and float(gu_a[0].norm().item()) < n0_before
    assert n1_before > 0.0

    # 6. RouterGateLoRAOverlay row_kd_delta_a contributes directly inside QuiltMlpOverlay
    class _BaseGate(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(2, 16))
            self.num_experts = 2
            self.top_k = 2
            self.hidden_dim = 16
    class _BaseMlp(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate = _BaseGate()
            self.experts = _BaseExp()
            self.num_experts = 2
    b_mlp = _BaseMlp()
    rkd = nn.Parameter(torch.randn(2, 16, generator=gen) * 0.2)
    b_mlp.gate = RouterGateLoRAOverlay(b_mlp.gate, nn.Parameter(torch.zeros(2, 2)), nn.Parameter(torch.zeros(2, 16)), row_kd_delta_a=rkd)
    qm = QuiltMlpOverlay(b_mlp, torch.zeros(4, 16), [0, 1], [2, 3], torch.zeros(2, 16), top_k=2)
    ta = nn.Parameter(torch.randn(16, 4, generator=gen) * 0.2)
    tb = nn.Parameter(torch.randn(4, 16, generator=gen) * 0.2)
    qm.attach_tilted_novice_lora(ta, tb)
    q_out = qm(torch.randn(5, 16, generator=gen))
    q_out.sum().backward()
    assert ta.grad is not None and float(ta.grad.abs().sum().item()) > 0.0


def test_decision_aware_topk_teacher_kl_and_repetition_rate() -> None:
    from armstrong.cortex.shlora_recovery import (
        build_decision_aware_topk_teacher_slice,
        compute_token_repetition_rate,
        compute_topk_teacher_kl_with_support_metrics,
        resolve_decision_entry_token_ids,
    )

    class _FakeTok:
        eos_token_id = 31
        unk_token_id = 0
        def convert_tokens_to_ids(self, s):
            return {"<tool_call>": 29, "</tool_call>": 30}.get(s, 0)
        def encode(self, s, add_special_tokens=False):
            return {"[]": [27, 28], "[": [27], "]": [28]}.get(s, [])

    dec_ids = resolve_decision_entry_token_ids(_FakeTok(), vocab_size=32)
    assert {27, 28, 29, 30, 31}.issubset(set(dec_ids))

    # Construct teacher where tokens 0..3 dominate top-K, pushing decision tokens 27..31 outside top-4!
    t_logits = torch.full((4, 32), -4.0)
    t_logits[:, :4] = 6.0
    t_logits[:, 29] = -1.0  # <tool_call> clearly outside top-4
    t_slice = build_decision_aware_topk_teacher_slice(t_logits, top_k=4, decision_token_ids=dec_ids)
    assert t_slice["decision_tokens_appended"] > 0
    assert (t_slice["indices"] == 29).any()

    # Exact zero KL at student == teacher
    s_same = t_logits.clone().requires_grad_(True)
    loss_zero, m0 = compute_topk_teacher_kl_with_support_metrics(s_same, t_slice)
    assert float(loss_zero.item()) < 1e-5 and m0["outside_topk_mass_drift"] < 1e-5

    # Perturbing ONLY the appended decision token logit (outside top-4!) MUST yield non-zero gradient!
    s_pert = t_logits.clone()
    s_pert[:, 29] = -6.0
    s_pert.requires_grad_(True)
    loss_p, mp = compute_topk_teacher_kl_with_support_metrics(s_pert, t_slice)
    loss_p.backward()
    assert float(loss_p.item()) > 0.0 and s_pert.grad is not None and float(s_pert.grad[:, 29].abs().max().item()) > 0.0
    assert mp["outside_topk_support_mass_mean"] >= 0.0

    # Repetition detector separates loops from unique tokens
    assert compute_token_repetition_rate([1, 2, 3, 4, 5, 6, 7, 8], ngram=4) == 0.0
    assert compute_token_repetition_rate([1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4], ngram=4) > 0.5


def test_og_opsd_bidir_topk_kl_and_temporal_snapshot_scheduler() -> None:
    from armstrong.training.tree_grpo_loss import (
        TemporalDeltaSnapshotScheduler,
        compute_og_opsd_outcome_switched_loss,
        compute_symmetric_topk_tail_bidir_kl_loss,
    )

    gen = torch.Generator().manual_seed(1969)
    t = torch.randn((3, 8, 24), generator=gen)
    # Row 1 has high-entropy tail at t>=4 so reliability prefix (cummin) must decay
    t[1, :4, 0] = 8.0
    t[1, 4:, :] = 0.0
    r = torch.randn((3, 8, 24), generator=gen)
    s = torch.randn((3, 8, 24), generator=gen)
    om = torch.tensor([
        [1, 0, 0, 1, 1, 1, 1, 1],
        [1, 1, 0, 1, 1, 1, 1, 1],
        [1, 1, 1, 1, 0, 1, 1, 1],
    ])
    # Poison <obs> with NaN — MUST stay finite with exact 0.0 grad!
    s[om == 0] = float("nan")
    s.requires_grad_(True)
    pass_m = torch.tensor([True, False, False])
    eaf_m = torch.tensor([False, False, True])

    loss, m = compute_og_opsd_outcome_switched_loss(
        student_logits=s,
        teacher_logits=t,
        ref_logits=r,
        obs_token_mask=om,
        verified_pass_mask=pass_m,
        exclusive_all_fail_mask=eaf_m,
        special_token_ids=[20, 21, 22],
        eos_token_id=22,
        top_k=6,
    )
    loss.backward()
    assert torch.isfinite(loss) and s.grad is not None and torch.isfinite(s.grad).all()
    assert float(s.grad[om == 0].abs().max().item()) == 0.0
    assert m["pass_rows"] == 1 and m["fail_rows"] == 2 and m["exclusive_all_fail_rows"] == 1
    assert 0.0 < m["mean_rel_weight_fail"] < 1.0

    # Exclusive-all-fail boost strictly increases bidir KL loss
    s_clean = torch.randn((2, 6, 16), generator=gen)
    t_clean = torch.randn((2, 6, 16), generator=gen)
    om2 = torch.ones((2, 6), dtype=torch.long)
    l_base, _ = compute_symmetric_topk_tail_bidir_kl_loss(s_clean, t_clean, om2, top_k=4, exclusive_all_fail_mask=torch.tensor([False, False]))
    l_eaf, _ = compute_symmetric_topk_tail_bidir_kl_loss(s_clean, t_clean, om2, top_k=4, exclusive_all_fail_mask=torch.tensor([True, True]))
    assert float(l_eaf.item()) > float(l_base.item())

    # Agentic-OPD HCN + LAD scheduler prioritizes regressed earlier-solved tool tasks
    sched = TemporalDeltaSnapshotScheduler(decay=0.85, regression_boost=2.0)
    sched.record_snapshot(gen_index=0, delta_path="/tmp/g0.safetensors", task_outcomes={"t_reg": True, "t_keep": True, "t_hard": False}, h_select_ppl=18.0)
    sched.record_snapshot(gen_index=1, delta_path="/tmp/g1.safetensors", task_outcomes={"t_reg": False, "t_keep": True, "t_hard": False}, h_select_ppl=17.5)
    out = sched.build_schedule(top_k_replay=3)
    assert out["regressed_tasks"] == ["t_reg"]
    assert out["replay_items"][0]["task_id"] == "t_reg"
    assert out["replay_items"][0]["anchor_gen"] == 0
    assert out["replay_items"][0]["reason"] == "anti_forgetting_regression"
    assert out["replay_items"][0]["replay_prob"] > out["replay_items"][1]["replay_prob"]


def test_scripts35_step0_joint_smoke_and_open_book_dual_backup(tmp_path: Path) -> None:
    s35 = _load_script("scripts/35_phase6b_sub8b_gen0.py", "s35_wave19a")

    out_g = tmp_path / "gen0_out"
    gen0_d = tmp_path / "gen0_dir"
    rc = s35.main([
        "--substage", "build_and_verify_gen0",
        "--output-dir", str(out_g),
        "--gen0-dir", str(gen0_d),
        "--max-seq-len", "32",
        "--batch-size", "2",
        "--stage1b-steps", "1",
        "--step0-joint-recovery",
        "--use-quilt-bias",
        "--quilt-layer-min", "0",
        "--quilt-layer-max", "1",
        "--teacher-topk-k", "8",
        "--mini-smoke",
    ])
    assert rc == 0
    g_sum = json.loads((out_g / "gen0_build_and_verify_summary.json").read_text(encoding="utf-8"))
    st1b = g_sum["stage1b_shlora_recovery"]
    assert st1b["step0_joint_recovery"] is True
    assert st1b["base_shards_sha256_unchanged"] is True
    assert st1b["wake_calib_rows"] > 0 and st1b["decision_entry_token_ids_count"] > 0
    assert "outside_topk_support_mass_mean" in st1b and "outside_topk_mass_drift" in st1b
    assert "mean_decode_repetition_rate" in g_sum["closed_book_math_eval"]

    # Mocked HF API test: even when s4_fired=True, Open-Book continuity uploads privately with delete_patterns="*"
    calls = []
    class _FakeApi:
        def list_models(self, author, full=True):
            return [SimpleNamespace(id="beyblado5/armstrong-qwen3.6-sub8b", private=True)]
        def model_info(self, repo_id, files_metadata=False):
            return SimpleNamespace(private=True, siblings=[SimpleNamespace(size=5_000_000_000)])
        def create_repo(self, **kw):
            calls.append(("create_repo", kw))
        def upload_folder(self, **kw):
            calls.append(("upload_folder", kw))
            return SimpleNamespace(commit_url="https://hf.co/fake/commit")

    # Write minimal passing health report so scripts/07 gate doesn't run on smoke-only override
    backup_dst = tmp_path / "backup_dst"
    import unittest.mock as _mock
    with _mock.patch.object(s35, "verify_exported_checkpoint_physical_budget", return_value={"passed": True, "total_logical_params": 7_325_000_000}), \
         _mock.patch("huggingface_hub.HfApi", return_value=_FakeApi()):
        # Exercise hf_api_override directly (skips scripts/07 on mini dir) AND local backup
        tok_f = tmp_path / "hf_tok"
        tok_f.write_text("dummy_tok", encoding="utf-8")
        res = s35.persist_best_sub8b_checkpoint_dual_backup(
            gen0_dir=gen0_d,
            s4_fired=True,
            promoted_generation="Gen-0 v3",
            push_hf_private=True,
            hf_repo_id="beyblado5/armstrong-qwen3.6-sub8b",
            hf_token_file=str(tok_f),
            local_backup_dir=str(backup_dst),
            hf_api_override=_FakeApi(),
            min_local_free_bytes_decimal=1,
            is_smoke=False,
        )
    assert res["uploaded"] is True and res["s4_tag"] == "S4_FIRED_CLOSED_BOOK_TRIVIA_EXCISED"
    up_kw = dict(calls)["upload_folder"]
    assert up_kw["delete_patterns"] == "*"
    assert res["local_backup"]["status"] in ("ok_rsync", "ok_copytree")
    assert (backup_dst / "config.json").is_file()

    # Drift guard must reject mismatched base SHA-256
    with pytest.raises(RuntimeError, match="SHA-256 drift"):
        s35.persist_best_sub8b_checkpoint_dual_backup(
            gen0_dir=gen0_d,
            s4_fired=False,
            promoted_generation="Gen-0 v3",
            push_hf_private=False,
            hf_repo_id="beyblado5/armstrong-qwen3.6-sub8b",
            hf_token_file="",
            local_backup_dir="",
            expected_base_sha256={"model-base-00001-of-00001.safetensors": "deadbeef"},
            is_smoke=False,
        )


def test_plane1_daemon_and_plane2_scout_wave19a(tmp_path: Path) -> None:
    s26 = _load_script("scripts/26_armstrong_24x7_daemon.py", "s26_wave19a")
    s27 = _load_script("scripts/27_parallel_research_merge_scout.py", "s27_wave19a")
    s20 = _load_script("scripts/20_runpod_v080_edge_cloud_driver.py", "s20_wave19a")

    # 1. Open-Book persistence policy in scripts/20 keeps VAULT_V2-B sealed on S4 fire while allowing HF push
    pol = s20.build_open_book_persistence_policy(s4_fired=True)
    assert pol["vault_v2b_open_allowed"] is False and pol["push_hf_private_allowed"] is True
    assert pol["s4_tag"] == "S4_FIRED_CLOSED_BOOK_TRIVIA_EXCISED"

    # 2. Stale-lock auto-heal safety matrix (20 min threshold)
    lk = tmp_path / "task.lock"
    hb = tmp_path / "hb.json"
    lk.write_text("pid=999999\nstarted_utc=2026-12-30T00:00:00Z\ntask_id=T1\n", encoding="utf-8")
    hb.write_text(json.dumps({"timestamp_utc": "2026-12-30T00:05:00Z"}), encoding="utf-8")
    t_now = 1798590600.0  # 2026-12-30T00:30:00Z (25 min after hb)
    # Alive PID blocks heal
    assert s26.check_and_heal_stale_lock(lk, hb, now_unix=t_now, pid_alive_fn=lambda _: True, pods_zero_fn=lambda: True)["healed"] is False
    # Non-zero pods block heal
    assert s26.check_and_heal_stale_lock(lk, hb, now_unix=t_now, pid_alive_fn=lambda _: False, pods_zero_fn=lambda: False)["healed"] is False
    # Age <= 20 min blocks heal
    assert s26.check_and_heal_stale_lock(lk, hb, now_unix=t_now - 900.0, pid_alive_fn=lambda _: False, pods_zero_fn=lambda: True)["healed"] is False
    # Dead + >20 min + 0 pods heals cleanly!
    res_h = s26.check_and_heal_stale_lock(lk, hb, now_unix=t_now, pid_alive_fn=lambda _: False, pods_zero_fn=lambda: True)
    assert res_h["healed"] is True and not lk.exists()

    # 3. Zero-Empty-Queue auto-replenisher + Cloud-Halt local fallback (never resets failed paid ID)
    rep_seq = s26.replenish_queue_if_empty([
        {"task_id": "TASK-20261230-19A", "status": "COMPLETED"},
        {"task_id": "TASK-20261230-19B", "status": "QUEUED_AFTER_TASK_20261230_19A"},
    ])
    assert rep_seq["action"] == "promote_sequential" and rep_seq["promoted_task_id"] == "TASK-20261230-19B"

    bl = tmp_path / "backlog.jsonl"
    rp = tmp_path / "scout.json"
    sc_res = s27.run_scout_pass(offline=True, backlog_path=bl, report_path=rp)
    assert sc_res["candidates_appended"] >= 3 and sc_res["pods_created"] == 0
    # Re-running appends 0 duplicates
    assert s27.run_scout_pass(offline=True, backlog_path=bl, report_path=rp)["candidates_appended"] == 0
    rep_bl = s26.replenish_queue_if_empty([], backlog_path=bl, runpod_balance_usd=0.0, has_80gb_stock=False)
    assert rep_bl["action"] == "pop_backlog_roi" and rep_bl["cloud_cost_usd"] == 0.0

    fb = s26.build_cloud_halt_local_fallback_task("TASK-20261230-19B", "stock_exhausted")
    assert fb["task_id"] != "TASK-20261230-19B" and fb["cloud_cost_usd"] == 0.0 and fb["status"] == "PENDING"
    assert "FAILED_CLOUD_HALT" in fb["failed_task_status"]
