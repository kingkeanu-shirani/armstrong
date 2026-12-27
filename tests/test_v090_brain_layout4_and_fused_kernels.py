"""Unit & integration tests for TASK-20261226-04 (v1.0.2 Brain Layout 4.0 & Fused Sub-8B Kernels)."""

from __future__ import annotations

import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

from armstrong.config import ArmstrongConfig, BrainLayout4Config, SubstrateConfig
from armstrong.cortex.compression_resilience import pack_tensor_by_codec, unpack_tensor_by_codec
from armstrong.cortex.fused_bitpack_kernels import (
    SharedExpertCatsMaskedFold,
    benchmark_fused_submoe_vs_naive,
    build_synthetic_packed_submoe_runtime,
    detect_fused_kernel_backend,
    unpack_active_expert_slice_lut,
    unpack_tensor_lut,
)
from armstrong.experimental.recurrent_depth import MacroBlockRecurrentDepthEngine
from armstrong.cortex.state_and_kv_quant import (
    GdnLrbBdrStateQuantizer,
    NextnMtpDraftKVCache,
    PreRopeCarrierKVPager,
    WindowedGdnReplayBuffer,
    _apply_rope_heads,
    _build_rope_tables,
    evaluate_gdn_lrb_bdr_multi_step_drift,
)
from armstrong.cortex.substrate import CorticalSubstrate, SyntheticQwen36MoE
from armstrong.cortex.chap_surgery import BrodmannLaminarMask, LayerMaskSpec
from armstrong.runtime.live_decoder import ArmstrongLiveDecoder
from armstrong.runtime.orchestrator import ArmstrongBrainOrchestrator
from armstrong.experimental.experimental_discovery_lab import run_experiment_1_astrocyte_switchboard
from armstrong.subcortical.acc_ghost_monitor import AlarmKind, NociceptiveAlarm
from armstrong.subcortical.amygdala_salience import AmygdalaSalienceMonitor
from armstrong.subcortical.astrocyte_switchboard import AstrocyteConfig, AstrocyteContextualSwitchboard
from armstrong.subcortical.basal_ganglia_gate import BasalGangliaGate, BasalGangliaPathway
from armstrong.subcortical.dentate_gyrus import DentateGyrusConfig, DentateGyrusSeparator
from armstrong.subcortical.hippocampal_consolidation import HippocampalEpisodicBuffer
from armstrong.subcortical.mtp_free_energy import ComputeRegime, FreeEnergyReading


class _TestSharedSwiGLU(nn.Module):
    def __init__(self, hidden_size: int = 128, intermediate_size: int = 512) -> None:
        super().__init__()
        gen = torch.Generator(device="cpu").manual_seed(1969)
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=True)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=True)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        n_open = max(1, int(round(0.20 * intermediate_size)))
        with torch.no_grad():
            self.gate_proj.weight.copy_(torch.randn((intermediate_size, hidden_size), generator=gen) * 0.09)
            self.up_proj.weight.copy_(torch.randn((intermediate_size, hidden_size), generator=gen) * 0.09)
            self.down_proj.weight.copy_(torch.randn((hidden_size, intermediate_size), generator=gen) * 0.04)
            self.gate_proj.bias.fill_(-1.85)
            self.gate_proj.bias[:n_open] = 0.85
            self.up_proj.bias.fill_(1.65)
            self.up_proj.bias[:n_open] = 0.25
            self.gate_proj.weight[n_open:] *= 0.22
            self.up_proj.weight[n_open:] *= 0.22

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TestFusedBitpackKernelsAndCatsFold(unittest.TestCase):
    def test_lut_unpack_matches_reference_codec_and_active_row_slice(self) -> None:
        gen = torch.Generator(device="cpu").manual_seed(1969)
        w = torch.randn((8, 64, 16), generator=gen)
        for codec in ("ternary_5per_byte", "int2_4per_byte", "int4_2per_byte"):
            for use_had in (False, True):
                pk, sc, meta = pack_tensor_by_codec(w, codec, group_size=128, use_hadamard=use_had, hadamard_seed=1969)
                ref = unpack_tensor_by_codec(pk, sc, meta)
                fast = unpack_tensor_lut(pk, sc, meta)
                self.assertLessEqual(float((ref - fast).abs().max().item()), 1e-5)
                row3 = unpack_active_expert_slice_lut(pk, sc, meta, 3)
                self.assertLessEqual(float((ref[3] - row3).abs().max().item()), 1e-5)

    def test_active_expert_fused_submoe_speedup_and_parity(self) -> None:
        info = detect_fused_kernel_backend()
        self.assertIn("backend", info)
        rt = build_synthetic_packed_submoe_runtime(
            num_experts=64,
            num_groups=16,
            hidden_dim=256,
            intermediate_dim=128,
            delta_rank=16,
            adapter_rank=8,
            seed=1969,
            include_csmoe_adapter=True,
        )
        rep = benchmark_fused_submoe_vs_naive(rt, num_tokens=8, active_k=4, warmup=2, iters=6, eval_seed=2027)
        self.assertLessEqual(rep.max_abs_err, 1e-3)
        self.assertGreaterEqual(rep.speedup_vs_naive, 2.0)
        self.assertGreater(rep.unpack_bytes_saved_pct, 50.0)
        self.assertTrue(rep.passed)

    def test_shared_expert_cats_maskedfold_under_1mb_cartridge(self) -> None:
        shared = _TestSharedSwiGLU(hidden_size=128, intermediate_size=512)
        mod = SharedExpertCatsMaskedFold(shared, cartridge_layers=40, cartridge_experts=256, cartridge_intermediate=512, layer_idx=2)
        g_cal = torch.Generator(device="cpu").manual_seed(1969)
        g_ev = torch.Generator(device="cpu").manual_seed(2028)
        x_cal = torch.randn((64, 128), generator=g_cal)
        x_ev = torch.randn((64, 128), generator=g_ev)
        stats = mod.calibrate_and_fold(x_cal, active_density=0.20, expert_slot=7)
        self.assertEqual(stats["cartridge_bytes"], 655_360)
        self.assertTrue(stats["cartridge_under_1mb"])
        with torch.no_grad():
            y_ref = shared(x_ev)
            y_raw = mod.forward_uncompensated(x_ev)
            y_fold = mod(x_ev)
            raw_mse = float((y_ref - y_raw).pow(2).mean().item())
            fold_mse = float((y_ref - y_fold).pow(2).mean().item())
        self.assertLess(fold_mse, raw_mse * 0.6)
        self.assertEqual(int(mod.cartridge.unpack_mask(2, 7).sum().item()), stats["active_channels"])


class TestGdnLrbBdrAndCarrierKVPager(unittest.TestCase):
    def test_gdn_lrb_bdr_30l_compression_ratio_and_drift_vs_rtn(self) -> None:
        rep = evaluate_gdn_lrb_bdr_multi_step_drift(num_layers=30, num_heads=4, state_dim=32, steps=16, seed=2027)
        self.assertGreaterEqual(rep["memory_reduction_ratio_vs_fp32"], 4.5)
        self.assertTrue(rep["meets_4p5x_gate"])
        self.assertTrue(rep["beats_naive_rtn"])
        self.assertGreater(rep["lrb_bdr_mean_cosine"], rep["naive_rtn_mean_cosine"])
        self.assertLess(rep["lrb_bdr_mean_rel_l2"], rep["naive_rtn_mean_rel_l2"])

    def test_windowed_gdn_replay_exact_intra_window_rollback_and_boundary_quant(self) -> None:
        buf = WindowedGdnReplayBuffer(window_size=6, quantizer=GdnLrbBdrStateQuantizer(group_size=32))
        gen = torch.Generator(device="cpu").manual_seed(2027)
        saved_step9 = {}
        saved_conv9 = {}
        for s in range(12):
            rec = {l: torch.randn((2, 16, 16), generator=gen) for l in range(4)}
            conv = {l: torch.randn((2, 4, 8), generator=gen) for l in range(4)}
            if s == 9:
                saved_step9 = {l: v.clone() for l, v in rec.items()}
                saved_conv9 = {l: v.clone() for l, v in conv.items()}
            buf.push_step(s, rec, conv)
        rb_rec, rb_conv = buf.rollback_intra_window(9)
        for l in range(4):
            self.assertTrue(torch.equal(rb_rec[l], saved_step9[l]))
            self.assertTrue(torch.equal(rb_conv[l], saved_conv9[l]))
        mem = buf.memory_report()
        self.assertEqual(mem["committed_boundaries"], 6)
        self.assertGreaterEqual(mem["boundary_compression_ratio"], 4.5)
        b_step, b_rec, b_conv = buf.restore_boundary(0)
        self.assertEqual(b_step, 0)
        self.assertTrue(torch.isfinite(b_rec[0]).all() and torch.isfinite(b_conv[0]).all())

    def test_prerope_carrier_kv_pager_cold_disk_and_nextn_draft_ring(self) -> None:
        pager = PreRopeCarrierKVPager(num_heads=4, head_dim=64, page_size=16, group_size=32, outlier_frac=0.10, calibration_seed=1969)
        try:
            g_cal = torch.Generator(device="cpu").manual_seed(1969)
            g_ev = torch.Generator(device="cpu").manual_seed(2030)
            carrier = torch.randn((4, 1, 64), generator=g_cal) * 2.5
            k_cal = carrier + torch.randn((4, 64, 64), generator=g_cal) * 0.45
            k_ev = carrier + torch.randn((4, 128, 64), generator=g_ev) * 0.45
            v_ev = torch.randn((4, 128, 64), generator=g_ev) * 0.5
            cos_t, sin_t = _build_rope_tables(128, 64)
            q_rope = _apply_rope_heads(
                torch.randn((4, 1, 64), generator=g_ev),
                cos_t[-1:].unsqueeze(0),
                sin_t[-1:].unsqueeze(0),
            ).squeeze(1)
            pager.calibrate_carrier(k_cal)
            rep = pager.ingest_and_page(k_ev, v_ev, q_rope, keep_hot_frac=0.50)
            self.assertGreater(rep["cold_pages_paged"], 0)
            self.assertGreater(rep["hot_compression_ratio_vs_bf16"], 3.5)
            cold_pg = next(p for p in pager.pages if p.is_cold)
            k_rec, v_rec = pager.reconstruct_page(cold_pg.page_id)
            self.assertEqual(tuple(k_rec.shape), (4, cold_pg.length, 64))
            self.assertTrue(torch.isfinite(k_rec).all() and torch.isfinite(v_rec).all())
        finally:
            pager.close()

        draft = NextnMtpDraftKVCache(max_draft_window=16)
        draft.append(torch.randn(1, 2, 10, 16), torch.randn(1, 2, 10, 16))
        draft.append(torch.randn(1, 2, 12, 16), torch.randn(1, 2, 12, 16))
        self.assertEqual(draft.current_len(), 16)
        draft.truncate_tail(4)
        self.assertEqual(draft.current_len(), 12)


class TestBrainLayout4SubcorticalClosure(unittest.TestCase):
    def test_dentate_gyrus_zero_adversarial_collision_upstream_of_ca3(self) -> None:
        dg = DentateGyrusSeparator(DentateGyrusConfig(input_dim=64, expansion_factor=6, sparsity_k=16, seed=1969))
        epi = HippocampalEpisodicBuffer(max_episodes=64, cue_dim=64, dentate_gyrus=dg)
        gen = torch.Generator(device="cpu").manual_seed(2027)
        base = torch.randn(64, generator=gen)
        codes = []
        stored = []
        for i in range(20):
            v = base + torch.randn(64, generator=gen) * 0.05  # High-cosine near neighbors
            txt = f"service deploy env=prod mode={'safe' if i % 2 == 0 else 'trap'}_{i}"
            ep = epi.store(domain="ops", cue_text=txt, cue_vector=v, program_abstraction=f"plan_{i}")
            codes.append(ep.dg_code)
            stored.append((txt, v, ep.trace_id))
        audit = dg.audit_collision_rate(codes)
        self.assertEqual(audit["collision_rate"], 0.0)
        self.assertEqual(audit["collisions"], 0)
        for txt, v, tid in stored:
            hits = epi.recall_ca3(txt, cue_vector=v, top_k=1, domain="ops")
            self.assertTrue(hits and hits[0].trace.trace_id == tid)

    def test_amygdala_escalates_d1_to_d2_with_strict_kv_isolation(self) -> None:
        amy = AmygdalaSalienceMonitor()
        bg = BasalGangliaGate()
        calm_alarm = NociceptiveAlarm(kind=AlarmKind.NONE, peak_fact_mass=0.0, peak_calc_mass=0.0, trigger_layers=[], epistemic_hunger=0.02)
        calm_fe = FreeEnergyReading(kl_divergence=0.04, cortical_entropy=0.35, variational_surprise=0.1, regime=ComputeRegime.SYSTEM1_REFLEX)
        d1 = bg.arbitrate(calm_alarm, calm_fe)
        self.assertEqual(d1.pathway, BasalGangliaPathway.DIRECT_D1_GO)

        benign = amy.assess(action_text="sum(x) for benign batch", epistemic_hunger=0.02, mtp_surprise=0.1)
        self.assertFalse(benign.force_d2_escalation)

        # Issue 5.5: Structured irreversibility flag + model signals (never prompt-wording regexes)
        risky = amy.assess(action_text="rm -rf /data", is_irreversible_flag=True, trap_score=0.70, epistemic_hunger=0.15, mtp_surprise=0.4)
        self.assertTrue(risky.force_d2_escalation)
        escalated = amy.escalate_basal_decision(d1, risky)
        self.assertEqual(escalated.pathway, BasalGangliaPathway.INDIRECT_D2_NOGO_DELIBERATE)
        self.assertTrue(escalated.telemetry["isolate_kv_read_write"])

        # Prove strict read/write KV isolation via MacroBlockRecurrentDepthEngine
        sub_cfg = SubstrateConfig(num_hidden_layers=4, hidden_size=32, num_experts=8, num_experts_per_tok=2, moe_intermediate_size=16, vocab_size=128)
        model = SyntheticQwen36MoE(sub_cfg)
        rec_engine = MacroBlockRecurrentDepthEngine(model, layer_range=(0, 4), max_unrolls=3)
        caller_cache = {"k": torch.ones((1, 3, 4)), "v": torch.full((1, 3, 4), 2.0)}
        cache_before = {k: v.clone() for k, v in caller_cache.items()}

        def _reject_all(_out) -> bool:
            return False

        _out, accepted = amy.dispatch_isolated_d2_unroll(
            risky,
            rec_engine,
            torch.tensor([[1, 2, 3]], dtype=torch.long),
            past_key_values=caller_cache,
            use_cache=True,
            safety_verifier=_reject_all,
        )
        self.assertFalse(accepted)
        self.assertEqual(amy.rollbacks_discarded, 1)
        self.assertTrue(torch.equal(caller_cache["k"], cache_before["k"]))
        self.assertTrue(torch.equal(caller_cache["v"], cache_before["v"]))

    def test_astrocyte_far_and_orchestrator_live_decoder_wiring(self) -> None:
        exp1 = run_experiment_1_astrocyte_switchboard(calibration_seed=1969, eval_seed=2027, n_cyclic=40, n_deep_valid=40)
        self.assertLessEqual(exp1["astrocyte_false_alarm_rate"], 0.05)
        self.assertGreaterEqual(exp1["astrocyte_loop_break_rate"], 0.90)

        cfg = ArmstrongConfig(
            seed=1969,
            substrate=SubstrateConfig(num_hidden_layers=4, hidden_size=32, num_experts=8, num_experts_per_tok=2, moe_intermediate_size=16, vocab_size=128),
            brain4=BrainLayout4Config(enable_brain_layout_4=True, astrocyte_futility_threshold=0.50, astrocyte_min_persist_steps=2),
        )
        model = SyntheticQwen36MoE(cfg.substrate)
        substrate = CorticalSubstrate(model=model, cfg=cfg.substrate)
        layers_map = {
            i: LayerMaskSpec(
                layer_idx=i,
                active_experts=[0, 1, 2, 3],
                super_experts=[0],
                outlier_experts=[1],
                ghost_fact_experts=[4, 5, 6, 7],
                ghost_calc_experts=[],
                ghost_dormant_experts=[],
                chap_scores=[1.0] * 8,
            )
            for i in range(4)
        }
        mask = BrodmannLaminarMask(model_id="mini-b4", num_layers=4, num_experts_per_layer=8, layers=layers_map)
        orch = ArmstrongBrainOrchestrator(cfg=cfg, substrate=substrate, laminar_mask=mask)
        self.assertIsNotNone(orch.dentate_gyrus)
        self.assertIsNotNone(orch.episodic_buffer)
        self.assertIsNotNone(orch.amygdala)
        self.assertIsNotNone(orch.astrocyte)
        self.assertIsNotNone(orch.basal_ganglia_gate)

        # Issue 5.5: Drive Amygdala via real internal model signals (ghost router mass + cortical entropy), never prompt regexes
        orch.amygdala.cfg.entropy_threshold = 2.0
        orch.amygdala.cfg.escalation_threshold = 0.20

        # Verify live decoder accepts Brain Layout 4.0 wiring cleanly and records telemetry
        orch.recurrent_engine = MacroBlockRecurrentDepthEngine(model, layer_range=(0, 4), max_unrolls=2)
        dec = ArmstrongLiveDecoder.from_orchestrator(orch)
        res = dec.decode(torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long), max_new_tokens=6)
        self.assertGreater(res.amygdala_escalations, 0)
        self.assertGreater(res.kv_isolated_d2_calls, 0)

        # Also verify Orchestrator step executes cleanly with Amygdala + Astrocyte active on internal signals
        tr = orch.step(torch.tensor([[1, 2, 3, 4]], dtype=torch.long), query_text="routine query")
        self.assertGreater(tr.amygdala_salience, 0.20)


if __name__ == "__main__":
    unittest.main()
