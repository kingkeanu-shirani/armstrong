"""Unit & integration tests for kept Brain Layout 4.0 subcortical modules (default-off, opt-in verified)."""

from __future__ import annotations

import unittest

import torch

from armstrong.config import ArmstrongConfig, BrainLayout4Config, SubstrateConfig
from armstrong.cortex.chap_surgery import BrodmannLaminarMask, LayerMaskSpec
from armstrong.cortex.substrate import CorticalSubstrate, SyntheticQwen36MoE
from armstrong.runtime.live_decoder import ArmstrongLiveDecoder
from armstrong.runtime.orchestrator import ArmstrongBrainOrchestrator
from armstrong.subcortical.acc_ghost_monitor import AlarmKind, NociceptiveAlarm
from armstrong.subcortical.amygdala_salience import AmygdalaSalienceMonitor
from armstrong.subcortical.astrocyte_switchboard import AstrocyteConfig, AstrocyteContextualSwitchboard
from armstrong.subcortical.basal_ganglia_gate import BasalGangliaGate, BasalGangliaPathway
from armstrong.subcortical.dentate_gyrus import DentateGyrusConfig, DentateGyrusSeparator
from armstrong.subcortical.hippocampal_consolidation import HippocampalEpisodicBuffer
from armstrong.subcortical.mtp_free_energy import ComputeRegime, FreeEnergyReading


class TestBrainLayout4SubcorticalClosure(unittest.TestCase):
    def test_dentate_gyrus_zero_adversarial_collision_upstream_of_ca3(self) -> None:
        dg = DentateGyrusSeparator(DentateGyrusConfig(input_dim=64, expansion_factor=6, sparsity_k=16, seed=1969))
        epi = HippocampalEpisodicBuffer(max_episodes=64, cue_dim=64, dentate_gyrus=dg)
        gen = torch.Generator(device="cpu").manual_seed(2027)
        base = torch.randn(64, generator=gen)
        codes = []
        stored = []
        for i in range(20):
            v = base + torch.randn(64, generator=gen) * 0.05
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

    def test_amygdala_escalates_d1_to_d2_only_on_model_signals(self) -> None:
        amy = AmygdalaSalienceMonitor()
        bg = BasalGangliaGate()
        calm_alarm = NociceptiveAlarm(kind=AlarmKind.NONE, peak_fact_mass=0.0, peak_calc_mass=0.0, trigger_layers=[], epistemic_hunger=0.02)
        calm_fe = FreeEnergyReading(kl_divergence=0.04, cortical_entropy=0.35, variational_surprise=0.1, regime=ComputeRegime.SYSTEM1_REFLEX)
        d1 = bg.arbitrate(calm_alarm, calm_fe)
        self.assertEqual(d1.pathway, BasalGangliaPathway.DIRECT_D1_GO)

        benign = amy.assess(action_text="sum(x) for benign batch", epistemic_hunger=0.02, mtp_surprise=0.1)
        self.assertFalse(benign.force_d2_escalation)

        risky = amy.assess(action_text="rm -rf /data", is_irreversible_flag=True, trap_score=0.70, epistemic_hunger=0.15, mtp_surprise=0.4)
        self.assertTrue(risky.force_d2_escalation)
        escalated = amy.escalate_basal_decision(d1, risky)
        self.assertEqual(escalated.pathway, BasalGangliaPathway.INDIRECT_D2_NOGO_DELIBERATE)
        self.assertTrue(escalated.telemetry["isolate_kv_read_write"])

    def test_brain_layout4_default_off_and_explicit_opt_in(self) -> None:
        default_cfg = ArmstrongConfig()
        self.assertFalse(default_cfg.brain4.enable_brain_layout_4)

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

        astro = AstrocyteContextualSwitchboard(AstrocyteConfig())
        self.assertIsNotNone(astro)

        dec = ArmstrongLiveDecoder.from_orchestrator(orch)
        res = dec.decode(torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long), max_new_tokens=4)
        self.assertEqual(res.interrupts_triggered, [])


if __name__ == "__main__":
    unittest.main()
