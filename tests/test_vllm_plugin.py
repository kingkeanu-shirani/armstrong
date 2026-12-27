from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple
import unittest

import torch

import armstrong
from armstrong.experimental.vllm_plugin import (
    ArmstrongGhostLogitsProcessor,
    GhostSlotState,
    VLLM_AVAILABLE,
    VllmLogitsProcessorBase,
    VllmV1LogitsProcessorBase,
    load_vllm_ghost_thresholds,
    resolve_vllm_plugin_entrypoint,
)
from armstrong.experimental.vllm_plugin import (
    DEFAULT_ENTROPY_THRESHOLD,
    DEFAULT_KL_THRESHOLD,
    DEFAULT_TAU_CALC,
    DEFAULT_TAU_FACT,
    ENV_GHOST_THRESHOLDS,
)
from armstrong.subcortical.acc_ghost_monitor import AlarmKind


# ---------------------------------------------------------------------------
# Mock vLLM V1 Config, BatchUpdate, and Free-List LogitsProcRequestState
# ---------------------------------------------------------------------------


@dataclass
class MockHfConfig:
    eos_token_id: int = 151645


@dataclass
class MockModelConfig:
    hf_config: MockHfConfig = field(default_factory=MockHfConfig)
    additional_config: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MockVllmConfig:
    model_config: MockModelConfig = field(default_factory=MockModelConfig)
    extra_args: Dict[str, Any] = field(default_factory=dict)
    additional_config: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MockSamplingParams:
    extra_args: Dict[str, Any] = field(default_factory=dict)
    stop_token_ids: Optional[List[int]] = None
    request_id: Optional[str] = None


class MockMoveDirection(Enum):
    UNIDIRECTIONAL = 0
    SWAP = 1


@dataclass
class MockBatchUpdate:
    removed: List[int] = field(default_factory=list)
    added: List[Tuple[int, Any, Optional[List[int]]]] = field(default_factory=list)
    moved: List[Tuple[int, int, MockMoveDirection]] = field(default_factory=list)
    active_batch_order: Optional[List[int]] = None


@dataclass
class MockTelemetryEntry:
    req_id: str
    fact_mass: float = 0.0
    calc_mass: float = 0.0
    mtp_kl: float = 0.0
    layer_fact_masses: Optional[Dict[int, float]] = None
    layer_calc_masses: Optional[Dict[int, float]] = None


class MockLogitsProcRequestState:
    """
    Minimal mock of vLLM V1's free-list slot allocator and per-slot telemetry store.

    Implements `__getitem__` and `Mapping`-like slot indexing so `ArmstrongGhostLogitsProcessor`
    can auto-pull subcortical telemetry from `req_states[req_idx]` during `apply()`.
    """

    def __init__(self, max_slots: int = 8) -> None:
        self.max_slots = max_slots
        self.free_list: List[int] = list(range(max_slots))
        self._entries: Dict[int, MockTelemetryEntry] = {}

    def allocate(self, req_id: str) -> int:
        if not self.free_list:
            raise RuntimeError("No free request slots available")
        req_idx = self.free_list.pop(0)
        self._entries[req_idx] = MockTelemetryEntry(req_id=req_id)
        return req_idx

    def release(self, req_idx: int) -> None:
        self._entries.pop(req_idx, None)
        if req_idx not in self.free_list:
            # Push to front so the very next allocate() recycles this exact slot index
            self.free_list.insert(0, req_idx)

    def swap(self, idx_a: int, idx_b: int) -> None:
        ea = self._entries.pop(idx_a, None)
        eb = self._entries.pop(idx_b, None)
        if ea is not None:
            self._entries[idx_b] = ea
        if eb is not None:
            self._entries[idx_a] = eb
        self._sync_free_list()

    def move_unidirectional(self, src_idx: int, dst_idx: int) -> None:
        entry = self._entries.pop(src_idx, None)
        if entry is not None:
            self._entries[dst_idx] = entry
        else:
            self._entries.pop(dst_idx, None)
        self._sync_free_list()

    def _sync_free_list(self) -> None:
        self.free_list = [i for i in range(self.max_slots) if i not in self._entries]

    def set_telemetry(
        self,
        req_idx: int,
        *,
        fact_mass: float = 0.0,
        calc_mass: float = 0.0,
        mtp_kl: float = 0.0,
        layer_fact_masses: Optional[Dict[int, float]] = None,
        layer_calc_masses: Optional[Dict[int, float]] = None,
    ) -> None:
        entry = self._entries[req_idx]
        entry.fact_mass = fact_mass
        entry.calc_mass = calc_mass
        entry.mtp_kl = mtp_kl
        entry.layer_fact_masses = layer_fact_masses
        entry.layer_calc_masses = layer_calc_masses

    def __getitem__(self, req_idx: int) -> MockTelemetryEntry:
        return self._entries[req_idx]

    def get(self, req_idx: int, default: Any = None) -> Any:
        return self._entries.get(req_idx, default)

    def __contains__(self, req_idx: object) -> bool:
        return req_idx in self._entries


def _peaked_logits(batch_size: int, vocab_size: int = 64, peak_token: int = 5, peak_val: float = 12.0) -> torch.Tensor:
    logits = torch.zeros((batch_size, vocab_size), dtype=torch.float32)
    logits[:, peak_token] = peak_val
    return logits


class TestVllmGhostLogitsProcessor(unittest.TestCase):
    def test_cpu_only_import_metadata_entrypoint_and_vllm_ctor_contract(self):
        # 1. Version and CPU-only runtime state
        import re
        m_ver = re.match(r"(\d+)\.(\d+)\.(\d+)", armstrong.__version__)
        self.assertIsNotNone(m_ver, f"Unparseable version: {armstrong.__version__}")
        self.assertGreaterEqual(tuple(int(g) for g in m_ver.groups()), (0, 3, 8))
        self.assertFalse(VLLM_AVAILABLE)
        self.assertIs(VllmLogitsProcessorBase, VllmV1LogitsProcessorBase)
        self.assertFalse(ArmstrongGhostLogitsProcessor.is_argmax_invariant())
        self.assertTrue(VllmV1LogitsProcessorBase.is_argmax_invariant())

        # 2. Installed package metadata entry point resolves cleanly without vllm installed
        eps = list(importlib.metadata.entry_points(group="vllm.logits_processors"))
        matching = [ep for ep in eps if ep.name == "armstrong_ghost"]
        self.assertEqual(len(matching), 1)
        loaded_cls = matching[0].load()
        self.assertIs(loaded_cls, ArmstrongGhostLogitsProcessor)

        ep_info = resolve_vllm_plugin_entrypoint()
        self.assertEqual(ep_info["group"], "vllm.logits_processors")
        self.assertEqual(ep_info["name"], "armstrong_ghost")
        self.assertEqual(ep_info["value"], "armstrong.experimental.vllm_plugin:ArmstrongGhostLogitsProcessor")
        self.assertIs(ep_info["processor_cls"], ArmstrongGhostLogitsProcessor)
        self.assertIs(ep_info["base_cls"], VllmV1LogitsProcessorBase)
        self.assertFalse(ep_info["vllm_available"])
        self.assertTrue(ep_info["registered_in_metadata"])

        # 3. Fresh subprocess import confirms zero circular-import or vllm-import failure
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import importlib.metadata; "
                    "from armstrong.experimental.vllm_plugin import "
                    "ArmstrongGhostLogitsProcessor, VLLM_AVAILABLE, resolve_vllm_plugin_entrypoint; "
                    "assert VLLM_AVAILABLE is False; "
                    "assert ArmstrongGhostLogitsProcessor.is_argmax_invariant() is False; "
                    "info = resolve_vllm_plugin_entrypoint(); "
                    "assert info['registered_in_metadata'] is True; "
                    "eps = [e for e in importlib.metadata.entry_points(group='vllm.logits_processors') "
                    "if e.name == 'armstrong_ghost']; "
                    "assert len(eps) == 1 and eps[0].load() is ArmstrongGhostLogitsProcessor"
                ),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"Subprocess import failed: {proc.stderr}")

        # 4. vLLM V1 positional signature (vllm_config, device, is_pin_memory)
        cfg = MockVllmConfig(model_config=MockModelConfig(hf_config=MockHfConfig(eos_token_id=61)))
        proc_pos = ArmstrongGhostLogitsProcessor(cfg, torch.device("cpu"), True)
        self.assertIs(proc_pos.vllm_config, cfg)
        self.assertEqual(proc_pos.device, torch.device("cpu"))
        self.assertTrue(proc_pos.is_pin_memory)
        self.assertIsNone(proc_pos.req_states)
        self.assertEqual(proc_pos.eos_token_id, 61)

    def test_concurrent_slot_lifecycle_free_list_recycling_and_batch_update_moves(self):
        req_states = MockLogitsProcRequestState(max_slots=6)
        cfg = MockVllmConfig(model_config=MockModelConfig(hf_config=MockHfConfig(eos_token_id=60)))
        tool_map = {"EXECUTE_CALC": 40, "RETRIEVE_FACT": 41, "DUAL_GROUNDING": 42}

        proc = ArmstrongGhostLogitsProcessor(
            vllm_config=cfg,
            req_states=req_states,
            tool_token_map=tool_map,
            interrupt_logit_bias=50.0,
            consecutive_spike_tokens=2,
            cooldown_steps=3,
            tau_fact_default=0.25,
            tau_calc_default=0.20,
        )

        # Allocate 3 concurrent slots via MockLogitsProcRequestState free list
        idx0 = req_states.allocate("req-alpha")
        idx1 = req_states.allocate("req-beta")
        idx2 = req_states.allocate("req-gamma")
        self.assertEqual((idx0, idx1, idx2), (0, 1, 2))

        proc.update_state(
            MockBatchUpdate(
                added=[
                    (
                        idx0,
                        MockSamplingParams(
                            request_id="req-alpha",
                            extra_args={
                                "armstrong_tau_calc": 0.12,
                                "armstrong_early_stop": True,
                                "armstrong_eos_token_id": 59,
                                "armstrong_tool_token_map": {"EXECUTE_CALC": 55},
                            },
                        ),
                        [1, 2, 3, 4],
                    ),
                    (idx1, MockSamplingParams(request_id="req-beta"), [10, 11]),
                    (
                        idx2,
                        MockSamplingParams(
                            request_id="req-gamma",
                            extra_args={"armstrong_disable_ghost": True},
                        ),
                        [20],
                    ),
                ]
            )
        )
        self.assertEqual(set(proc.active_slots.keys()), {0, 1})
        self.assertFalse(proc.get_slot_state(2).active)
        self.assertIn(2, proc.free_slots)

        # Dirty slot 0 heavily: build streak, fire interrupt, enter cooldown, record layer masses
        req_states.set_telemetry(idx0, calc_mass=0.15, layer_calc_masses={8: 0.15}, mtp_kl=0.2)
        logits = _peaked_logits(3, vocab_size=64, peak_token=5, peak_val=10.0)
        _ = proc.apply(logits)  # streak -> 1 (no interrupt yet)
        s0 = proc.get_slot_state(idx0)
        self.assertEqual(s0.calc_spike_streak, 1)
        self.assertEqual(s0.interrupt_count, 0)

        out_fire = proc.apply(logits)  # streak -> 2 -> fires early-stop EOS 59 + cooldown=3
        self.assertEqual(int(out_fire[idx0].argmax().item()), 59)
        self.assertEqual(s0.last_alarm, AlarmKind.EXECUTE_CALC)
        self.assertEqual(s0.interrupt_count, 1)
        self.assertEqual(s0.cooldown_remaining, 3)

        # Also prime slot 1 with a partial fact spike streak=1
        req_states.set_telemetry(idx1, fact_mass=0.40)
        _ = proc.apply(logits)
        self.assertEqual(proc.get_slot_state(idx1).fact_spike_streak, 1)
        self.assertEqual(proc.get_slot_state(idx0).cooldown_remaining, 2)

        # Remove slot 0 and recycle the exact same slot index (0) via free list
        req_states.release(idx0)
        proc.remove_request(idx0)
        self.assertFalse(proc.get_slot_state(idx0).active)
        self.assertIn(idx0, proc.free_slots)

        recycled_idx = req_states.allocate("req-fresh")
        self.assertEqual(recycled_idx, idx0)  # Exact slot recycled!
        proc.add_request(
            recycled_idx,
            sampling_params=MockSamplingParams(request_id="req-fresh"),
            prompt_tok_ids=[7, 8, 9],
        )

        # Verify ZERO state bleed on recycled slot 0
        s_fresh = proc.get_slot_state(recycled_idx)
        self.assertIsNotNone(s_fresh)
        self.assertTrue(s_fresh.active)
        self.assertEqual(s_fresh.req_id, "req-fresh")
        self.assertEqual(s_fresh.prompt_len, 3)
        self.assertEqual(s_fresh.fact_mass, 0.0)
        self.assertEqual(s_fresh.calc_mass, 0.0)
        self.assertEqual(s_fresh.mtp_kl, 0.0)
        self.assertEqual(s_fresh.entropy, 0.0)
        self.assertEqual(s_fresh.fact_spike_streak, 0)
        self.assertEqual(s_fresh.calc_spike_streak, 0)
        self.assertEqual(s_fresh.cooldown_remaining, 0)
        self.assertEqual(s_fresh.last_alarm, AlarmKind.NONE)
        self.assertEqual(s_fresh.interrupt_count, 0)
        self.assertEqual(s_fresh.tau_fact, 0.25)
        self.assertEqual(s_fresh.tau_calc, 0.20)
        self.assertFalse(s_fresh.early_stop_on_interrupt)
        self.assertEqual(s_fresh.eos_token_id, 60)
        self.assertIsNone(s_fresh.custom_tool_token_map)
        self.assertEqual(s_fresh.layer_fact_masses, {})
        self.assertEqual(s_fresh.layer_calc_masses, {})
        self.assertNotIn(recycled_idx, proc.free_slots)

        # Old override (tau_calc=0.12) must be wiped: calc_mass=0.15 must NOT cross default 0.20
        req_states.set_telemetry(recycled_idx, calc_mass=0.15)
        req_states.set_telemetry(idx1, fact_mass=0.0)  # reset slot 1 telemetry to quiet
        out_quiet = proc.apply(logits)
        self.assertEqual(proc.get_slot_state(recycled_idx).calc_spike_streak, 0)
        self.assertEqual(proc.get_slot_state(recycled_idx).interrupt_count, 0)
        self.assertTrue(torch.equal(out_quiet, logits))

        # Test BatchUpdate SWAP between active slot 0 ("req-fresh") and active slot 1 ("req-beta")
        req_states.swap(0, 1)
        proc.update_state(MockBatchUpdate(moved=[(0, 1, MockMoveDirection.SWAP)]))
        self.assertEqual(proc.get_slot_state(0).req_id, "req-beta")
        self.assertEqual(proc.get_slot_state(1).req_id, "req-fresh")
        self.assertTrue(proc.get_slot_state(0).active)
        self.assertTrue(proc.get_slot_state(1).active)

        # Test BatchUpdate SWAP between active slot 1 ("req-fresh") and inactive slot 4
        req_states.swap(1, 4)
        proc.update_state(MockBatchUpdate(moved=[(1, 4, MockMoveDirection.SWAP)]))
        self.assertEqual(proc.get_slot_state(4).req_id, "req-fresh")
        self.assertTrue(proc.get_slot_state(4).active)
        self.assertFalse(proc.get_slot_state(1).active)
        self.assertIn(1, proc.free_slots)

        # Test BatchUpdate UNIDIRECTIONAL compaction: move active slot 4 -> slot 2 (wiping slot 4 cleanly)
        req_states.move_unidirectional(4, 2)
        proc.update_state(
            MockBatchUpdate(
                removed=[0],
                added=[(3, MockSamplingParams(request_id="req-delta"), [30, 31])],
                moved=[(4, 2, MockMoveDirection.UNIDIRECTIONAL)],
                active_batch_order=[2, 3],
            )
        )
        self.assertFalse(proc.get_slot_state(0).active)
        self.assertIn(0, proc.free_slots)
        self.assertFalse(proc.get_slot_state(4).active)
        self.assertIn(4, proc.free_slots)
        self.assertIsNone(proc.get_slot_state(4).req_id)
        self.assertTrue(proc.get_slot_state(2).active)
        self.assertEqual(proc.get_slot_state(2).req_id, "req-fresh")
        self.assertTrue(proc.get_slot_state(3).active)
        self.assertEqual(proc.get_slot_state(3).req_id, "req-delta")

        # Verify active_batch_order=[2, 3] maps row 0 -> slot 2 and row 1 -> slot 3
        req_states.set_telemetry(2, fact_mass=0.50)
        proc.ingest_subcortical_telemetry(3, calc_mass=0.0)
        batch2 = _peaked_logits(2, vocab_size=64, peak_token=5, peak_val=8.0)
        _ = proc.apply(batch2)  # streak 1 on slot 2
        out_ordered = proc.apply(batch2)  # streak 2 on slot 2 -> RETRIEVE_FACT (token 41) on row 0
        self.assertEqual(int(out_ordered[0].argmax().item()), 41)
        self.assertEqual(int(out_ordered[1].argmax().item()), 5)
        self.assertEqual(proc.get_slot_state(2).last_alarm, AlarmKind.RETRIEVE_FACT)
        self.assertEqual(proc.get_slot_state(3).last_alarm, AlarmKind.NONE)

    def test_calibrated_ghost_thresholds_loading_precedence_per_layer_and_fallbacks(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            p_explicit = td_path / "explicit_thresholds.json"
            p_config = td_path / "config_thresholds.json"
            p_env = td_path / "env_thresholds.json"
            p_bad = td_path / "corrupt.json"
            p_missing = td_path / "does_not_exist.json"

            p_explicit.write_text(
                json.dumps(
                    {
                        "tau_fact": {"4": 0.14, "12": 0.30, "20": 0.42},
                        "tau_calc": {"4": 0.11, "12": 0.24, "20": 0.36},
                        "entropy_threshold": 2.9,
                        "kl_threshold": 0.72,
                    }
                ),
                encoding="utf-8",
            )
            p_config.write_text(
                json.dumps(
                    {
                        "layers": {
                            "6": {"tau_fact": 0.19, "tau_calc": 0.16},
                            "14": {"tau_fact": 0.27, "tau_calc": 0.22},
                        },
                        "entropy_spike_threshold": 3.1,
                        "kl_ignition_threshold": 0.66,
                    }
                ),
                encoding="utf-8",
            )
            p_env.write_text(
                json.dumps(
                    {
                        "tau_fact": {"8": 0.31, "16": 0.35},
                        "tau_calc": {"8": 0.21, "16": 0.29},
                    }
                ),
                encoding="utf-8",
            )
            p_bad.write_text("{not valid json", encoding="utf-8")

            prev_env = os.environ.get(ENV_GHOST_THRESHOLDS)
            try:
                # 1. Missing file & malformed JSON fall back cleanly to defaults
                os.environ.pop(ENV_GHOST_THRESHOLDS, None)
                fb_missing = load_vllm_ghost_thresholds(thresholds_path=p_missing)
                self.assertFalse(fb_missing["loaded"])
                self.assertIsNone(fb_missing["source_path"])
                self.assertAlmostEqual(fb_missing["tau_fact"], DEFAULT_TAU_FACT)
                self.assertAlmostEqual(fb_missing["tau_calc"], DEFAULT_TAU_CALC)
                self.assertAlmostEqual(fb_missing["entropy_threshold"], DEFAULT_ENTROPY_THRESHOLD)
                self.assertAlmostEqual(fb_missing["kl_threshold"], DEFAULT_KL_THRESHOLD)

                fb_bad = load_vllm_ghost_thresholds(thresholds_path=p_bad)
                self.assertFalse(fb_bad["loaded"])
                self.assertAlmostEqual(fb_bad["tau_fact"], DEFAULT_TAU_FACT)

                # 2. Environment variable ARMSTRONG_GHOST_THRESHOLDS
                os.environ[ENV_GHOST_THRESHOLDS] = str(p_env)
                from_env = load_vllm_ghost_thresholds()
                self.assertTrue(from_env["loaded"])
                self.assertEqual(from_env["source_path"], str(p_env))
                self.assertAlmostEqual(from_env["tau_fact"], 0.33)  # median(0.31, 0.35)
                self.assertAlmostEqual(from_env["tau_calc"], 0.25)  # median(0.21, 0.29)
                self.assertEqual(from_env["per_layer_tau_fact"], {8: 0.31, 16: 0.35})

                # 3. vllm_config overrides env var
                cfg = MockVllmConfig(extra_args={"armstrong_ghost_thresholds_path": str(p_config)})
                from_cfg = load_vllm_ghost_thresholds(vllm_config=cfg)
                self.assertTrue(from_cfg["loaded"])
                self.assertEqual(from_cfg["source_path"], str(p_config))
                self.assertAlmostEqual(from_cfg["tau_fact"], 0.23)  # median(0.19, 0.27)
                self.assertAlmostEqual(from_cfg["tau_calc"], 0.19)  # median(0.16, 0.22)
                self.assertAlmostEqual(from_cfg["entropy_threshold"], 3.1)
                self.assertAlmostEqual(from_cfg["kl_threshold"], 0.66)

                # 4. Explicit thresholds_path overrides both vllm_config and env var
                from_explicit = load_vllm_ghost_thresholds(thresholds_path=p_explicit, vllm_config=cfg)
                self.assertTrue(from_explicit["loaded"])
                self.assertEqual(from_explicit["source_path"], str(p_explicit))
                self.assertAlmostEqual(from_explicit["tau_fact"], 0.30)  # median(0.14, 0.30, 0.42)
                self.assertAlmostEqual(from_explicit["tau_calc"], 0.24)  # median(0.11, 0.24, 0.36)
                self.assertAlmostEqual(from_explicit["entropy_threshold"], 2.9)
                self.assertAlmostEqual(from_explicit["kl_threshold"], 0.72)

                # 5. Per-layer threshold check inside processor.apply()
                proc = ArmstrongGhostLogitsProcessor(
                    thresholds_path=p_explicit,
                    tool_token_map={"RETRIEVE_FACT": 41, "EXECUTE_CALC": 40},
                    consecutive_spike_tokens=1,
                    cooldown_steps=0,
                )
                self.assertTrue(proc.thresholds_loaded)
                proc.add_request(0)
                # Per-request tau_fact override on slot 1 disables per-layer lookup for that slot
                proc.add_request(1, sampling_params=MockSamplingParams(extra_args={"armstrong_tau_fact": 0.50}))

                # Layer 4 tau_fact is 0.14 (< median 0.30): mass 0.18 must fire on slot 0, NOT on slot 1
                proc.ingest_subcortical_telemetry(0, layer_fact_masses={4: 0.18, 20: 0.10})
                proc.ingest_subcortical_telemetry(1, layer_fact_masses={4: 0.18, 20: 0.10})
                logits = _peaked_logits(2, vocab_size=64, peak_token=5, peak_val=9.0)
                out = proc.apply(logits)
                self.assertEqual(int(out[0].argmax().item()), 41)
                self.assertEqual(proc.get_slot_state(0).last_alarm, AlarmKind.RETRIEVE_FACT)
                self.assertEqual(int(out[1].argmax().item()), 5)
                self.assertEqual(proc.get_slot_state(1).last_alarm, AlarmKind.NONE)
            finally:
                if prev_env is None:
                    os.environ.pop(ENV_GHOST_THRESHOLDS, None)
                else:
                    os.environ[ENV_GHOST_THRESHOLDS] = prev_env

    def test_call_logit_biasing_early_stop_eos_and_copy_on_write(self):
        tool_map = {
            "EXECUTE_CALC": 40,
            "RETRIEVE_FACT": 41,
            "DUAL_GROUNDING": 42,
        }
        proc = ArmstrongGhostLogitsProcessor(
            tool_token_map=tool_map,
            interrupt_logit_bias=50.0,
            early_stop_on_interrupt=False,
            eos_token_id=62,
            consecutive_spike_tokens=1,
            cooldown_steps=0,
            tau_fact_default=0.25,
            tau_calc_default=0.20,
        )
        for idx in range(4):
            proc.add_request(idx)

        # Copy-on-write: quiet batch returns unmodified logits
        base_logits = _peaked_logits(4, vocab_size=64, peak_token=3, peak_val=10.0)
        quiet_out = proc.apply(base_logits)
        self.assertIs(quiet_out, base_logits)

        # Trigger EXECUTE_CALC (slot 0), RETRIEVE_FACT (slot 1), DUAL_GROUNDING (slot 2), quiet (slot 3)
        proc.ingest_subcortical_telemetry(0, calc_mass=0.35, fact_mass=0.05)
        proc.ingest_subcortical_telemetry(1, calc_mass=0.05, fact_mass=0.40)
        proc.ingest_subcortical_telemetry(2, calc_mass=0.35, fact_mass=0.40)
        proc.ingest_subcortical_telemetry(3, calc_mass=0.05, fact_mass=0.05)

        orig_snapshot = base_logits.clone()
        biased = proc(base_logits)  # also tests __call__ alias
        self.assertTrue(torch.equal(base_logits, orig_snapshot))  # Input never mutated in-place
        self.assertIsNot(biased, base_logits)

        self.assertEqual(int(biased[0].argmax().item()), 40)
        self.assertAlmostEqual(float(biased[0, 40].item()), 50.0, places=4)
        self.assertEqual(proc.get_slot_state(0).last_alarm, AlarmKind.EXECUTE_CALC)

        self.assertEqual(int(biased[1].argmax().item()), 41)
        self.assertAlmostEqual(float(biased[1, 41].item()), 50.0, places=4)
        self.assertEqual(proc.get_slot_state(1).last_alarm, AlarmKind.RETRIEVE_FACT)

        self.assertEqual(int(biased[2].argmax().item()), 42)
        self.assertAlmostEqual(float(biased[2, 42].item()), 50.0, places=4)
        self.assertEqual(proc.get_slot_state(2).last_alarm, AlarmKind.DUAL_GROUNDING)

        self.assertEqual(int(biased[3].argmax().item()), 3)
        self.assertEqual(proc.get_slot_state(3).last_alarm, AlarmKind.NONE)

        # DUAL_GROUNDING fallback when explicit DUAL_GROUNDING key is omitted -> boosts both fact & calc tokens
        proc_dual_fb = ArmstrongGhostLogitsProcessor(
            tool_token_map={"EXECUTE_CALC": 40, "RETRIEVE_FACT": 41},
            interrupt_logit_bias=30.0,
            cooldown_steps=0,
        )
        proc_dual_fb.add_request(0)
        proc_dual_fb.ingest_subcortical_telemetry(0, fact_mass=0.50, calc_mass=0.50)
        dual_out = proc_dual_fb.apply(_peaked_logits(1, vocab_size=64, peak_token=2, peak_val=5.0))
        self.assertAlmostEqual(float(dual_out[0, 40].item()), 30.0, places=4)
        self.assertAlmostEqual(float(dual_out[0, 41].item()), 30.0, places=4)

        # Global early_stop_on_interrupt=True vs per-request override (False & custom EOS)
        proc_eos = ArmstrongGhostLogitsProcessor(
            tool_token_map=tool_map,
            interrupt_logit_bias=50.0,
            early_stop_on_interrupt=True,
            eos_token_id=62,
            cooldown_steps=0,
        )
        proc_eos.add_request(0)  # inherits global early_stop=True, eos=62
        proc_eos.add_request(
            1,
            sampling_params=MockSamplingParams(
                extra_args={"armstrong_early_stop": True, "armstrong_eos_token_id": 63}
            ),
        )
        proc_eos.add_request(
            2,
            sampling_params=MockSamplingParams(extra_args={"armstrong_early_stop": False}),
        )
        for idx in range(3):
            proc_eos.ingest_subcortical_telemetry(idx, calc_mass=0.45)

        high_peak = _peaked_logits(3, vocab_size=64, peak_token=7, peak_val=42.0)
        eos_out = proc_eos.apply(high_peak)
        # Slot 0: deterministic EOS 62 set to max(row) + bias = 42.0 + 50.0 = 92.0
        self.assertEqual(int(eos_out[0].argmax().item()), 62)
        self.assertAlmostEqual(float(eos_out[0, 62].item()), 92.0, places=4)
        # Slot 1: per-request EOS 63 set to 92.0
        self.assertEqual(int(eos_out[1].argmax().item()), 63)
        self.assertAlmostEqual(float(eos_out[1, 63].item()), 92.0, places=4)
        # Slot 2: per-request early_stop=False -> biases <CALL:CALC> token 40 to +50.0 (beats peak 42.0)
        self.assertEqual(int(eos_out[2].argmax().item()), 40)
        self.assertAlmostEqual(float(eos_out[2, 40].item()), 50.0, places=4)

    def test_consecutive_spike_tokens_cooldown_and_req_states_autopull(self):
        # Test sequence-style req_states as well as auto-activation of unseen slots
        seq_req_states: List[Dict[str, Any]] = [
            {"fact_mass": 0.0, "calc_mass": 0.0, "mtp_kl": 0.0},
        ]
        proc = ArmstrongGhostLogitsProcessor(
            req_states=seq_req_states,
            tool_token_map={"RETRIEVE_FACT": 41},
            interrupt_logit_bias=50.0,
            consecutive_spike_tokens=2,
            cooldown_steps=2,
            tau_fact_default=0.22,
        )
        logits = _peaked_logits(1, vocab_size=64, peak_token=4, peak_val=10.0)

        # Unseen slot 0 auto-activates from req_states[0]
        _ = proc.apply(logits)
        self.assertIn(0, proc.active_slots)

        # 1 spike followed by a quiet token resets streak to 0 (no false fire)
        seq_req_states[0]["fact_mass"] = 0.40
        out1 = proc.apply(logits)
        self.assertEqual(int(out1[0].argmax().item()), 4)
        self.assertEqual(proc.get_slot_state(0).fact_spike_streak, 1)

        seq_req_states[0]["fact_mass"] = 0.05
        out2 = proc.apply(logits)
        self.assertEqual(int(out2[0].argmax().item()), 4)
        self.assertEqual(proc.get_slot_state(0).fact_spike_streak, 0)

        # 2 consecutive spikes fire on step 2, then suppress for 2 cooldown steps
        seq_req_states[0]["fact_mass"] = 0.40
        out3 = proc.apply(logits)  # streak 1
        self.assertEqual(int(out3[0].argmax().item()), 4)
        out4 = proc.apply(logits)  # streak 2 -> FIRE, cooldown=2
        self.assertEqual(int(out4[0].argmax().item()), 41)
        self.assertEqual(proc.get_slot_state(0).interrupt_count, 1)
        self.assertEqual(proc.get_slot_state(0).cooldown_remaining, 2)

        # Cooldown steps (even with high mass): suppressed
        out5 = proc.apply(logits)  # cooldown 2 -> 1
        self.assertEqual(int(out5[0].argmax().item()), 4)
        self.assertEqual(proc.get_slot_state(0).cooldown_remaining, 1)

        out6 = proc.apply(logits)  # cooldown 1 -> 0
        self.assertEqual(int(out6[0].argmax().item()), 4)
        self.assertEqual(proc.get_slot_state(0).cooldown_remaining, 0)

        # Note: streak accumulated during cooldown (2 spikes while cooling), so next active step fires!
        out7 = proc.apply(logits)
        self.assertEqual(int(out7[0].argmax().item()), 41)
        self.assertEqual(proc.get_slot_state(0).interrupt_count, 2)

    def test_speculative_mtp_kl_bridge_and_combined_free_energy_surprise(self):
        tool_map = {"EXECUTE_CALC": 40, "RETRIEVE_FACT": 41, "DUAL_GROUNDING": 42}
        proc = ArmstrongGhostLogitsProcessor(
            tool_token_map=tool_map,
            interrupt_logit_bias=50.0,
            consecutive_spike_tokens=1,
            cooldown_steps=0,
            tau_fact_default=0.50,
            tau_calc_default=0.50,
            entropy_threshold=3.4,
            kl_threshold=0.85,
        )
        for idx in range(5):
            proc.add_request(idx)

        # 1. Direct speculative MTP KL crossing (ghost masses below tau=0.50)
        # Slot 0: calc_mass > fact_mass > 0 -> EXECUTE_CALC
        proc.ingest_subcortical_telemetry(0, mtp_kl=0.95, calc_mass=0.12, fact_mass=0.04)
        # Slot 1: fact_mass > calc_mass > 0 -> RETRIEVE_FACT
        proc.ingest_subcortical_telemetry(1, mtp_kl=0.95, calc_mass=0.04, fact_mass=0.12)
        # Slot 2: zero/tied masses -> DUAL_GROUNDING
        proc.ingest_subcortical_telemetry(2, mtp_kl=0.95, calc_mass=0.0, fact_mass=0.0)
        # Slot 3: moderate KL (0.65 < 0.85) + HIGH entropy (uniform over vocab=128 -> H=ln(128)~4.85 >= 3.4)
        # surprise = 0.6*(0.65/0.85) + 0.4*(4.852/3.4) = 0.459 + 0.571 = 1.03 >= 1.0 -> fires!
        proc.ingest_subcortical_telemetry(3, mtp_kl=0.65, calc_mass=0.02, fact_mass=0.10)
        # Slot 4: same moderate KL (0.65 < 0.85) + LOW entropy (peaked logits) -> must NOT fire!
        proc.ingest_subcortical_telemetry(4, mtp_kl=0.65, calc_mass=0.02, fact_mass=0.10)

        logits = _peaked_logits(5, vocab_size=128, peak_token=3, peak_val=15.0)
        logits[3].zero_()  # Uniform distribution on row 3 -> H = ln(128) ≈ 4.852 >= 3.4

        out = proc.apply(logits)
        self.assertEqual(int(out[0].argmax().item()), 40)
        self.assertEqual(proc.get_slot_state(0).last_alarm, AlarmKind.EXECUTE_CALC)

        self.assertEqual(int(out[1].argmax().item()), 41)
        self.assertEqual(proc.get_slot_state(1).last_alarm, AlarmKind.RETRIEVE_FACT)

        self.assertEqual(int(out[2].argmax().item()), 42)
        self.assertEqual(proc.get_slot_state(2).last_alarm, AlarmKind.DUAL_GROUNDING)

        self.assertGreater(proc.get_slot_state(3).entropy, 4.5)
        self.assertEqual(int(out[3].argmax().item()), 41)
        self.assertEqual(proc.get_slot_state(3).last_alarm, AlarmKind.RETRIEVE_FACT)

        self.assertLess(proc.get_slot_state(4).entropy, 0.1)
        self.assertEqual(int(out[4].argmax().item()), 3)
        self.assertEqual(proc.get_slot_state(4).last_alarm, AlarmKind.NONE)

        # 2. Verify 1D logits input also works seamlessly
        proc_1d = ArmstrongGhostLogitsProcessor(
            tool_token_map={"DUAL_GROUNDING": 42},
            interrupt_logit_bias=50.0,
            kl_threshold=0.50,
            cooldown_steps=0,
        )
        proc_1d.add_request(0)
        proc_1d.ingest_subcortical_telemetry(0, mtp_kl=0.75)
        vec = torch.zeros(64, dtype=torch.float32)
        vec[1] = 8.0
        out_1d = proc_1d.apply(vec)
        self.assertEqual(out_1d.ndim, 1)
        self.assertEqual(int(out_1d.argmax().item()), 42)


if __name__ == "__main__":
    unittest.main()
