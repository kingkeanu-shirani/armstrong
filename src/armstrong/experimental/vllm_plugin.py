from __future__ import annotations

from dataclasses import dataclass, field
import importlib.metadata
import json
import math
import os
from pathlib import Path
from statistics import median
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Type, Union

import torch
import torch.nn.functional as F

# Pre-initialize cortex.chap_surgery before subcortical to avoid the pre-existing
# subcortical -> cortex.cale_mask_runtime -> subcortical.acc_ghost_monitor cycle on fresh import.
import armstrong.cortex.chap_surgery as _cortex_chap_bootstrap  # noqa: F401
from armstrong.subcortical.acc_ghost_monitor import AlarmKind
from armstrong.subcortical.roc_calibration import load_calibrated_thresholds

ENV_GHOST_THRESHOLDS = "ARMSTRONG_GHOST_THRESHOLDS"
VLLM_ENTRYPOINT_GROUP = "vllm.logits_processors"
VLLM_ENTRYPOINT_NAME = "armstrong_ghost"
VLLM_ENTRYPOINT_VALUE = "armstrong.experimental.vllm_plugin:ArmstrongGhostLogitsProcessor"

DEFAULT_TAU_FACT = 0.22
DEFAULT_TAU_CALC = 0.18
DEFAULT_ENTROPY_THRESHOLD = 3.4
DEFAULT_KL_THRESHOLD = 0.85

_DEVICE_PREFIXES = ("cpu", "cuda", "mps", "xpu", "npu", "hpu", "meta", "vulkan", "privateuseone")


class VllmV1LogitsProcessorBase:
    """
    CPU-safe fallback base class matching vLLM V1's `LogitsProcessor` contract
    (`vllm.v1.sample.logits_processor.LogitsProcessor`).

    Used automatically whenever `vllm` is not installed or unavailable in the runtime environment.
    """

    def __init__(
        self,
        vllm_config: Any = None,
        device: Any = None,
        is_pin_memory: bool = False,
    ) -> None:
        self.vllm_config = vllm_config
        self.device = device
        self.is_pin_memory = bool(is_pin_memory)

    @classmethod
    def is_argmax_invariant(cls) -> bool:
        return True

    def update_state(self, batch_update: Any) -> None:
        return None

    def apply(self, logits: torch.Tensor) -> torch.Tensor:
        return logits

    def __call__(self, logits: torch.Tensor) -> torch.Tensor:
        return self.apply(logits)


try:
    from vllm.v1.sample.logits_processor import (  # type: ignore[import-not-found]
        LogitsProcessor as _LiveVllmLogitsProcessor,
    )

    VLLM_AVAILABLE: bool = True
    VllmLogitsProcessorBase: Type[Any] = _LiveVllmLogitsProcessor
except Exception:
    VLLM_AVAILABLE = False
    VllmLogitsProcessorBase = VllmV1LogitsProcessorBase


def _looks_like_device(obj: Any) -> bool:
    if isinstance(obj, torch.device):
        return True
    if isinstance(obj, str):
        low = obj.strip().lower()
        return low in _DEVICE_PREFIXES or any(low.startswith(f"{p}:") for p in _DEVICE_PREFIXES)
    return False


def _extract_attr_or_key(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _extract_thresholds_path_from_vllm_config(vllm_config: Any) -> Optional[str]:
    if vllm_config is None:
        return None
    candidate_keys = ("armstrong_ghost_thresholds_path", "ghost_thresholds_path", "thresholds_path")
    containers: List[Any] = [vllm_config]
    for nested_key in ("extra_args", "additional_config", "model_config", "scheduler_config"):
        nested = _extract_attr_or_key(vllm_config, nested_key)
        if nested is not None:
            containers.append(nested)
            for sub_key in ("extra_args", "additional_config", "hf_overrides"):
                sub = _extract_attr_or_key(nested, sub_key)
                if sub is not None:
                    containers.append(sub)

    for container in containers:
        for key in candidate_keys:
            val = _extract_attr_or_key(container, key)
            if isinstance(val, (str, Path)) and str(val).strip():
                return str(val).strip()
    return None


def _extract_eos_from_vllm_config(vllm_config: Any) -> Optional[int]:
    if vllm_config is None:
        return None
    containers = [
        vllm_config,
        _extract_attr_or_key(vllm_config, "model_config"),
        _extract_attr_or_key(_extract_attr_or_key(vllm_config, "model_config"), "hf_config"),
    ]
    for container in containers:
        val = _extract_attr_or_key(container, "eos_token_id")
        if isinstance(val, int) and not isinstance(val, bool):
            return val
        if isinstance(val, (list, tuple)) and val and isinstance(val[0], int):
            return int(val[0])
    return None


def _aggregate_layer_thresholds(values: Sequence[float], mode: str, fallback: float) -> float:
    finite = [float(v) for v in values if math.isfinite(float(v))]
    if not finite:
        return float(fallback)
    if mode == "mean":
        return float(sum(finite) / len(finite))
    if mode == "min":
        return float(min(finite))
    if mode == "max":
        return float(max(finite))
    return float(median(finite))


def load_vllm_ghost_thresholds(
    thresholds_path: Optional[Union[str, Path]] = None,
    *,
    vllm_config: Any = None,
    tau_fact_default: float = DEFAULT_TAU_FACT,
    tau_calc_default: float = DEFAULT_TAU_CALC,
    entropy_threshold: float = DEFAULT_ENTROPY_THRESHOLD,
    kl_threshold: float = DEFAULT_KL_THRESHOLD,
    aggregation: str = "median",
) -> Dict[str, Any]:
    """
    Loads calibrated per-layer and aggregate Ghost-Receptor thresholds from
    `calibrated_ghost_thresholds.json`.

    Resolution priority:
      1. Explicit `thresholds_path`
      2. `vllm_config` attribute / `extra_args` (`armstrong_ghost_thresholds_path` or `ghost_thresholds_path`)
      3. Environment variable `ARMSTRONG_GHOST_THRESHOLDS`

    Reuses `armstrong.subcortical.roc_calibration.load_calibrated_thresholds` when a readable
    threshold artifact exists, aggregating per-layer tables conservatively via `median` (default)
    or `mean`. Falls back cleanly to defaults when the file is missing or unreadable.
    """
    resolved_path: Optional[Path] = None
    if thresholds_path is not None and str(thresholds_path).strip():
        resolved_path = Path(thresholds_path)
    else:
        cfg_path = _extract_thresholds_path_from_vllm_config(vllm_config)
        if cfg_path:
            resolved_path = Path(cfg_path)
        else:
            env_path = os.environ.get(ENV_GHOST_THRESHOLDS, "").strip()
            if env_path:
                resolved_path = Path(env_path)

    result: Dict[str, Any] = {
        "tau_fact": float(tau_fact_default),
        "tau_calc": float(tau_calc_default),
        "per_layer_tau_fact": {},
        "per_layer_tau_calc": {},
        "entropy_threshold": float(entropy_threshold),
        "kl_threshold": float(kl_threshold),
        "source_path": None,
        "loaded": False,
    }

    if resolved_path is None or not resolved_path.is_file():
        return result

    try:
        payload = load_calibrated_thresholds(resolved_path)
    except (OSError, json.JSONDecodeError, ValueError, TypeError):
        return result

    if not isinstance(payload, Mapping):
        return result

    per_layer_fact: Dict[int, float] = {}
    per_layer_calc: Dict[int, float] = {}

    raw_fact = payload.get("tau_fact")
    if isinstance(raw_fact, Mapping):
        for k, v in raw_fact.items():
            try:
                fv = float(v)
                if math.isfinite(fv):
                    per_layer_fact[int(k)] = fv
            except (ValueError, TypeError):
                continue
    elif isinstance(raw_fact, (int, float)) and not isinstance(raw_fact, bool):
        fv = float(raw_fact)
        if math.isfinite(fv):
            result["tau_fact"] = fv

    raw_calc = payload.get("tau_calc")
    if isinstance(raw_calc, Mapping):
        for k, v in raw_calc.items():
            try:
                fv = float(v)
                if math.isfinite(fv):
                    per_layer_calc[int(k)] = fv
            except (ValueError, TypeError):
                continue
    elif isinstance(raw_calc, (int, float)) and not isinstance(raw_calc, bool):
        fv = float(raw_calc)
        if math.isfinite(fv):
            result["tau_calc"] = fv

    # Fallback extraction from detailed `layers` table if top-level maps were omitted
    raw_layers = payload.get("layers")
    if isinstance(raw_layers, Mapping):
        for k, entry in raw_layers.items():
            if not isinstance(entry, Mapping):
                continue
            try:
                l_idx = int(k)
            except (ValueError, TypeError):
                continue
            if l_idx not in per_layer_fact and "tau_fact" in entry:
                try:
                    fv = float(entry["tau_fact"])
                    if math.isfinite(fv):
                        per_layer_fact[l_idx] = fv
                except (ValueError, TypeError):
                    pass
            if l_idx not in per_layer_calc and "tau_calc" in entry:
                try:
                    fv = float(entry["tau_calc"])
                    if math.isfinite(fv):
                        per_layer_calc[l_idx] = fv
                except (ValueError, TypeError):
                    pass

    if per_layer_fact:
        result["per_layer_tau_fact"] = per_layer_fact
        result["tau_fact"] = _aggregate_layer_thresholds(
            list(per_layer_fact.values()), aggregation, tau_fact_default
        )
    if per_layer_calc:
        result["per_layer_tau_calc"] = per_layer_calc
        result["tau_calc"] = _aggregate_layer_thresholds(
            list(per_layer_calc.values()), aggregation, tau_calc_default
        )

    for ent_key in ("entropy_threshold", "entropy_spike_threshold"):
        val = payload.get(ent_key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
            result["entropy_threshold"] = float(val)
            break

    for kl_key in ("kl_threshold", "kl_ignition_threshold"):
        val = payload.get(kl_key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
            result["kl_threshold"] = float(val)
            break

    result["source_path"] = str(resolved_path)
    result["loaded"] = True
    return result


def _coerce_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    if isinstance(val, torch.Tensor):
        if val.numel() == 0:
            return None
        fval = float(val.detach().reshape(-1)[-1].item())
    elif isinstance(val, (int, float)) and not isinstance(val, bool):
        fval = float(val)
    else:
        try:
            fval = float(val)
        except (ValueError, TypeError):
            return None
    return fval if math.isfinite(fval) else None


def _coerce_layer_masses(raw: Any) -> Optional[Dict[int, float]]:
    if raw is None or not isinstance(raw, Mapping):
        return None
    parsed: Dict[int, float] = {}
    for k, v in raw.items():
        try:
            l_idx = int(k)
        except (ValueError, TypeError):
            continue
        fv = _coerce_float(v)
        if fv is not None:
            parsed[l_idx] = fv
    return parsed


def _normalize_tool_token_map(raw: Optional[Mapping[Any, Any]]) -> Dict[str, Union[int, List[int]]]:
    if not raw:
        return {}
    out: Dict[str, Union[int, List[int]]] = {}
    for k, v in raw.items():
        key = k.value if isinstance(k, AlarmKind) else str(k)
        if isinstance(v, int) and not isinstance(v, bool):
            out[key] = int(v)
        elif isinstance(v, Sequence) and not isinstance(v, (str, bytes)):
            tids = [int(t) for t in v if isinstance(t, int) and not isinstance(t, bool)]
            if tids:
                out[key] = tids
    return out


def _is_swap_direction(direction: Any) -> bool:
    if direction is None:
        return False
    if isinstance(direction, bool):
        return direction
    if isinstance(direction, int):
        return direction == 1
    if isinstance(direction, str):
        return direction.strip().upper() in ("SWAP", "BIDIRECTIONAL", "EXCHANGE")
    name = getattr(direction, "name", None)
    if isinstance(name, str):
        return name.strip().upper() in ("SWAP", "BIDIRECTIONAL", "EXCHANGE")
    value = getattr(direction, "value", None)
    if value is not None and value is not direction:
        return _is_swap_direction(value)
    return False


@dataclass
class GhostSlotState:
    """Per-request slot state for vLLM V1 Ghost-Receptor nociceptive logit interception."""

    active: bool = False
    req_id: Optional[str] = None
    fact_mass: float = 0.0
    calc_mass: float = 0.0
    mtp_kl: float = 0.0
    entropy: float = 0.0
    fact_spike_streak: int = 0
    calc_spike_streak: int = 0
    cooldown_remaining: int = 0
    last_alarm: AlarmKind = AlarmKind.NONE
    interrupt_count: int = 0
    tau_fact: float = DEFAULT_TAU_FACT
    tau_calc: float = DEFAULT_TAU_CALC
    early_stop_on_interrupt: bool = False
    eos_token_id: Optional[int] = None
    prompt_len: int = 0
    pending_telemetry_version: int = 0
    custom_tool_token_map: Optional[Dict[str, int]] = None
    layer_fact_masses: Dict[int, float] = field(default_factory=dict)
    layer_calc_masses: Dict[int, float] = field(default_factory=dict)


class ArmstrongGhostLogitsProcessor(VllmLogitsProcessorBase):
    """
    vLLM V1 / Model Runner V2 custom `LogitsProcessor` bridging Armstrong's
    ACC Ghost-Receptor Nociception and `NEXTN` MTP Free-Energy surprise directly
    into continuous-batch decoding.

    When an active request slot crosses its calibrated Ghost-Receptor threshold
    (`tau_fact` / `tau_calc`, aggregate or per-layer) or speculative MTP KL
    divergence (`kl_threshold`) outside cooldown:
      - In `early_stop_on_interrupt` mode (with a valid `eos_token_id`): forces
        deterministic argmax EOS stop (`max(row) + interrupt_logit_bias`) for
        external MCP tool interception.
      - Otherwise: biases matching `<CALL:...>` tool token ID(s) from
        `tool_token_map` (falling back to `eos_token_id` if unmapped) by
        `+interrupt_logit_bias`.
    """

    def __init__(
        self,
        vllm_config: Any = None,
        req_states: Any = None,
        *args: Any,
        device: Any = None,
        is_pin_memory: bool = False,
        thresholds_path: Optional[Union[str, Path]] = None,
        tool_token_map: Optional[Dict[str, int]] = None,
        interrupt_logit_bias: float = 50.0,
        early_stop_on_interrupt: bool = False,
        eos_token_id: Optional[int] = None,
        consecutive_spike_tokens: int = 1,
        cooldown_steps: int = 2,
        tau_fact_default: float = DEFAULT_TAU_FACT,
        tau_calc_default: float = DEFAULT_TAU_CALC,
        entropy_threshold: float = DEFAULT_ENTROPY_THRESHOLD,
        kl_threshold: float = DEFAULT_KL_THRESHOLD,
    ) -> None:
        if len(args) > 1:
            raise TypeError(
                f"ArmstrongGhostLogitsProcessor.__init__() takes at most 3 positional arguments "
                f"(vllm_config, req_states/device, is_pin_memory), got {2 + len(args)}."
            )

        # Support vLLM V1 positional signature: (vllm_config, device, is_pin_memory)
        if len(args) == 1:
            is_pin_memory = bool(args[0])
            if device is None and req_states is not None:
                device = req_states
                req_states = None
        elif device is None and _looks_like_device(req_states):
            device = req_states
            req_states = None

        if VllmLogitsProcessorBase is VllmV1LogitsProcessorBase:
            VllmV1LogitsProcessorBase.__init__(
                self,
                vllm_config=vllm_config,
                device=device,
                is_pin_memory=bool(is_pin_memory),
            )
        else:
            self.vllm_config = vllm_config
            self.device = device
            self.is_pin_memory = bool(is_pin_memory)

        self.req_states = req_states
        self.interrupt_logit_bias = float(interrupt_logit_bias)
        self.early_stop_on_interrupt = bool(early_stop_on_interrupt)
        self.eos_token_id: Optional[int] = (
            int(eos_token_id)
            if eos_token_id is not None
            else _extract_eos_from_vllm_config(vllm_config)
        )
        self.consecutive_spike_tokens = max(1, int(consecutive_spike_tokens))
        self.cooldown_steps = max(0, int(cooldown_steps))
        self.tool_token_map: Dict[str, Union[int, List[int]]] = _normalize_tool_token_map(tool_token_map)

        loaded = load_vllm_ghost_thresholds(
            thresholds_path=thresholds_path,
            vllm_config=vllm_config,
            tau_fact_default=tau_fact_default,
            tau_calc_default=tau_calc_default,
            entropy_threshold=entropy_threshold,
            kl_threshold=kl_threshold,
        )
        self.tau_fact_default: float = float(loaded["tau_fact"])
        self.tau_calc_default: float = float(loaded["tau_calc"])
        self.per_layer_tau_fact: Dict[int, float] = dict(loaded["per_layer_tau_fact"])
        self.per_layer_tau_calc: Dict[int, float] = dict(loaded["per_layer_tau_calc"])
        self.entropy_threshold: float = float(loaded["entropy_threshold"])
        self.kl_threshold: float = float(loaded["kl_threshold"])
        self.thresholds_source_path: Optional[str] = loaded["source_path"]
        self.thresholds_loaded: bool = bool(loaded["loaded"])

        self.slots: Dict[int, GhostSlotState] = {}
        self.free_slots: List[int] = []
        self.active_batch_order: Optional[List[int]] = None
        self._slot_tau_fact_overridden: Dict[int, bool] = {}
        self._slot_tau_calc_overridden: Dict[int, bool] = {}

    @classmethod
    def is_argmax_invariant(cls) -> bool:
        """Returns False because nociceptive interrupts bias `<CALL:...>` / EOS logits."""
        return False

    def _new_inactive_slot(self) -> GhostSlotState:
        return GhostSlotState(
            active=False,
            req_id=None,
            fact_mass=0.0,
            calc_mass=0.0,
            mtp_kl=0.0,
            entropy=0.0,
            fact_spike_streak=0,
            calc_spike_streak=0,
            cooldown_remaining=0,
            last_alarm=AlarmKind.NONE,
            interrupt_count=0,
            tau_fact=self.tau_fact_default,
            tau_calc=self.tau_calc_default,
            early_stop_on_interrupt=self.early_stop_on_interrupt,
            eos_token_id=self.eos_token_id,
            prompt_len=0,
            pending_telemetry_version=0,
            custom_tool_token_map=None,
        )

    def _mark_free_slot(self, req_idx: int) -> None:
        if req_idx not in self.free_slots:
            self.free_slots.append(req_idx)

    def _discard_free_slot(self, req_idx: int) -> None:
        if req_idx in self.free_slots:
            self.free_slots.remove(req_idx)

    @property
    def active_slots(self) -> Dict[int, GhostSlotState]:
        """Returns a mapping of currently active slot indices to their `GhostSlotState`."""
        return {idx: slot for idx, slot in self.slots.items() if slot.active}

    def get_slot_state(self, req_idx: int) -> Optional[GhostSlotState]:
        return self.slots.get(int(req_idx))

    @staticmethod
    def _extract_sampling_extra_args(sampling_params: Any) -> Dict[str, Any]:
        if sampling_params is None:
            return {}
        if isinstance(sampling_params, Mapping):
            nested = sampling_params.get("extra_args")
            if isinstance(nested, Mapping):
                merged = dict(sampling_params)
                merged.update(nested)
                return merged
            return dict(sampling_params)
        nested = getattr(sampling_params, "extra_args", None)
        if isinstance(nested, Mapping):
            return dict(nested)
        return {}

    def add_request(
        self,
        req_idx: int,
        sampling_params: Any = None,
        prompt_tok_ids: Optional[Sequence[int]] = None,
    ) -> bool:
        """
        Allocates or re-initializes `req_idx` with a brand-new `GhostSlotState`,
        guaranteeing zero state bleed from any previous occupant of `req_idx`.
        """
        idx = int(req_idx)
        extra = self._extract_sampling_extra_args(sampling_params)

        if bool(extra.get("armstrong_disable_ghost", False)):
            self.slots[idx] = self._new_inactive_slot()
            self._slot_tau_fact_overridden[idx] = False
            self._slot_tau_calc_overridden[idx] = False
            self._mark_free_slot(idx)
            return False

        tau_fact_override = extra.get("armstrong_tau_fact")
        tau_calc_override = extra.get("armstrong_tau_calc")
        has_tau_fact_override = tau_fact_override is not None
        has_tau_calc_override = tau_calc_override is not None

        tau_fact = float(tau_fact_override) if has_tau_fact_override else self.tau_fact_default
        tau_calc = float(tau_calc_override) if has_tau_calc_override else self.tau_calc_default

        early_stop_raw = extra.get("armstrong_early_stop")
        early_stop = self.early_stop_on_interrupt if early_stop_raw is None else bool(early_stop_raw)

        eos_raw = extra.get("armstrong_eos_token_id")
        if eos_raw is not None:
            slot_eos: Optional[int] = int(eos_raw)
        elif self.eos_token_id is not None:
            slot_eos = self.eos_token_id
        else:
            stop_ids = _extract_attr_or_key(sampling_params, "stop_token_ids")
            if isinstance(stop_ids, Sequence) and not isinstance(stop_ids, (str, bytes)) and stop_ids:
                first_stop = stop_ids[0]
                slot_eos = int(first_stop) if isinstance(first_stop, int) else None
            else:
                slot_eos = None

        raw_custom_map = extra.get("armstrong_tool_token_map")
        custom_map: Optional[Dict[str, int]] = None
        if isinstance(raw_custom_map, Mapping):
            custom_map = {
                (k.value if isinstance(k, AlarmKind) else str(k)): int(v)
                for k, v in raw_custom_map.items()
                if isinstance(v, int) and not isinstance(v, bool)
            }

        req_id_raw = extra.get("armstrong_req_id")
        if req_id_raw is None:
            req_id_raw = _extract_attr_or_key(sampling_params, "request_id")
        req_id = str(req_id_raw) if req_id_raw is not None else None

        prompt_len = len(prompt_tok_ids) if prompt_tok_ids is not None else 0

        self.slots[idx] = GhostSlotState(
            active=True,
            req_id=req_id,
            fact_mass=0.0,
            calc_mass=0.0,
            mtp_kl=0.0,
            entropy=0.0,
            fact_spike_streak=0,
            calc_spike_streak=0,
            cooldown_remaining=0,
            last_alarm=AlarmKind.NONE,
            interrupt_count=0,
            tau_fact=tau_fact,
            tau_calc=tau_calc,
            early_stop_on_interrupt=early_stop,
            eos_token_id=slot_eos,
            prompt_len=prompt_len,
            pending_telemetry_version=0,
            custom_tool_token_map=custom_map,
        )
        self._slot_tau_fact_overridden[idx] = has_tau_fact_override
        self._slot_tau_calc_overridden[idx] = has_tau_calc_override
        self._discard_free_slot(idx)
        return True

    def remove_request(self, req_idx: int) -> None:
        """Clears and releases slot `req_idx` back to the free list with full state reset."""
        idx = int(req_idx)
        self.slots[idx] = self._new_inactive_slot()
        self._slot_tau_fact_overridden.pop(idx, None)
        self._slot_tau_calc_overridden.pop(idx, None)
        self._mark_free_slot(idx)

    def _move_slot(self, src_idx: int, dst_idx: int, swap: bool) -> None:
        if src_idx == dst_idx:
            return
        if swap:
            src_slot = self.slots.get(src_idx)
            dst_slot = self.slots.get(dst_idx)
            src_f_ov = self._slot_tau_fact_overridden.pop(src_idx, False)
            src_c_ov = self._slot_tau_calc_overridden.pop(src_idx, False)
            dst_f_ov = self._slot_tau_fact_overridden.pop(dst_idx, False)
            dst_c_ov = self._slot_tau_calc_overridden.pop(dst_idx, False)

            if src_slot is not None and src_slot.active:
                self.slots[dst_idx] = src_slot
                self._slot_tau_fact_overridden[dst_idx] = src_f_ov
                self._slot_tau_calc_overridden[dst_idx] = src_c_ov
                self._discard_free_slot(dst_idx)
            else:
                self.slots[dst_idx] = self._new_inactive_slot()
                self._mark_free_slot(dst_idx)

            if dst_slot is not None and dst_slot.active:
                self.slots[src_idx] = dst_slot
                self._slot_tau_fact_overridden[src_idx] = dst_f_ov
                self._slot_tau_calc_overridden[src_idx] = dst_c_ov
                self._discard_free_slot(src_idx)
            else:
                self.slots[src_idx] = self._new_inactive_slot()
                self._mark_free_slot(src_idx)
            return

        # Unidirectional move: src -> dst, then cleanly reset src
        src_slot = self.slots.get(src_idx)
        src_f_ov = self._slot_tau_fact_overridden.pop(src_idx, False)
        src_c_ov = self._slot_tau_calc_overridden.pop(src_idx, False)

        if src_slot is not None and src_slot.active:
            self.slots[dst_idx] = src_slot
            self._slot_tau_fact_overridden[dst_idx] = src_f_ov
            self._slot_tau_calc_overridden[dst_idx] = src_c_ov
            self._discard_free_slot(dst_idx)
        else:
            self.slots[dst_idx] = self._new_inactive_slot()
            self._slot_tau_fact_overridden.pop(dst_idx, None)
            self._slot_tau_calc_overridden.pop(dst_idx, None)
            self._mark_free_slot(dst_idx)

        self.slots[src_idx] = self._new_inactive_slot()
        self._mark_free_slot(src_idx)

    def update_state(self, batch_update: Any) -> None:
        """
        Applies a vLLM V1 `BatchUpdate` (object or dict) in strict contract order:
          1. `removed` -> `remove_request(idx)`
          2. `added`   -> `add_request(idx, sampling_params, prompt_tok_ids)`
          3. `moved`   -> swap or unidirectional slot transfer with zero state bleed
        """
        if batch_update is None:
            return

        removed = _extract_attr_or_key(batch_update, "removed") or ()
        added = _extract_attr_or_key(batch_update, "added") or ()
        moved = _extract_attr_or_key(batch_update, "moved") or ()

        for req_idx in removed:
            self.remove_request(int(req_idx))

        for entry in added:
            if isinstance(entry, Mapping):
                idx = entry.get("req_idx", entry.get("idx", entry.get("index")))
                if idx is None:
                    continue
                self.add_request(
                    int(idx),
                    sampling_params=entry.get("sampling_params"),
                    prompt_tok_ids=entry.get("prompt_tok_ids"),
                )
            elif isinstance(entry, (tuple, list)):
                if len(entry) == 0:
                    continue
                idx = int(entry[0])
                sp = entry[1] if len(entry) >= 2 else None
                prompt_ids = entry[2] if len(entry) >= 3 else None
                self.add_request(idx, sampling_params=sp, prompt_tok_ids=prompt_ids)
            elif isinstance(entry, int):
                self.add_request(int(entry))

        for move_entry in moved:
            if isinstance(move_entry, Mapping):
                src = int(move_entry["src"])
                dst = int(move_entry["dst"])
                direction = move_entry.get("direction", move_entry.get("directionality"))
                self._move_slot(src, dst, swap=_is_swap_direction(direction))
            elif isinstance(move_entry, (tuple, list)) and len(move_entry) >= 2:
                src = int(move_entry[0])
                dst = int(move_entry[1])
                direction = move_entry[2] if len(move_entry) >= 3 else None
                self._move_slot(src, dst, swap=_is_swap_direction(direction))

        explicit_order = _extract_attr_or_key(batch_update, "active_batch_order")
        if explicit_order is None:
            explicit_order = _extract_attr_or_key(batch_update, "batch_order")
        if explicit_order is not None:
            self.active_batch_order = [int(i) for i in explicit_order]

    def ingest_subcortical_telemetry(
        self,
        req_idx: int,
        *,
        fact_mass: Optional[float] = None,
        calc_mass: Optional[float] = None,
        mtp_kl: Optional[float] = None,
        layer_fact_masses: Optional[Dict[int, float]] = None,
        layer_calc_masses: Optional[Dict[int, float]] = None,
    ) -> None:
        """
        Pushes ACC Ghost-Receptor mass and `NEXTN` MTP KL telemetry into slot `req_idx`.
        Ignored safely if `req_idx` was explicitly removed/disabled; auto-allocates if unseen.
        """
        idx = int(req_idx)
        slot = self.slots.get(idx)
        if slot is None:
            self.add_request(idx)
            slot = self.slots[idx]
        elif not slot.active:
            return

        updated = False
        if layer_fact_masses is not None:
            parsed_lf = _coerce_layer_masses(layer_fact_masses)
            if parsed_lf is not None:
                slot.layer_fact_masses = parsed_lf
                if fact_mass is None and parsed_lf:
                    slot.fact_mass = max(parsed_lf.values())
                updated = True

        if layer_calc_masses is not None:
            parsed_lc = _coerce_layer_masses(layer_calc_masses)
            if parsed_lc is not None:
                slot.layer_calc_masses = parsed_lc
                if calc_mass is None and parsed_lc:
                    slot.calc_mass = max(parsed_lc.values())
                updated = True

        if fact_mass is not None:
            fv = _coerce_float(fact_mass)
            if fv is not None:
                if layer_fact_masses is None:
                    slot.layer_fact_masses.clear()
                slot.fact_mass = fv
                updated = True

        if calc_mass is not None:
            cv = _coerce_float(calc_mass)
            if cv is not None:
                if layer_calc_masses is None:
                    slot.layer_calc_masses.clear()
                slot.calc_mass = cv
                updated = True

        if mtp_kl is not None:
            kv = _coerce_float(mtp_kl)
            if kv is not None:
                slot.mtp_kl = kv
                updated = True

        if updated:
            slot.pending_telemetry_version += 1

    def _lookup_req_state_entry(self, req_idx: int, req_id: Optional[str]) -> Any:
        rs = self.req_states
        if rs is None:
            return None
        if isinstance(rs, Mapping):
            if req_idx in rs:
                return rs[req_idx]
            if req_id is not None and req_id in rs:
                return rs[req_id]
            return None
        if isinstance(rs, Sequence) and not isinstance(rs, (str, bytes)):
            if 0 <= req_idx < len(rs):
                return rs[req_idx]
            return None
        try:
            return rs[req_idx]
        except Exception:
            return None

    def _pull_telemetry_from_req_states(self, req_idx: int, slot: GhostSlotState) -> None:
        entry = self._lookup_req_state_entry(req_idx, slot.req_id)
        if entry is None:
            return
        fact_mass = _extract_attr_or_key(entry, "fact_mass")
        calc_mass = _extract_attr_or_key(entry, "calc_mass")
        mtp_kl = _extract_attr_or_key(entry, "mtp_kl")
        layer_fact = _extract_attr_or_key(entry, "layer_fact_masses")
        layer_calc = _extract_attr_or_key(entry, "layer_calc_masses")
        if any(x is not None for x in (fact_mass, calc_mass, mtp_kl, layer_fact, layer_calc)):
            self.ingest_subcortical_telemetry(
                req_idx,
                fact_mass=_coerce_float(fact_mass),
                calc_mass=_coerce_float(calc_mass),
                mtp_kl=_coerce_float(mtp_kl),
                layer_fact_masses=_coerce_layer_masses(layer_fact),
                layer_calc_masses=_coerce_layer_masses(layer_calc),
            )

    def _evaluate_ghost_crossings(self, req_idx: int, slot: GhostSlotState) -> Tuple[bool, bool]:
        use_per_layer_fact = (
            bool(slot.layer_fact_masses)
            and bool(self.per_layer_tau_fact)
            and not self._slot_tau_fact_overridden.get(req_idx, False)
        )
        if use_per_layer_fact:
            fact_crossed = any(
                mass >= self.per_layer_tau_fact.get(l_idx, slot.tau_fact)
                for l_idx, mass in slot.layer_fact_masses.items()
            )
        else:
            fact_crossed = (slot.fact_mass >= slot.tau_fact) or any(
                mass >= slot.tau_fact for mass in slot.layer_fact_masses.values()
            )

        use_per_layer_calc = (
            bool(slot.layer_calc_masses)
            and bool(self.per_layer_tau_calc)
            and not self._slot_tau_calc_overridden.get(req_idx, False)
        )
        if use_per_layer_calc:
            calc_crossed = any(
                mass >= self.per_layer_tau_calc.get(l_idx, slot.tau_calc)
                for l_idx, mass in slot.layer_calc_masses.items()
            )
        else:
            calc_crossed = (slot.calc_mass >= slot.tau_calc) or any(
                mass >= slot.tau_calc for mass in slot.layer_calc_masses.values()
            )

        return fact_crossed, calc_crossed

    def _resolve_tool_token_ids(
        self,
        alarm: AlarmKind,
        slot: GhostSlotState,
        vocab_size: int,
    ) -> List[int]:
        effective: Dict[str, Union[int, List[int]]] = dict(self.tool_token_map)
        if slot.custom_tool_token_map:
            effective.update(_normalize_tool_token_map(slot.custom_tool_token_map))

        def _collect_for_keys(keys: Iterable[str]) -> List[int]:
            found: List[int] = []
            for key in keys:
                if key not in effective:
                    continue
                val = effective[key]
                if isinstance(val, int):
                    if 0 <= val < vocab_size and val not in found:
                        found.append(val)
                elif isinstance(val, list):
                    for tid in val:
                        if 0 <= tid < vocab_size and tid not in found:
                            found.append(tid)
                if found:
                    break
            return found

        fact_keys = ("RETRIEVE_FACT", "hipporag_query", "<CALL:RETRIEVE_FACT>", "<CALL:FACT>", "<CALL:hipporag_query>", "fact", "web_search")
        calc_keys = ("EXECUTE_CALC", "sympy_calc", "<CALL:EXECUTE_CALC>", "<CALL:CALC>", "<CALL:sympy_calc>", "calc")
        dual_keys = ("DUAL_GROUNDING", "dual", "<CALL:DUAL_GROUNDING>", "<CALL:DUAL>")

        tids: List[int] = []
        if alarm == AlarmKind.EXECUTE_CALC:
            tids = _collect_for_keys(calc_keys)
        elif alarm == AlarmKind.RETRIEVE_FACT:
            tids = _collect_for_keys(fact_keys)
        elif alarm == AlarmKind.DUAL_GROUNDING:
            tids = _collect_for_keys(dual_keys)
            if not tids:
                for tid in _collect_for_keys(fact_keys) + _collect_for_keys(calc_keys):
                    if tid not in tids:
                        tids.append(tid)

        if not tids:
            eos_id = slot.eos_token_id if slot.eos_token_id is not None else self.eos_token_id
            if eos_id is not None and 0 <= eos_id < vocab_size:
                tids = [int(eos_id)]
        return tids

    @torch.no_grad()
    def apply(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Evaluates live entropy, ACC Ghost-Receptor thresholds, and `NEXTN` MTP KL
        per active request slot, applying deterministic early-stop EOS override or
        `<CALL:...>` logit biasing when an interrupt fires.
        """
        if not isinstance(logits, torch.Tensor):
            raise TypeError(f"Expected torch.Tensor logits, got {type(logits).__name__}.")
        if logits.ndim not in (1, 2):
            raise ValueError(f"Expected 1D or 2D logits tensor, got shape {tuple(logits.shape)}.")

        squeezed = logits.ndim == 1
        work = logits.unsqueeze(0) if squeezed else logits
        batch_size, vocab_size = int(work.shape[0]), int(work.shape[1])
        if batch_size == 0 or vocab_size == 0:
            return logits

        out = work

        if self.active_batch_order is not None:
            row_to_req = [(r, int(self.active_batch_order[r])) for r in range(min(batch_size, len(self.active_batch_order)))]
        else:
            row_to_req = [(r, r) for r in range(batch_size)]

        for row_idx, req_idx in row_to_req:
            slot = self.slots.get(req_idx)
            if slot is None:
                # Auto-activate unseen slot if req_states supplies telemetry for it
                if self._lookup_req_state_entry(req_idx, None) is not None:
                    self.add_request(req_idx)
                    slot = self.slots[req_idx]
                else:
                    continue
            if not slot.active:
                continue

            # Automatically pull telemetry from req_states[req_idx] when present
            self._pull_telemetry_from_req_states(req_idx, slot)

            # Live next-token Shannon entropy H = -sum(p * log p)
            row_f32 = out[row_idx].detach().float()
            log_probs = F.log_softmax(row_f32, dim=-1)
            probs = log_probs.exp()
            entropy = float((-(probs * log_probs).sum()).clamp_min(0.0).item())
            slot.entropy = entropy

            fact_crossed, calc_crossed = self._evaluate_ghost_crossings(req_idx, slot)
            kl_crossed = slot.mtp_kl >= self.kl_threshold
            entropy_crossed = slot.entropy >= self.entropy_threshold

            # Combined predictive-coding free-energy surprise (corroborates moderate KL with high entropy)
            combined_fe_crossed = False
            if slot.mtp_kl > 0.0 and entropy_crossed:
                surprise = 0.6 * (slot.mtp_kl / max(self.kl_threshold, 1e-6)) + 0.4 * (
                    slot.entropy / max(self.entropy_threshold, 1e-6)
                )
                combined_fe_crossed = surprise >= 1.0

            if fact_crossed:
                slot.fact_spike_streak += 1
            else:
                slot.fact_spike_streak = 0

            if calc_crossed:
                slot.calc_spike_streak += 1
            else:
                slot.calc_spike_streak = 0

            if slot.cooldown_remaining > 0:
                slot.cooldown_remaining -= 1
                continue

            fact_ready = slot.fact_spike_streak >= self.consecutive_spike_tokens
            calc_ready = slot.calc_spike_streak >= self.consecutive_spike_tokens
            fe_ready = kl_crossed or combined_fe_crossed

            alarm = AlarmKind.NONE
            if fact_ready and calc_ready:
                alarm = AlarmKind.DUAL_GROUNDING
            elif calc_ready:
                alarm = AlarmKind.EXECUTE_CALC
            elif fact_ready:
                alarm = AlarmKind.RETRIEVE_FACT
            elif fe_ready:
                if slot.calc_mass > slot.fact_mass and slot.calc_mass > 0.0:
                    alarm = AlarmKind.EXECUTE_CALC
                elif slot.fact_mass > slot.calc_mass and slot.fact_mass > 0.0:
                    alarm = AlarmKind.RETRIEVE_FACT
                else:
                    alarm = AlarmKind.DUAL_GROUNDING

            if alarm == AlarmKind.NONE:
                continue

            slot.last_alarm = alarm
            slot.interrupt_count += 1
            slot.cooldown_remaining = self.cooldown_steps
            slot.fact_spike_streak = 0
            slot.calc_spike_streak = 0

            eos_id = slot.eos_token_id if slot.eos_token_id is not None else self.eos_token_id
            if slot.early_stop_on_interrupt and eos_id is not None and 0 <= eos_id < vocab_size:
                if out is work:
                    out = work.clone()
                row_max = out[row_idx].max()
                out[row_idx, int(eos_id)] = row_max + self.interrupt_logit_bias
            else:
                target_tids = self._resolve_tool_token_ids(alarm, slot, vocab_size)
                if target_tids:
                    if out is work:
                        out = work.clone()
                    for tid in target_tids:
                        out[row_idx, tid] = out[row_idx, tid] + self.interrupt_logit_bias

        return out.squeeze(0) if squeezed else out

    __call__ = apply


def resolve_vllm_plugin_entrypoint() -> Dict[str, Any]:
    """
    Reports vLLM V1 `vllm.logits_processors` plugin metadata and runtime availability.
    """
    registered = False
    try:
        eps = importlib.metadata.entry_points(group=VLLM_ENTRYPOINT_GROUP)
        registered = any(ep.name == VLLM_ENTRYPOINT_NAME for ep in eps)
    except Exception:
        registered = False

    return {
        "group": VLLM_ENTRYPOINT_GROUP,
        "name": VLLM_ENTRYPOINT_NAME,
        "value": VLLM_ENTRYPOINT_VALUE,
        "processor_cls": ArmstrongGhostLogitsProcessor,
        "base_cls": VllmLogitsProcessorBase,
        "vllm_available": VLLM_AVAILABLE,
        "registered_in_metadata": registered,
    }


__all__ = [
    "ENV_GHOST_THRESHOLDS",
    "VLLM_ENTRYPOINT_GROUP",
    "VLLM_ENTRYPOINT_NAME",
    "VLLM_ENTRYPOINT_VALUE",
    "VLLM_AVAILABLE",
    "VllmV1LogitsProcessorBase",
    "VllmLogitsProcessorBase",
    "GhostSlotState",
    "ArmstrongGhostLogitsProcessor",
    "load_vllm_ghost_thresholds",
    "resolve_vllm_plugin_entrypoint",
]
