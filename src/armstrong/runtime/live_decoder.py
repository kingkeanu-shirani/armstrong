from __future__ import annotations

import ast
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum
import inspect
import json
import re
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Set, Tuple, Union
import torch
import torch.nn as nn

from armstrong.cerebellum.mcp_hot_registry import McpHotToolRegistry
from armstrong.cortex.cale_mask_runtime import CaleMoEMaskRuntime
from armstrong.cortex.substrate import CorticalSubstrate
from armstrong.runtime.orchestrator import ArmstrongBrainOrchestrator
from armstrong.subcortical.acc_ghost_monitor import (
    AccGhostMonitor,
    AlarmKind,
    NociceptiveAlarm,
    compute_router_weights_sha256,
)
from armstrong.subcortical.basal_router import BasalGangliaRouter
from armstrong.subcortical.mtp_free_energy import ComputeRegime, MtpFreeEnergyMonitor
from armstrong.subcortical.thalamus_gate import ThalamusSensoryGate, _find_tag_close_gt


ToolCallSpec = Tuple[str, Dict[str, Any]]
ToolExtractorOutput = Union[
    None,
    Dict[str, Any],
    ToolCallSpec,
    Sequence[ToolCallSpec],
]
ToolArgExtractor = Callable[[List[int], AlarmKind], ToolExtractorOutput]

_MATH_EXPR_RE = re.compile(r"[-+*/%()0-9.\s**]+")
_PYTHON_FENCE_RE = re.compile(r"```(?:python3?|py)\s*(.*?)```", re.DOTALL | re.IGNORECASE)


# ---------------------------------------------------------------------------
# Minimal Streaming Cognitive Grammar Parser (moved from retired experimental)
# ---------------------------------------------------------------------------


class GrammarEventKind(str, Enum):
    CORTEX_OPEN = "cortex_open"
    CORTEX_CLOSE = "cortex_close"
    NOCICEPT = "nocicept"
    CALL = "call"
    OBS = "obs"
    BRANCH_OPEN = "branch_open"
    BRANCH_CLOSE = "branch_close"
    VERIFY = "verify"


_ATTR_RE = re.compile(r"""([A-Za-z_][A-Za-z0-9_-]*)\s*=\s*(?:"([^"]*)"|'([^']*)')""")
_LEGACY_CALL_HEAD_RE = re.compile(r"<CALL:([A-Za-z_][A-Za-z0-9_]*)\(")
_TOOL_DEFAULT_ARG_KEY: Dict[str, str] = {
    "sympy_calc": "expression",
    "z3_solve": "smt2_or_equations",
    "python_sandbox": "code",
    "hipporag_query": "query",
    "web_search": "query",
    "formal_spec_verify": "spec",
}
_KNOWN_TAG_STARTS: Tuple[str, ...] = (
    "<cortex",
    "</cortex>",
    "<nocicept",
    "<call",
    "<CALL:",
    "<obs",
    "<branch",
    "</branch>",
    "<verify",
)


@dataclass
class GrammarEvent:
    kind: GrammarEventKind
    start: int
    end: int
    raw: str
    attributes: Dict[str, str] = field(default_factory=dict)
    body: str = ""
    kwargs: Dict[str, Any] = field(default_factory=dict)
    is_legacy: bool = False

    @property
    def tool_name(self) -> Optional[str]:
        return self.attributes.get("tool")

    @property
    def organ(self) -> Optional[str]:
        val = self.attributes.get("organ")
        return val.upper() if val is not None else None

    @property
    def status(self) -> Optional[str]:
        val = self.attributes.get("status")
        return val.upper() if val is not None else None


def _parse_attrs(attr_str: str) -> Dict[str, str]:
    attrs: Dict[str, str] = {}
    for m in _ATTR_RE.finditer(attr_str):
        key = m.group(1)
        val = m.group(2) if m.group(2) is not None else (m.group(3) or "")
        attrs[key] = val.replace("&quot;", '"').replace("&amp;", "&")
    return attrs


def parse_tool_call_kwargs(tool_name: str, raw_body: str) -> Dict[str, Any]:
    body = raw_body.strip()
    if not body:
        return {}
    if body.startswith("{") and body.endswith("}"):
        try:
            parsed = json.loads(body)
            if isinstance(parsed, dict):
                return {str(k): v for k, v in parsed.items()}
        except (json.JSONDecodeError, ValueError, RecursionError, MemoryError):
            pass
    if "\x00" not in body and len(body) <= 65_536:
        try:
            tree = ast.parse(f"_fn({body})", mode="eval")
            if isinstance(tree.body, ast.Call) and (tree.body.keywords or tree.body.args):
                kwargs: Dict[str, Any] = {}
                all_literal = True
                for kw in tree.body.keywords:
                    if kw.arg is None:
                        all_literal = False
                        break
                    kwargs[kw.arg] = ast.literal_eval(kw.value)
                if all_literal and kwargs and not tree.body.args:
                    return kwargs
                if all_literal and len(tree.body.args) == 1 and not kwargs:
                    default_key = _TOOL_DEFAULT_ARG_KEY.get(tool_name, "input")
                    return {default_key: ast.literal_eval(tree.body.args[0])}
        except (SyntaxError, ValueError, TypeError, RecursionError, MemoryError):
            pass
    default_key = _TOOL_DEFAULT_ARG_KEY.get(tool_name, "input")
    return {default_key: body}


def _match_legacy_call(text: str, pos: int) -> Tuple[str, Optional[GrammarEvent]]:
    rem = text[pos:]
    if len(rem) < len("<CALL:"):
        return ("incomplete", None) if "<CALL:".startswith(rem) else ("nomatch", None)
    m = _LEGACY_CALL_HEAD_RE.match(text, pos)
    if m is None:
        if rem.startswith("<CALL:"):
            tail = rem[len("<CALL:") :]
            if tail == "" or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", tail):
                return ("incomplete", None)
        return ("nomatch", None)
    tool_name = m.group(1)
    idx = m.end()
    n = len(text)
    depth = 1
    in_quote: Optional[str] = None
    escaped = False
    while idx < n:
        ch = text[idx]
        if escaped:
            escaped = False
            idx += 1
            continue
        if in_quote is not None:
            if ch == "\\":
                escaped = True
            elif ch == in_quote:
                in_quote = None
            idx += 1
            continue
        if ch in ('"', "'"):
            in_quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                if idx + 1 >= n:
                    return ("incomplete", None)
                if text[idx + 1] == ">":
                    raw_args = text[m.end() : idx]
                    end = idx + 2
                    return (
                        "complete",
                        GrammarEvent(
                            kind=GrammarEventKind.CALL,
                            start=pos,
                            end=end,
                            raw=text[pos:end],
                            attributes={"tool": tool_name},
                            body=raw_args,
                            kwargs=parse_tool_call_kwargs(tool_name, raw_args),
                            is_legacy=True,
                        ),
                    )
                return ("nomatch", None)
        idx += 1
    return ("incomplete", None)


class StreamingCognitiveParser:
    """Incremental O(n) streaming parser for `<call>`, `<nocicept>`, `<obs>`, `<verify>` tags."""

    def __init__(self) -> None:
        self._text: str = ""
        self._scan_pos: int = 0
        self._events: List[GrammarEvent] = []

    @property
    def full_text(self) -> str:
        return self._text

    @property
    def events(self) -> List[GrammarEvent]:
        return list(self._events)

    def reset(self) -> None:
        self._text = ""
        self._scan_pos = 0
        self._events.clear()

    @staticmethod
    def _could_be_known_prefix(fragment: str) -> bool:
        return any(prefix.startswith(fragment) for prefix in _KNOWN_TAG_STARTS)

    def _try_parse_at(self, pos: int) -> Tuple[str, Optional[GrammarEvent]]:
        text = self._text
        rem = text[pos:]
        if rem.startswith("</cortex>"):
            end = pos + len("</cortex>")
            return ("complete", GrammarEvent(GrammarEventKind.CORTEX_CLOSE, pos, end, "</cortex>"))
        if rem.startswith("</branch>"):
            end = pos + len("</branch>")
            return ("complete", GrammarEvent(GrammarEventKind.BRANCH_CLOSE, pos, end, "</branch>"))
        if rem.startswith("<CALL:") or (len(rem) < len("<CALL:") and "<CALL:".startswith(rem)):
            return _match_legacy_call(text, pos)

        tag_spec: Optional[Tuple[str, str]] = None
        for tag_name, tag_kind in (
            ("cortex", "open"),
            ("nocicept", "self"),
            ("call", "block"),
            ("obs", "block"),
            ("branch", "open"),
            ("verify", "self"),
        ):
            head = f"<{tag_name}"
            if rem.startswith(head):
                if len(rem) == len(head):
                    return ("incomplete", None)
                if rem[len(head)] in (" ", "\t", "\n", "\r", ">", "/"):
                    tag_spec = (tag_name, tag_kind)
                    break

        if tag_spec is None:
            return ("incomplete", None) if self._could_be_known_prefix(rem) else ("nomatch", None)

        tag_name, tag_kind = tag_spec
        gt_idx = _find_tag_close_gt(text, pos + 1 + len(tag_name))
        if gt_idx == -1:
            return ("incomplete", None)

        open_tag_raw = text[pos : gt_idx + 1]
        is_self_closing = open_tag_raw.endswith("/>")
        attr_slice = text[pos + 1 + len(tag_name) : (gt_idx - 1 if is_self_closing else gt_idx)]
        attrs = _parse_attrs(attr_slice)

        if tag_kind == "open":
            kind = GrammarEventKind.CORTEX_OPEN if tag_name == "cortex" else GrammarEventKind.BRANCH_OPEN
            return ("complete", GrammarEvent(kind, pos, gt_idx + 1, open_tag_raw, attributes=attrs))
        if tag_kind == "self":
            if not is_self_closing:
                return ("nomatch", None)
            kind = GrammarEventKind.NOCICEPT if tag_name == "nocicept" else GrammarEventKind.VERIFY
            return ("complete", GrammarEvent(kind, pos, gt_idx + 1, open_tag_raw, attributes=attrs))

        close_token = f"</{tag_name}>"
        close_pos = text.find(close_token, gt_idx + 1)
        if close_pos == -1:
            return ("incomplete", None)
        body = text[gt_idx + 1 : close_pos]
        end = close_pos + len(close_token)
        raw_full = text[pos:end]
        if tag_name == "call":
            tool = attrs.get("tool", "")
            return (
                "complete",
                GrammarEvent(
                    GrammarEventKind.CALL,
                    pos,
                    end,
                    raw_full,
                    attributes=attrs,
                    body=body,
                    kwargs=parse_tool_call_kwargs(tool, body),
                ),
            )
        return ("complete", GrammarEvent(GrammarEventKind.OBS, pos, end, raw_full, attributes=attrs, body=body))

    def feed(self, chunk: str) -> List[GrammarEvent]:
        if not chunk:
            return []
        self._text += chunk
        emitted: List[GrammarEvent] = []
        n = len(self._text)
        while self._scan_pos < n:
            lt_pos = self._text.find("<", self._scan_pos)
            if lt_pos == -1:
                self._scan_pos = n
                break
            status, event = self._try_parse_at(lt_pos)
            if status == "complete" and event is not None:
                self._events.append(event)
                emitted.append(event)
                self._scan_pos = event.end
            elif status == "incomplete":
                self._scan_pos = lt_pos
                break
            else:
                self._scan_pos = lt_pos + 1
        return emitted

    def flush(self) -> List[GrammarEvent]:
        return []


def parse_cognitive_grammar(text: str) -> List[GrammarEvent]:
    if not text:
        return []
    parser = StreamingCognitiveParser()
    events = parser.feed(text)
    events.extend(parser.flush())
    return events


def extract_verified_skill_traces(
    text: str,
    min_steps: int = 4,
) -> List[List[Dict[str, Any]]]:
    """Harvests contiguous `>= min_steps` chains of `<call> -> <obs> -> <verify status="PASS"/>`."""
    events = parse_cognitive_grammar(text)
    chains: List[List[Dict[str, Any]]] = []
    current: List[Dict[str, Any]] = []
    pending_call: Optional[GrammarEvent] = None
    pending_obs: Optional[GrammarEvent] = None

    def _flush() -> None:
        nonlocal current
        if len(current) >= max(1, int(min_steps)):
            chains.append(current)
        current = []

    for ev in events:
        if ev.kind == GrammarEventKind.CALL:
            pending_call = ev
            pending_obs = None
        elif ev.kind == GrammarEventKind.OBS and pending_call is not None:
            pending_obs = ev
        elif ev.kind == GrammarEventKind.VERIFY and pending_call is not None:
            if ev.status == "PASS" and pending_obs is not None:
                t_name = pending_call.tool_name or ""
                py_expr = str(pending_call.kwargs["expression"]) if (t_name == "sympy_calc" and "expression" in pending_call.kwargs) else None
                current.append(
                    {
                        "tool_name": t_name,
                        "kwargs": dict(pending_call.kwargs),
                        "output": pending_obs.body,
                        "python_expr": py_expr,
                    }
                )
            else:
                _flush()
            pending_call = None
            pending_obs = None
        elif ev.kind in (GrammarEventKind.CORTEX_CLOSE, GrammarEventKind.BRANCH_CLOSE):
            _flush()
            pending_call = None
            pending_obs = None

    _flush()
    return chains


# ---------------------------------------------------------------------------
# MoE Discovery & Passive Prefill Skip
# ---------------------------------------------------------------------------


def _discover_moe_blocks(substrate: CorticalSubstrate) -> List[Tuple[int, nn.Module, nn.Module]]:
    blocks = substrate.discover_moe_blocks()
    if blocks:
        return list(blocks)

    model = substrate.model
    layers = None
    if hasattr(model, "layers"):
        layers = getattr(model, "layers")
    elif hasattr(model, "model") and hasattr(model.model, "layers"):
        layers = model.model.layers
    elif hasattr(model, "language_model") and hasattr(model.language_model, "layers"):
        layers = model.language_model.layers
    elif (
        hasattr(model, "model")
        and hasattr(model.model, "language_model")
        and hasattr(model.model.language_model, "layers")
    ):
        layers = model.model.language_model.layers

    if layers is None:
        return []

    discovered: List[Tuple[int, nn.Module, nn.Module]] = []
    for idx, layer in enumerate(layers):
        mlp = layer["mlp"] if isinstance(layer, nn.ModuleDict) else getattr(layer, "mlp", None)
        if mlp is None:
            continue
        gate = getattr(mlp, "gate", None)
        if gate is not None:
            discovered.append((idx, mlp, gate))
    return discovered


def _get_gate_num_experts(gate: nn.Module) -> Optional[int]:
    out_features = getattr(gate, "out_features", None)
    if isinstance(out_features, int):
        return out_features
    num_experts = getattr(gate, "num_experts", None)
    if isinstance(num_experts, int):
        return num_experts
    weight = getattr(gate, "weight", None)
    if isinstance(weight, torch.Tensor) and weight.ndim >= 1:
        return int(weight.shape[0])
    return None


def _infer_mlp_returns_tuple(mlp: nn.Module) -> Optional[bool]:
    forward_fn = getattr(mlp, "forward", None)
    if forward_fn is None:
        return None
    try:
        ret = inspect.signature(forward_fn).return_annotation
    except (TypeError, ValueError):
        return None
    if ret is inspect.Signature.empty:
        return None
    if ret is tuple or getattr(ret, "__origin__", None) is tuple:
        return True
    if ret is torch.Tensor:
        return False
    ret_str = str(ret).lower()
    if "tuple[" in ret_str or ret_str.startswith("tuple") or "typing.tuple" in ret_str:
        return True
    if "tensor" in ret_str:
        return False
    return None


@contextmanager
def passive_moe_prefill_skip(
    substrate: CorticalSubstrate,
    skip_layers: Optional[Set[int]],
    returns_tuple_map: Optional[Dict[int, bool]] = None,
) -> Iterator[Set[int]]:
    if not skip_layers:
        yield set()
        return

    saved: List[Tuple[nn.Module, bool, Any]] = []
    patched_layers: Set[int] = set()

    try:
        for layer_idx, mlp, _gate in _discover_moe_blocks(substrate):
            if layer_idx not in skip_layers:
                continue
            if not (hasattr(mlp, "shared_expert") and hasattr(mlp, "shared_expert_gate")):
                continue

            if returns_tuple_map is not None and layer_idx in returns_tuple_map:
                returns_tuple = bool(returns_tuple_map[layer_idx])
            else:
                inferred = _infer_mlp_returns_tuple(mlp)
                returns_tuple = bool(inferred) if inferred is not None else False

            had_instance_forward = "forward" in mlp.__dict__
            prev_instance_forward = mlp.__dict__.get("forward")
            saved.append((mlp, had_instance_forward, prev_instance_forward))

            def _make_shared_only_forward(target_mlp: nn.Module, as_tuple: bool):
                def _shared_only_forward(hidden_states: torch.Tensor, *args: Any, **kwargs: Any):
                    orig_shape = hidden_states.shape
                    orig_dtype = hidden_states.dtype
                    flat = hidden_states.reshape(-1, orig_shape[-1])
                    shared_gate = torch.sigmoid(target_mlp.shared_expert_gate(flat))
                    shared_out = target_mlp.shared_expert(flat)
                    combined = (shared_gate * shared_out).to(dtype=orig_dtype).reshape(orig_shape)
                    if as_tuple:
                        gate_out = target_mlp.gate(flat)
                        router_logits = gate_out[0] if isinstance(gate_out, tuple) else gate_out
                        return combined, router_logits
                    return combined

                return _shared_only_forward

            mlp.forward = _make_shared_only_forward(mlp, returns_tuple)  # type: ignore[method-assign]
            patched_layers.add(layer_idx)

        yield patched_layers
    finally:
        for mlp, had_instance_forward, prev_instance_forward in saved:
            if had_instance_forward:
                mlp.__dict__["forward"] = prev_instance_forward
            else:
                mlp.__dict__.pop("forward", None)


@dataclass
class LiveDecodeResult:
    generated_ids: List[int]
    interrupts_triggered: List[AlarmKind]
    observations_injected: List[str]
    step_regimes: List[ComputeRegime]
    compiled_skills: List[str] = field(default_factory=list)
    endogenous_triggers: int = 0
    astrocyte_loop_breaks: int = 0
    amygdala_escalations: int = 0
    model_emitted_token_ids: List[int] = field(default_factory=list)
    obs_prefill_latency_ms: float = 0.0
    obs_tool_latency_ms: float = 0.0
    trigger_positions: List[int] = field(default_factory=list)
    trigger_layers: List[List[int]] = field(default_factory=list)
    step_router_telemetry: List[Dict[str, Any]] = field(default_factory=list)


class ArmstrongLiveDecoder:
    """
    Autoregressive token-by-token live decoder for Project Armstrong.

    `acc_ghost_enabled` defaults to `False`: when off (or `acc is None`), no Ghost
    monitor is attached and zero Ghost alarms can fire.
    """

    def __init__(
        self,
        substrate: CorticalSubstrate,
        cale_runtime: Optional[CaleMoEMaskRuntime],
        acc: Optional[AccGhostMonitor],
        mtp: MtpFreeEnergyMonitor,
        thalamus: ThalamusSensoryGate,
        registry: McpHotToolRegistry,
        tokenizer: Optional[Any] = None,
        tool_arg_extractor: Optional[ToolArgExtractor] = None,
        interrupt_cooldown_steps: int = 4,
        max_interrupts: Optional[int] = None,
        use_cache: bool = True,
        ghost_router_weights: Optional[Dict[int, torch.Tensor]] = None,
        basal: Optional[BasalGangliaRouter] = None,
        auto_compile_skills: bool = False,
        skill_compiler: Optional[Any] = None,
        min_verified_steps_to_compile: int = 4,
        enable_cognitive_grammar: bool = False,
        acc_ghost_enabled: Optional[bool] = None,
        acc_ghost_thresholds_path: Optional[str] = None,
        dentate_gyrus: Optional[Any] = None,
        episodic_buffer: Optional[Any] = None,
        amygdala: Optional[Any] = None,
        astrocyte: Optional[Any] = None,
        basal_ganglia_gate: Optional[Any] = None,
    ) -> None:
        if interrupt_cooldown_steps < 0:
            raise ValueError("interrupt_cooldown_steps must be non-negative.")
        if min_verified_steps_to_compile < 1:
            raise ValueError("min_verified_steps_to_compile must be >= 1.")
        self.substrate = substrate
        self.cale_runtime = cale_runtime

        # Issue 1.1 / 1.3 / 1.4: honor acc_ghost_enabled explicitly (default False when not passed with an explicit monitor)
        if acc_ghost_enabled is False:
            self.acc_ghost_enabled = False
            self.acc: Optional[AccGhostMonitor] = None
        elif acc_ghost_enabled is True:
            self.acc_ghost_enabled = True
            if acc is not None:
                self.acc = acc
            else:
                if not acc_ghost_thresholds_path or cale_runtime is None:
                    raise ValueError(
                        "acc_ghost_enabled=True requires a validated acc monitor or "
                        "(acc_ghost_thresholds_path + cale_runtime.mask)."
                    )
                router_sha = compute_router_weights_sha256(substrate)
                self.acc = AccGhostMonitor.from_threshold_file(
                    laminar_mask=cale_runtime.mask,
                    thresholds_path=acc_ghost_thresholds_path,
                    expected_router_weights_sha256=router_sha,
                    block_post_obs_refire=True,
                )
        else:
            # Explicit None -> disabled unless caller explicitly passed a configured monitor
            self.acc_ghost_enabled = acc is not None
            self.acc = acc

        self.mtp = mtp
        self.thalamus = thalamus
        self.registry = registry
        self.tokenizer = tokenizer
        self.tool_arg_extractor = tool_arg_extractor
        self.interrupt_cooldown_steps = interrupt_cooldown_steps
        self.max_interrupts = max_interrupts
        self.use_cache = bool(use_cache)
        self.basal = basal if basal is not None else BasalGangliaRouter()
        self.auto_compile_skills = bool(auto_compile_skills)
        self.skill_compiler = skill_compiler
        self.min_verified_steps_to_compile = int(min_verified_steps_to_compile)
        self.enable_cognitive_grammar = bool(enable_cognitive_grammar)
        self.dentate_gyrus = dentate_gyrus
        self.episodic_buffer = episodic_buffer
        self.amygdala = amygdala
        self.astrocyte = astrocyte
        self.basal_ganglia_gate = basal_ganglia_gate

        resolved_ghosts = ghost_router_weights
        if not resolved_ghosts:
            sub_ghosts = getattr(substrate, "ghost_router_weights", None)
            if isinstance(sub_ghosts, dict) and sub_ghosts:
                resolved_ghosts = sub_ghosts
        self.ghost_router_weights: Dict[int, torch.Tensor] = (
            {int(k): v for k, v in resolved_ghosts.items()} if resolved_ghosts else {}
        )

        self._in_passive_prefill: bool = False
        self._packed_hook_handles: List[torch.utils.hooks.RemovableHandle] = []
        self._probe_hook_handles: List[torch.utils.hooks.RemovableHandle] = []
        self._mlp_returns_tuple: Dict[int, bool] = {}

        self.prefill_skip_invocations: int = 0
        self.last_prefill_skip_layers: Optional[Set[int]] = None
        self.prefill_skip_mode: Optional[str] = None
        self.cached_decode_steps: int = 0
        self.last_past_key_values: Optional[Any] = None
        self.packed_ghost_layers: Set[int] = set()

    @classmethod
    def from_orchestrator(
        cls,
        orchestrator: ArmstrongBrainOrchestrator,
        tokenizer: Optional[Any] = None,
        tool_arg_extractor: Optional[ToolArgExtractor] = None,
        interrupt_cooldown_steps: int = 4,
        max_interrupts: Optional[int] = None,
        use_cache: bool = True,
        ghost_router_weights: Optional[Dict[int, torch.Tensor]] = None,
        basal: Optional[BasalGangliaRouter] = None,
        auto_compile_skills: Optional[bool] = None,
        skill_compiler: Optional[Any] = None,
        min_verified_steps_to_compile: Optional[int] = None,
        enable_cognitive_grammar: bool = False,
        dentate_gyrus: Optional[Any] = None,
        episodic_buffer: Optional[Any] = None,
        amygdala: Optional[Any] = None,
        astrocyte: Optional[Any] = None,
        basal_ganglia_gate: Optional[Any] = None,
    ) -> "ArmstrongLiveDecoder":
        resolved_auto_compile = (
            getattr(orchestrator, "auto_compile_skills", False)
            if auto_compile_skills is None
            else bool(auto_compile_skills)
        )
        resolved_min_steps = (
            int(getattr(getattr(orchestrator, "cfg", None), "cerebellum", None).min_verified_steps_to_compile)
            if min_verified_steps_to_compile is None
            and getattr(getattr(orchestrator, "cfg", None), "cerebellum", None) is not None
            else (4 if min_verified_steps_to_compile is None else int(min_verified_steps_to_compile))
        )
        sc_cfg = getattr(getattr(orchestrator, "cfg", None), "subcortical", None)
        ghost_on = bool(getattr(sc_cfg, "acc_ghost_enabled", False)) if sc_cfg is not None else (orchestrator.acc is not None)
        return cls(
            substrate=orchestrator.substrate,
            cale_runtime=orchestrator.mask_runtime,
            acc=orchestrator.acc if ghost_on else None,
            mtp=orchestrator.mtp_monitor,
            thalamus=orchestrator.thalamus,
            registry=orchestrator.registry,
            tokenizer=tokenizer,
            tool_arg_extractor=tool_arg_extractor,
            interrupt_cooldown_steps=interrupt_cooldown_steps,
            max_interrupts=max_interrupts,
            use_cache=use_cache,
            ghost_router_weights=ghost_router_weights,
            basal=basal if basal is not None else orchestrator.basal,
            auto_compile_skills=resolved_auto_compile,
            skill_compiler=skill_compiler if skill_compiler is not None else orchestrator.compiler,
            min_verified_steps_to_compile=resolved_min_steps,
            enable_cognitive_grammar=bool(enable_cognitive_grammar),
            acc_ghost_enabled=ghost_on,
            dentate_gyrus=dentate_gyrus if dentate_gyrus is not None else getattr(orchestrator, "dentate_gyrus", None),
            episodic_buffer=episodic_buffer if episodic_buffer is not None else getattr(orchestrator, "episodic_buffer", None),
            amygdala=amygdala if amygdala is not None else getattr(orchestrator, "amygdala", None),
            astrocyte=astrocyte if astrocyte is not None else getattr(orchestrator, "astrocyte", None),
            basal_ganglia_gate=basal_ganglia_gate if basal_ganglia_gate is not None else getattr(orchestrator, "basal_ganglia_gate", None),
        )

    def _resolve_ghost_router_weights(self) -> Dict[int, torch.Tensor]:
        if self.ghost_router_weights:
            return self.ghost_router_weights
        sub_ghosts = getattr(self.substrate, "ghost_router_weights", None)
        if isinstance(sub_ghosts, dict) and sub_ghosts:
            self.ghost_router_weights = {int(k): v for k, v in sub_ghosts.items()}
            return self.ghost_router_weights
        return {}

    def _make_router_interceptor(
        self,
        packed_layers: Optional[Set[int]] = None,
    ) -> Callable[[int, torch.Tensor], torch.Tensor]:
        skip_set = packed_layers or set()
        if self.cale_runtime is None:
            full_e = self.acc.mask.num_experts_per_layer if self.acc is not None else 0

            def _base_intercept(layer_idx: int, router_logits: torch.Tensor) -> torch.Tensor:
                if (
                    self.acc is not None
                    and not self._in_passive_prefill
                    and layer_idx not in skip_set
                    and isinstance(router_logits, torch.Tensor)
                    and router_logits.shape[-1] == full_e
                ):
                    self.acc.observe_layer_logits(layer_idx, router_logits)
                return router_logits

            return _base_intercept

        if hasattr(self.cale_runtime, "make_router_interceptor"):
            cale_fn = self.cale_runtime.make_router_interceptor()
        elif hasattr(self.cale_runtime, "mask_router_logits"):
            cale_fn = self.cale_runtime.mask_router_logits
        else:
            raise AttributeError(
                "cale_runtime must expose `make_router_interceptor()` or `mask_router_logits(layer_idx, logits)`."
            )

        def _base_intercept(layer_idx: int, router_logits: torch.Tensor) -> torch.Tensor:
            if layer_idx in skip_set:
                return router_logits
            cale_acc = getattr(self.cale_runtime, "acc_monitor", None)
            if self._in_passive_prefill or self.acc is None:
                if cale_acc is not None:
                    self.cale_runtime.acc_monitor = None
                    try:
                        return cale_fn(layer_idx, router_logits)
                    finally:
                        self.cale_runtime.acc_monitor = cale_acc
                return cale_fn(layer_idx, router_logits)
            if cale_acc is not self.acc:
                self.acc.observe_layer_logits(layer_idx, router_logits)
            return cale_fn(layer_idx, router_logits)

        return _base_intercept

    def attach_hooks(self) -> None:
        self.detach_hooks()
        ghost_weights = self._resolve_ghost_router_weights() if self.acc is not None else {}
        _cale_mask = (
            getattr(self.cale_runtime, "laminar_mask", None)
            or getattr(self.cale_runtime, "mask", None)
            if self.cale_runtime is not None
            else None
        )
        full_e = (
            self.acc.mask.num_experts_per_layer
            if self.acc is not None
            else (int(_cale_mask.num_experts_per_layer) if _cale_mask is not None else 0)
        )
        blocks = _discover_moe_blocks(self.substrate)

        packed_layers: Set[int] = set()
        unpacked_layers: Set[int] = set()

        for layer_idx, mlp, gate in blocks:
            gate_e = _get_gate_num_experts(gate)
            is_pruned_gate = full_e > 0 and gate_e is not None and gate_e < full_e
            use_packed = (
                self.acc is not None
                and layer_idx in ghost_weights
                and (is_pruned_gate or self.cale_runtime is None)
            )
            if use_packed:
                packed_layers.add(layer_idx)
            elif not is_pruned_gate:
                unpacked_layers.add(layer_idx)

            if layer_idx not in self._mlp_returns_tuple:
                inferred = _infer_mlp_returns_tuple(mlp)
                if inferred is not None:
                    self._mlp_returns_tuple[layer_idx] = inferred
                else:
                    def _make_probe(l_idx: int):
                        holder: List[torch.utils.hooks.RemovableHandle] = []

                        def _probe(_mod: nn.Module, _inp: Tuple[Any, ...], out: Any) -> None:
                            self._mlp_returns_tuple[l_idx] = isinstance(out, tuple)
                            if holder:
                                holder[0].remove()
                                try:
                                    self._probe_hook_handles.remove(holder[0])
                                except ValueError:
                                    pass

                        return _probe, holder

                    probe_fn, holder = _make_probe(layer_idx)
                    probe_handle = mlp.register_forward_hook(probe_fn)
                    holder.append(probe_handle)
                    self._probe_hook_handles.append(probe_handle)

        self.packed_ghost_layers = set(packed_layers)

        if unpacked_layers or (not packed_layers and self.cale_runtime is not None):
            self.substrate.attach_router_hooks(
                interceptor=self._make_router_interceptor(packed_layers=packed_layers)
            )

        if self.acc is not None:
            for layer_idx, _mlp, gate in blocks:
                if layer_idx not in packed_layers:
                    continue
                ghost_w = ghost_weights[layer_idx]

                def _make_packed_pre_hook(l_idx: int, gw: torch.Tensor):
                    def _pre_hook(_module: nn.Module, inputs: Tuple[Any, ...]) -> None:
                        if self._in_passive_prefill or not inputs or self.acc is None:
                            return
                        hidden_state = inputs[0]
                        if not isinstance(hidden_state, torch.Tensor):
                            return
                        weight_on_dev = gw if gw.device == hidden_state.device else gw.to(device=hidden_state.device)
                        self.acc.observe_packed_hidden_state(l_idx, hidden_state, weight_on_dev)

                    return _pre_hook

                handle = gate.register_forward_pre_hook(_make_packed_pre_hook(layer_idx, ghost_w))
                self._packed_hook_handles.append(handle)

    def detach_hooks(self) -> None:
        for h in self._packed_hook_handles:
            h.remove()
        self._packed_hook_handles.clear()
        for h in self._probe_hook_handles:
            h.remove()
        self._probe_hook_handles.clear()
        self.substrate.clear_hooks()

    @contextmanager
    def _passive_moe_prefill_skip(
        self,
        skip_layers: Optional[Set[int]],
    ) -> Iterator[Set[int]]:
        with passive_moe_prefill_skip(
            self.substrate,
            skip_layers,
            returns_tuple_map=self._mlp_returns_tuple,
        ) as patched:
            yield patched

    def _infer_device(self) -> torch.device:
        for p in self.substrate.model.parameters():
            return p.device
        for b in self.substrate.model.buffers():
            return b.device
        return torch.device("cpu")

    def _infer_vocab_size(self) -> int:
        vocab_size = getattr(self.substrate.cfg, "vocab_size", None)
        if isinstance(vocab_size, int) and vocab_size > 0:
            return vocab_size
        embed = getattr(self.substrate.model, "embed_tokens", None)
        if embed is not None and hasattr(embed, "num_embeddings"):
            return int(embed.num_embeddings)
        lm_head = getattr(self.substrate.model, "lm_head", None)
        if lm_head is not None and hasattr(lm_head, "out_features"):
            return int(lm_head.out_features)
        return 256

    def encode_observation(self, obs_text: str) -> List[int]:
        vocab_size = self._infer_vocab_size()
        raw_ids: Sequence[int]
        if self.tokenizer is not None:
            if hasattr(self.tokenizer, "encode"):
                try:
                    raw_ids = self.tokenizer.encode(obs_text, add_special_tokens=False)
                except TypeError:
                    raw_ids = self.tokenizer.encode(obs_text)
            elif callable(self.tokenizer):
                raw_ids = self.tokenizer(obs_text)
            else:
                raise TypeError("tokenizer must provide an `.encode(text)` method or be callable.")
            encoded = [
                int(tid) if 0 <= int(tid) < vocab_size else (int(tid) % vocab_size)
                for tid in raw_ids
            ]
        else:
            encoded = [byte % vocab_size for byte in obs_text.encode("utf-8")]
        return encoded if encoded else [0]

    def _decode_context_text(self, context_ids: List[int]) -> str:
        if self.tokenizer is not None and hasattr(self.tokenizer, "decode"):
            try:
                return str(self.tokenizer.decode(context_ids, skip_special_tokens=True))
            except TypeError:
                return str(self.tokenizer.decode(context_ids))
        tail_bytes = bytes(t for t in context_ids[-256:] if t in (9, 10) or 32 <= t <= 126)
        return tail_bytes.decode("ascii", errors="ignore")

    def _default_tool_arg_extractor(
        self,
        context_ids: List[int],
        alarm_kind: AlarmKind,
    ) -> List[ToolCallSpec]:
        text = self._decode_context_text(context_ids).strip()

        def _extract_fact() -> ToolCallSpec:
            query = text[-256:].strip() if text else " ".join(str(t) for t in context_ids[-16:])
            return ("hipporag_query", {"query": query or "context"})

        def _extract_calc() -> ToolCallSpec:
            if text:
                py_match = _PYTHON_FENCE_RE.search(text)
                if py_match and py_match.group(1).strip():
                    return ("python_sandbox", {"code": py_match.group(1).strip()})
                if "(assert" in text or "(declare-" in text or "==" in text:
                    return ("z3_solve", {"smt2_or_equations": text})
                candidates = [
                    m.group(0).strip()
                    for m in _MATH_EXPR_RE.finditer(text)
                    if any(ch.isdigit() for ch in m.group(0))
                    and any(op in m.group(0) for op in "+-*/%")
                ]
                if candidates:
                    return ("sympy_calc", {"expression": max(candidates, key=len)})
            return ("tool_parse_error_noop", {"reason": "no_parseable_expression"})

        if alarm_kind == AlarmKind.RETRIEVE_FACT:
            return [_extract_fact()]
        if alarm_kind == AlarmKind.EXECUTE_CALC:
            spec = _extract_calc()
            return [] if spec[0] == "tool_parse_error_noop" else [spec]
        if alarm_kind == AlarmKind.DUAL_GROUNDING:
            calc_spec = _extract_calc()
            specs = [_extract_fact()]
            if calc_spec[0] != "tool_parse_error_noop":
                specs.append(calc_spec)
            return specs
        return []

    def _normalize_tool_calls(
        self,
        extracted: ToolExtractorOutput,
        context_ids: List[int],
        alarm_kind: AlarmKind,
    ) -> List[ToolCallSpec]:
        if extracted is None:
            return self._default_tool_arg_extractor(context_ids, alarm_kind)

        if (
            isinstance(extracted, tuple)
            and len(extracted) == 2
            and isinstance(extracted[0], str)
            and isinstance(extracted[1], dict)
        ):
            return [(extracted[0], dict(extracted[1]))]

        if isinstance(extracted, (list, tuple)):
            calls: List[ToolCallSpec] = []
            for item in extracted:
                if (
                    isinstance(item, (tuple, list))
                    and len(item) == 2
                    and isinstance(item[0], str)
                    and isinstance(item[1], dict)
                ):
                    calls.append((item[0], dict(item[1])))
                else:
                    raise TypeError(
                        "Sequence returned by tool_arg_extractor must contain (tool_name, kwargs_dict) pairs."
                    )
            return calls

        if isinstance(extracted, dict):
            if not extracted:
                return self._default_tool_arg_extractor(context_ids, alarm_kind)
            registered = set(self.registry.list_tools())
            if all(isinstance(k, str) and k in registered and isinstance(v, dict) for k, v in extracted.items()):
                ordered: List[ToolCallSpec] = []
                if "hipporag_query" in extracted:
                    ordered.append(("hipporag_query", dict(extracted["hipporag_query"])))
                for k, v in extracted.items():
                    if k != "hipporag_query":
                        ordered.append((k, dict(v)))
                return ordered
            if "tool_name" in extracted:
                t_name = str(extracted["tool_name"])
                t_kwargs = {k: v for k, v in extracted.items() if k != "tool_name"}
                return [(t_name, t_kwargs)]
            if alarm_kind == AlarmKind.RETRIEVE_FACT:
                return [("hipporag_query", dict(extracted))]
            if alarm_kind == AlarmKind.EXECUTE_CALC:
                if "code" in extracted:
                    return [("python_sandbox", dict(extracted))]
                if "smt2_or_equations" in extracted:
                    return [("z3_solve", dict(extracted))]
                return [("sympy_calc", dict(extracted))]
            if alarm_kind == AlarmKind.DUAL_GROUNDING:
                calls = []
                if "query" in extracted:
                    calls.append(("hipporag_query", {"query": extracted["query"]}))
                if "expression" in extracted:
                    calc_kw = {k: extracted[k] for k in ("expression", "solve_for") if k in extracted}
                    calls.append(("sympy_calc", calc_kw))
                elif "code" in extracted:
                    calls.append(("python_sandbox", {"code": extracted["code"]}))
                elif "smt2_or_equations" in extracted:
                    z3_kw = {k: extracted[k] for k in ("smt2_or_equations", "variables") if k in extracted}
                    calls.append(("z3_solve", z3_kw))
                if not calls:
                    return self._default_tool_arg_extractor(context_ids, alarm_kind)
                has_fact = any(name == "hipporag_query" for name, _ in calls)
                has_calc = any(name != "hipporag_query" for name, _ in calls)
                if not has_fact:
                    calls = self._default_tool_arg_extractor(context_ids, AlarmKind.RETRIEVE_FACT) + calls
                if not has_calc:
                    calls = calls + self._default_tool_arg_extractor(context_ids, AlarmKind.EXECUTE_CALC)
                return calls

        raise TypeError(
            "tool_arg_extractor must return None, a kwargs dict, (tool_name, kwargs), "
            "or a sequence of (tool_name, kwargs) pairs."
        )

    def _inspect_forward_signature(self) -> Tuple[Dict[str, inspect.Parameter], bool]:
        target_fn = getattr(self.substrate.model, "forward", self.substrate.model)
        try:
            sig = inspect.signature(target_fn)
            params = dict(sig.parameters)
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            return params, has_var_kw
        except (TypeError, ValueError):
            return {}, False

    def _forward_model(
        self,
        input_ids: torch.Tensor,
        skip_routed_moe_layers: Optional[Set[int]] = None,
        past_key_values: Optional[Any] = None,
        use_cache: Optional[bool] = None,
    ) -> Any:
        params, has_var_kw = self._inspect_forward_signature()
        kwargs: Dict[str, Any] = {}

        cache_kwarg: Optional[str] = None
        if "past_key_values" in params:
            cache_kwarg = "past_key_values"
        elif "cache" in params:
            cache_kwarg = "cache"
        elif has_var_kw:
            cache_kwarg = "past_key_values"

        accepts_use_cache = ("use_cache" in params) or has_var_kw
        speculative_keys: List[str] = []

        if use_cache is True:
            if accepts_use_cache:
                kwargs["use_cache"] = True
                if "use_cache" not in params:
                    speculative_keys.append("use_cache")
            if cache_kwarg is not None and (cache_kwarg in params or past_key_values is not None):
                kwargs[cache_kwarg] = past_key_values
                if cache_kwarg not in params:
                    speculative_keys.append(cache_kwarg)
        elif use_cache is False and "use_cache" in params:
            kwargs["use_cache"] = False

        if "output_hidden_states" in params:
            kwargs["output_hidden_states"] = True
        elif has_var_kw and hasattr(self.substrate.model, "config"):
            kwargs["output_hidden_states"] = True
            speculative_keys.append("output_hidden_states")

        supports_native_skip = "skip_routed_moe_layers" in params
        has_skip_layers = skip_routed_moe_layers is not None and len(skip_routed_moe_layers) > 0

        def _invoke(call_kwargs: Dict[str, Any]) -> Any:
            try:
                return self.substrate.model(input_ids, **call_kwargs)
            except TypeError:
                if speculative_keys:
                    cleaned = dict(call_kwargs)
                    for k in speculative_keys:
                        cleaned.pop(k, None)
                    return self.substrate.model(input_ids, **cleaned)
                raise

        if skip_routed_moe_layers is not None and supports_native_skip:
            kwargs["skip_routed_moe_layers"] = skip_routed_moe_layers
            out = _invoke(kwargs)
            self.prefill_skip_invocations += 1
            self.last_prefill_skip_layers = set(skip_routed_moe_layers)
            self.prefill_skip_mode = "native_kwarg"
            return out

        if has_skip_layers:
            with self._passive_moe_prefill_skip(skip_routed_moe_layers) as patched_layers:
                out = _invoke(kwargs)
            if patched_layers:
                self.prefill_skip_invocations += 1
                self.last_prefill_skip_layers = set(skip_routed_moe_layers)
                self.prefill_skip_mode = "hf_moe_hook"
            return out

        return _invoke(kwargs)

    @staticmethod
    def _extract_outputs(
        outputs: Any,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        if isinstance(outputs, dict):
            logits = outputs["logits"]
            mtp_logits = outputs.get("mtp_logits")
            hidden = outputs.get("hidden_states")
        else:
            logits = outputs.logits
            mtp_logits = getattr(outputs, "mtp_logits", None)
            hidden = getattr(outputs, "hidden_states", None)

        if isinstance(hidden, (tuple, list)) and hidden:
            hidden = hidden[-1]
        if not isinstance(hidden, torch.Tensor):
            hidden = None
        return logits, mtp_logits, hidden

    @staticmethod
    def _extract_past_key_values(outputs: Any) -> Optional[Any]:
        if isinstance(outputs, dict):
            if "cache" in outputs and outputs["cache"] is not None:
                return outputs["cache"]
            if "past_key_values" in outputs and outputs["past_key_values"] is not None:
                return outputs["past_key_values"]
            return None

        inst_dict = getattr(outputs, "__dict__", {})
        dc_fields = getattr(type(outputs), "__dataclass_fields__", {})
        if "cache" in inst_dict or "cache" in dc_fields:
            val = getattr(outputs, "cache", None)
            if val is not None:
                return val
        if "past_key_values" in inst_dict or "past_key_values" in dc_fields:
            val = getattr(outputs, "past_key_values", None)
            if val is not None:
                return val
        pkv = getattr(outputs, "past_key_values", None)
        if pkv is None:
            pkv = getattr(outputs, "cache", None)
        return pkv

    @staticmethod
    def _is_clean_tool_output(raw_output: str) -> bool:
        upper = raw_output.strip().upper()
        if not upper:
            return False
        if upper.startswith(("TOOL_ERROR", "SANDBOX_ERROR", "SANDBOX_TIMEOUT", "ERROR:", "UNSAT")):
            return False
        if "TOOL_ERROR" in upper or "SANDBOX_ERROR" in upper or "SANDBOX_TIMEOUT" in upper:
            return False
        return True

    @staticmethod
    def _make_verified_step(
        tool_name: str,
        tool_kwargs: Dict[str, Any],
        raw_output: str,
    ) -> Dict[str, Any]:
        python_expr: Optional[str] = None
        if tool_name == "sympy_calc" and "expression" in tool_kwargs:
            python_expr = str(tool_kwargs["expression"])
        return {
            "tool_name": tool_name,
            "kwargs": dict(tool_kwargs),
            "output": str(raw_output),
            "python_expr": python_expr,
        }

    def _decode_stream_token_delta(
        self,
        streamed_ids: List[int],
        prev_stream_text: str,
        next_token_id: int,
    ) -> Tuple[str, str]:
        if self.tokenizer is not None and hasattr(self.tokenizer, "decode"):
            try:
                full = str(self.tokenizer.decode(streamed_ids, skip_special_tokens=True))
            except TypeError:
                full = str(self.tokenizer.decode(streamed_ids))
            if full.startswith(prev_stream_text):
                return full[len(prev_stream_text) :], full
            try:
                single = str(self.tokenizer.decode([next_token_id], skip_special_tokens=True))
            except TypeError:
                single = str(self.tokenizer.decode([next_token_id]))
            return single, full
        if 0 <= next_token_id < 128:
            ch = chr(next_token_id)
            return ch, prev_stream_text + ch
        return "", prev_stream_text

    @torch.no_grad()
    def decode(
        self,
        input_ids: Union[torch.Tensor, Sequence[int]],
        max_new_tokens: int = 32,
        eos_token_id: Optional[int] = None,
        tool_arg_extractor: Optional[ToolArgExtractor] = None,
        interrupt_cooldown_steps: Optional[int] = None,
        max_interrupts: Optional[int] = None,
        use_cache: Optional[bool] = None,
    ) -> LiveDecodeResult:
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be non-negative.")

        cooldown_steps = (
            self.interrupt_cooldown_steps
            if interrupt_cooldown_steps is None
            else interrupt_cooldown_steps
        )
        if cooldown_steps < 0:
            raise ValueError("interrupt_cooldown_steps must be non-negative.")

        use_cache_eff = self.use_cache if use_cache is None else bool(use_cache)
        extractor = tool_arg_extractor if tool_arg_extractor is not None else self.tool_arg_extractor
        interrupt_budget = (
            max_interrupts
            if max_interrupts is not None
            else (self.max_interrupts if self.max_interrupts is not None else max(max_new_tokens, 1))
        )

        device = self._infer_device()
        if isinstance(input_ids, torch.Tensor):
            ctx = input_ids.to(device=device, dtype=torch.long)
            if ctx.ndim == 1:
                ctx = ctx.unsqueeze(0)
            elif ctx.ndim != 2 or ctx.shape[0] != 1:
                raise ValueError("ArmstrongLiveDecoder expects input_ids of shape [seq_len] or [1, seq_len].")
        else:
            ctx = torch.tensor([list(input_ids)], dtype=torch.long, device=device)

        if ctx.shape[1] == 0:
            raise ValueError("input_ids must contain at least one token.")

        generated_ids: List[int] = []
        model_emitted_token_ids: List[int] = []
        interrupts_triggered: List[AlarmKind] = []
        observations_injected: List[str] = []
        step_regimes: List[ComputeRegime] = []
        trigger_positions: List[int] = []
        trigger_layers: List[List[int]] = []
        step_router_telemetry: List[Dict[str, Any]] = []
        obs_prefill_latency_ms = 0.0
        obs_tool_latency_ms = 0.0
        compiled_skills: List[str] = []
        verified_steps: List[Dict[str, Any]] = []
        last_compiled_trace_len = 0
        endogenous_triggers = 0
        astrocyte_loop_breaks = 0
        amygdala_escalations = 0
        grammar_suppressed_modalities: Set[AlarmKind] = set()

        if self.astrocyte is not None and hasattr(self.astrocyte, "reset_episode"):
            self.astrocyte.reset_episode(keep_hebbian=True)

        grammar_parser: Optional[StreamingCognitiveParser] = (
            StreamingCognitiveParser() if self.enable_cognitive_grammar else None
        )
        streamed_ids: List[int] = []
        prev_stream_text = ""

        self.prefill_skip_invocations = 0
        self.last_prefill_skip_layers = None
        self.prefill_skip_mode = None
        self.cached_decode_steps = 0
        self.last_past_key_values = None

        if max_new_tokens == 0:
            return LiveDecodeResult(
                generated_ids=generated_ids,
                interrupts_triggered=interrupts_triggered,
                observations_injected=observations_injected,
                step_regimes=step_regimes,
                compiled_skills=compiled_skills,
                endogenous_triggers=0,
            )

        def _maybe_auto_compile() -> None:
            nonlocal last_compiled_trace_len
            if (
                not self.auto_compile_skills
                or self.skill_compiler is None
                or len(verified_steps) < self.min_verified_steps_to_compile
                or len(verified_steps) <= last_compiled_trace_len
            ):
                return
            compile_fn = getattr(self.skill_compiler, "compile_from_verified_trace", None)
            if compile_fn is None:
                return
            last_compiled_trace_len = len(verified_steps)
            receipt = compile_fn(
                list(verified_steps),
                min_steps=self.min_verified_steps_to_compile,
            )
            if getattr(receipt, "accepted", False):
                t_name = str(getattr(receipt, "tool_name", ""))
                if t_name and t_name not in compiled_skills:
                    compiled_skills.append(t_name)

        prev_mtp_logits: Optional[torch.Tensor] = None
        cooldown_remaining = 0
        emitted_greedy_tokens = 0

        past_key_values: Optional[Any] = None
        cache_active = False
        prefill_done = False
        next_input_ids: Optional[torch.Tensor] = None
        cached_resume_outputs: Optional[
            Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]
        ] = None

        try:
            if self.acc is not None and hasattr(self.acc, "reset_episode"):
                self.acc.reset_episode()
            self.attach_hooks()
            while emitted_greedy_tokens < max_new_tokens:
                if self.acc is not None:
                    self.acc.reset_step()

                if cache_active and cached_resume_outputs is not None:
                    logits, mtp_logits, hidden = cached_resume_outputs
                    cached_resume_outputs = None
                elif cache_active and next_input_ids is not None:
                    outputs = self._forward_model(
                        next_input_ids,
                        past_key_values=past_key_values,
                        use_cache=True,
                    )
                    self.cached_decode_steps += 1
                    logits, mtp_logits, hidden = self._extract_outputs(outputs)
                    new_pkv = self._extract_past_key_values(outputs)
                    if new_pkv is not None:
                        past_key_values = new_pkv
                        self.last_past_key_values = past_key_values
                    else:
                        cache_active = False
                        past_key_values = None
                        next_input_ids = None
                else:
                    request_cache = use_cache_eff and not prefill_done
                    outputs = self._forward_model(
                        ctx,
                        past_key_values=None,
                        use_cache=True if request_cache else (False if not use_cache_eff else None),
                    )
                    logits, mtp_logits, hidden = self._extract_outputs(outputs)
                    if request_cache:
                        new_pkv = self._extract_past_key_values(outputs)
                        if new_pkv is not None:
                            past_key_values = new_pkv
                            self.last_past_key_values = past_key_values
                            cache_active = True
                    prefill_done = True

                if self.acc is not None:
                    alarm = self.acc.evaluate_alarm()
                else:
                    alarm = NociceptiveAlarm(
                        kind=AlarmKind.NONE,
                        peak_fact_mass=0.0,
                        peak_calc_mass=0.0,
                        trigger_layers=[],
                        epistemic_hunger=0.0,
                    )
                fe = self.mtp.measure(logits, prev_mtp_logits)
                step_regimes.append(fe.regime)

                compiled_tools = [
                    name
                    for name, spec in self.registry.get_specs().items()
                    if spec.origin == "cerebellum_compiled"
                ]
                _ = self.basal.decide(
                    alarm=alarm,
                    fe=fe,
                    available_cerebellar_tools=compiled_tools,
                )

                if self.amygdala is not None:
                    ctx_tail_text = self._decode_context_text(ctx[0].tolist()[-64:])
                    amy_res = self.amygdala.assess(
                        action_text=ctx_tail_text,
                        epistemic_hunger=alarm.epistemic_hunger,
                        mtp_surprise=fe.variational_surprise,
                        token_entropy=float(getattr(fe, "cortical_entropy", 0.0)),
                    )
                    if amy_res.force_d2_escalation:
                        amygdala_escalations += 1
                        if self.basal_ganglia_gate is not None:
                            bg_dec = self.basal_ganglia_gate.arbitrate(
                                alarm, fe, available_cerebellar_tools=compiled_tools
                            )
                            _ = self.amygdala.escalate_basal_decision(bg_dec, amy_res)

                should_interrupt = (
                    self.acc is not None
                    and alarm.kind in (AlarmKind.EXECUTE_CALC, AlarmKind.RETRIEVE_FACT, AlarmKind.DUAL_GROUNDING)
                    and cooldown_remaining == 0
                    and len(interrupts_triggered) < interrupt_budget
                )

                if should_interrupt:
                    interrupts_triggered.append(alarm.kind)
                    trigger_positions.append(len(model_emitted_token_ids))
                    trigger_layers.append(list(getattr(alarm, "trigger_layers", [])))
                    # Issue 1.6: block repeat firing unconditionally, even if tool calls return nothing
                    if self.acc is not None and hasattr(self.acc, "notify_obs_injected"):
                        self.acc.notify_obs_injected(alarm.kind)
                    grammar_suppressed_modalities.add(alarm.kind)

                    ctx_list = ctx[0].tolist()
                    extracted = extractor(ctx_list, alarm.kind) if extractor is not None else None
                    tool_calls = self._normalize_tool_calls(extracted, ctx_list, alarm.kind)

                    step_obs: List[str] = []
                    t_tool_start = time.perf_counter()
                    for tool_name, tool_kwargs in tool_calls:
                        call_succeeded = True
                        try:
                            raw_output = str(self.registry.call(tool_name, **tool_kwargs))
                        except Exception as exc:
                            call_succeeded = False
                            raw_output = f"TOOL_ERROR ({tool_name}): {exc}"
                        if not raw_output.strip():
                            continue
                        if call_succeeded and self._is_clean_tool_output(raw_output):
                            verified_steps.append(
                                self._make_verified_step(tool_name, tool_kwargs, raw_output)
                            )
                        filtered_obs = self.thalamus.filter_tool_observation(tool_name, raw_output)
                        observations_injected.append(filtered_obs)
                        step_obs.append(filtered_obs)
                    obs_tool_latency_ms += (time.perf_counter() - t_tool_start) * 1000.0

                    _maybe_auto_compile()

                    prefill_logits: Optional[torch.Tensor] = None
                    post_obs_hidden: Optional[torch.Tensor] = None
                    prefill_mtp_logits: Optional[torch.Tensor] = None
                    if step_obs:
                        obs_text = "\n".join(step_obs)
                        obs_ids = self.encode_observation(obs_text)
                        obs_tensor = torch.tensor([obs_ids], dtype=torch.long, device=device)
                        ctx = torch.cat([ctx, obs_tensor], dim=1)
                        generated_ids.extend(obs_ids)

                        skip_layers = self.thalamus.prefill_skip_layers()
                        self._in_passive_prefill = True
                        t_prefill_start = time.perf_counter()
                        try:
                            if cache_active:
                                prefill_outputs = self._forward_model(
                                    obs_tensor,
                                    skip_routed_moe_layers=skip_layers,
                                    past_key_values=past_key_values,
                                    use_cache=True,
                                )
                            else:
                                prefill_outputs = self._forward_model(
                                    ctx,
                                    skip_routed_moe_layers=skip_layers,
                                    use_cache=False if not use_cache_eff else None,
                                )
                        finally:
                            self._in_passive_prefill = False
                            obs_prefill_latency_ms += (time.perf_counter() - t_prefill_start) * 1000.0
                        prefill_logits, prefill_mtp_logits, post_obs_hidden = self._extract_outputs(prefill_outputs)
                        if cache_active:
                            post_obs_pkv = self._extract_past_key_values(prefill_outputs)
                            if post_obs_pkv is not None:
                                past_key_values = post_obs_pkv
                                self.last_past_key_values = past_key_values
                            else:
                                cache_active = False
                                past_key_values = None
                                next_input_ids = None

                    if cache_active:
                        if prefill_logits is not None:
                            cached_resume_outputs = (prefill_logits, prefill_mtp_logits, post_obs_hidden)
                        else:
                            cached_resume_outputs = (logits, mtp_logits, hidden)
                        next_input_ids = None

                    prev_mtp_logits = prefill_mtp_logits if prefill_mtp_logits is not None else mtp_logits
                    cooldown_remaining = cooldown_steps
                    continue

                if cooldown_remaining > 0:
                    cooldown_remaining -= 1

                prev_mtp_logits = mtp_logits
                next_token_id = int(torch.argmax(logits[:, -1, :], dim=-1).item())
                with torch.no_grad():
                    step_probs = torch.softmax(logits[:, -1, :].float(), dim=-1)
                    max_p = float(step_probs.max().item())
                    tok_ent = float((-(step_probs * torch.log(step_probs.clamp_min(1e-12))).sum()).item())
                step_router_telemetry.append(
                    {
                        "step": len(model_emitted_token_ids),
                        "token_id": next_token_id,
                        "token_entropy": round(tok_ent, 6),
                        "max_prob": round(max_p, 6),
                        "mtp_kl": round(float(fe.kl_divergence), 6),
                        "peak_fact_mass": round(float(alarm.peak_fact_mass), 6),
                        "peak_calc_mass": round(float(alarm.peak_calc_mass), 6),
                    }
                )
                next_tok = torch.tensor([[next_token_id]], dtype=torch.long, device=device)
                ctx = torch.cat([ctx, next_tok], dim=1)
                next_input_ids = next_tok if cache_active else None
                generated_ids.append(next_token_id)
                model_emitted_token_ids.append(next_token_id)
                emitted_greedy_tokens += 1

                if self.astrocyte is not None:
                    win_key = ":".join(str(t) for t in generated_ids[-3:]) if generated_ids else "empty"
                    astro_out = self.astrocyte.step(
                        state_key=win_key,
                        prediction_error=min(2.0, fe.variational_surprise),
                        basal_signal=0.45,
                        apical_signal=min(1.0, fe.kl_divergence),
                        progressed=bool(len(set(generated_ids[-4:])) >= min(4, len(generated_ids))),
                        epistemic_hunger=alarm.epistemic_hunger,
                    )
                    if astro_out.break_loop:
                        astrocyte_loop_breaks += 1
                        break

                if grammar_parser is not None:
                    streamed_ids.append(next_token_id)
                    chunk, prev_stream_text = self._decode_stream_token_delta(
                        streamed_ids, prev_stream_text, next_token_id
                    )
                    grammar_events = grammar_parser.feed(chunk)
                    trigger_events = [
                        ev
                        for ev in grammar_events
                        if ev.kind in (GrammarEventKind.NOCICEPT, GrammarEventKind.CALL)
                    ]
                    if trigger_events and len(interrupts_triggered) < interrupt_budget:
                        endo_calls: List[ToolCallSpec] = []
                        mapped_alarm = AlarmKind.EXECUTE_CALC
                        ctx_list = ctx[0].tolist()
                        for ev in trigger_events:
                            if ev.kind == GrammarEventKind.CALL:
                                t_name = ev.tool_name or ""
                                if t_name:
                                    mapped_alarm = (
                                        AlarmKind.RETRIEVE_FACT
                                        if t_name == "hipporag_query"
                                        else AlarmKind.EXECUTE_CALC
                                    )
                                    if mapped_alarm not in grammar_suppressed_modalities:
                                        endo_calls.append((t_name, dict(ev.kwargs)))
                            elif ev.kind == GrammarEventKind.NOCICEPT:
                                organ = (ev.organ or "CALC").upper()
                                mapped_alarm = (
                                    AlarmKind.RETRIEVE_FACT
                                    if organ == "FACT"
                                    else AlarmKind.EXECUTE_CALC
                                )
                                if mapped_alarm not in grammar_suppressed_modalities:
                                    extracted = extractor(ctx_list, mapped_alarm) if extractor is not None else None
                                    endo_calls.extend(
                                        self._normalize_tool_calls(extracted, ctx_list, mapped_alarm)
                                    )

                        # Issue 1.6: block repeat firing on the grammar path too (even when tool output is empty)
                        if mapped_alarm not in grammar_suppressed_modalities and (endo_calls or trigger_events):
                            grammar_suppressed_modalities.add(mapped_alarm)
                            if self.acc is not None and hasattr(self.acc, "notify_obs_injected"):
                                self.acc.notify_obs_injected(mapped_alarm)
                            if endo_calls:
                                endogenous_triggers += 1
                                interrupts_triggered.append(mapped_alarm)
                                step_obs = []
                                for tool_name, tool_kwargs in endo_calls:
                                    call_succeeded = True
                                    try:
                                        raw_output = str(self.registry.call(tool_name, **tool_kwargs))
                                    except Exception as exc:
                                        call_succeeded = False
                                        raw_output = f"TOOL_ERROR ({tool_name}): {exc}"
                                    if not raw_output.strip():
                                        continue
                                    if call_succeeded and self._is_clean_tool_output(raw_output):
                                        verified_steps.append(
                                            self._make_verified_step(tool_name, tool_kwargs, raw_output)
                                        )
                                    filtered_obs = self.thalamus.filter_tool_observation(tool_name, raw_output)
                                    observations_injected.append(filtered_obs)
                                    step_obs.append(filtered_obs)

                                _maybe_auto_compile()

                                if step_obs:
                                    obs_text = "\n".join(step_obs)
                                    obs_ids = self.encode_observation(obs_text)
                                    obs_tensor = torch.tensor([obs_ids], dtype=torch.long, device=device)
                                    ctx = torch.cat([ctx, obs_tensor], dim=1)
                                    generated_ids.extend(obs_ids)

                                    if cache_active and next_input_ids is not None:
                                        tok_outputs = self._forward_model(
                                            next_input_ids,
                                            past_key_values=past_key_values,
                                            use_cache=True,
                                        )
                                        self.cached_decode_steps += 1
                                        tok_pkv = self._extract_past_key_values(tok_outputs)
                                        if tok_pkv is not None:
                                            past_key_values = tok_pkv
                                            self.last_past_key_values = past_key_values
                                        else:
                                            cache_active = False
                                            past_key_values = None
                                        next_input_ids = None

                                    skip_layers = self.thalamus.prefill_skip_layers()
                                    self._in_passive_prefill = True
                                    try:
                                        if cache_active:
                                            prefill_outputs = self._forward_model(
                                                obs_tensor,
                                                skip_routed_moe_layers=skip_layers,
                                                past_key_values=past_key_values,
                                                use_cache=True,
                                            )
                                        else:
                                            prefill_outputs = self._forward_model(
                                                ctx,
                                                skip_routed_moe_layers=skip_layers,
                                                use_cache=False if not use_cache_eff else None,
                                            )
                                    finally:
                                        self._in_passive_prefill = False

                                    prefill_logits, prefill_mtp_logits, post_obs_hidden = self._extract_outputs(
                                        prefill_outputs
                                    )
                                    if cache_active:
                                        post_obs_pkv = self._extract_past_key_values(prefill_outputs)
                                        if post_obs_pkv is not None:
                                            past_key_values = post_obs_pkv
                                            self.last_past_key_values = past_key_values
                                            cached_resume_outputs = (
                                                prefill_logits,
                                                prefill_mtp_logits,
                                                post_obs_hidden,
                                            )
                                            next_input_ids = None
                                        else:
                                            cache_active = False
                                            past_key_values = None
                                            next_input_ids = None

                                    prev_mtp_logits = (
                                        prefill_mtp_logits if prefill_mtp_logits is not None else prev_mtp_logits
                                    )
                                    streamed_ids.clear()
                                    prev_stream_text = ""

                if eos_token_id is not None and next_token_id == eos_token_id:
                    break
        finally:
            self._in_passive_prefill = False
            self.detach_hooks()

        _maybe_auto_compile()

        return LiveDecodeResult(
            generated_ids=generated_ids,
            interrupts_triggered=interrupts_triggered,
            observations_injected=observations_injected,
            step_regimes=step_regimes,
            compiled_skills=compiled_skills,
            endogenous_triggers=endogenous_triggers,
            astrocyte_loop_breaks=astrocyte_loop_breaks,
            amygdala_escalations=amygdala_escalations,
            model_emitted_token_ids=model_emitted_token_ids,
            obs_prefill_latency_ms=round(obs_prefill_latency_ms, 4),
            obs_tool_latency_ms=round(obs_tool_latency_ms, 4),
            trigger_positions=trigger_positions,
            trigger_layers=trigger_layers,
            step_router_telemetry=step_router_telemetry,
        )
