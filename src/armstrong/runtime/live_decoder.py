from __future__ import annotations

from dataclasses import dataclass
import inspect
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union
import torch

from armstrong.cerebellum.mcp_hot_registry import McpHotToolRegistry
from armstrong.cortex.cale_mask_runtime import CaleMoEMaskRuntime
from armstrong.cortex.substrate import CorticalSubstrate
from armstrong.memory.titans_adapter import TitansSurpriseMemory
from armstrong.runtime.orchestrator import ArmstrongBrainOrchestrator
from armstrong.subcortical.acc_ghost_monitor import AccGhostMonitor, AlarmKind
from armstrong.subcortical.mtp_free_energy import ComputeRegime, MtpFreeEnergyMonitor
from armstrong.subcortical.thalamus_gate import ThalamusSensoryGate


ToolCallSpec = Tuple[str, Dict[str, Any]]
ToolExtractorOutput = Union[
    None,
    Dict[str, Any],
    ToolCallSpec,
    Sequence[ToolCallSpec],
]
ToolArgExtractor = Callable[[List[int], AlarmKind], ToolExtractorOutput]

_MATH_EXPR_RE = re.compile(r"[-+*/%()0-9.\s**]+")
_PYTHON_FENCE_RE = re.compile(r"```(?:python|py)\s*(.*?)```", re.DOTALL | re.IGNORECASE)


@dataclass
class LiveDecodeResult:
    """
    Structured trace returned by `ArmstrongLiveDecoder.decode(...)`.

    Attributes:
        generated_ids: All token IDs appended after the prompt, including any injected
            `<obs>...</obs>` observation token spans and subsequent greedy emitted tokens.
        interrupts_triggered: Ordered list of ACC nociceptive alarms (`AlarmKind`) that
            halted greedy emission and triggered subcortical organ offload.
        observations_injected: Thalamus-compressed `<obs tool='...'>...</obs>` payloads
            injected into the cortical stream during decoding.
        step_regimes: Per-step `ComputeRegime` recorded by `MtpFreeEnergyMonitor` on
            every decoding step.
        titans_writes: Number of surprise-gated fast-weight memory writes committed by
            `TitansSurpriseMemory` during decoding.
    """

    generated_ids: List[int]
    interrupts_triggered: List[AlarmKind]
    observations_injected: List[str]
    step_regimes: List[ComputeRegime]
    titans_writes: int


class ArmstrongLiveDecoder:
    """
    Autoregressive token-by-token live decoder for Project Armstrong.

    Runs greedy decoding over `CorticalSubstrate` with:
      - `CaleMoEMaskRuntime` non-destructive MoE masking + REAP renormalization,
      - `AccGhostMonitor` pre-mask Ghost-Receptor nociception (`GHOST_FACT` / `GHOST_CALC`),
      - `MtpFreeEnergyMonitor` per-step NEXTN variational surprise & System 1/2 tracking,
      - `McpHotToolRegistry` deterministic offload (`sympy_calc`, `python_sandbox`, `z3_solve`, `hipporag_query`),
      - `ThalamusSensoryGate` observation compression and passive late-layer MoE prefill-skip,
      - `TitansSurpriseMemory` surprise-gated test-time fast-weight binding.

    `tool_arg_extractor(context_ids, alarm_kind)` contract:
      Receives `(context_ids: List[int], alarm_kind: AlarmKind)` and may return:
        - `None`: invoke the built-in default extractor.
        - `dict`: kwargs dict auto-routed by `alarm_kind` and keys:
            * `RETRIEVE_FACT`: `{"query": ...}` -> `hipporag_query`
            * `EXECUTE_CALC`: `{"code": ...}` -> `python_sandbox`,
              `{"smt2_or_equations": ...}` -> `z3_solve`,
              `{"expression": ...}` -> `sympy_calc` (or explicit `{"tool_name": ..., ...}`)
            * `DUAL_GROUNDING`: combined flat kwargs (e.g. `{"query": ..., "expression": ...}`)
              or tool-keyed nested dict (e.g. `{"hipporag_query": {...}, "sympy_calc": {...}}`).
        - `(tool_name, kwargs)`: single explicit organ call.
        - `[(tool_name, kwargs), ...]`: explicit sequence of organ calls (empty list skips calls).
    """

    def __init__(
        self,
        substrate: CorticalSubstrate,
        cale_runtime: CaleMoEMaskRuntime,
        acc: AccGhostMonitor,
        mtp: MtpFreeEnergyMonitor,
        thalamus: ThalamusSensoryGate,
        titans: TitansSurpriseMemory,
        registry: McpHotToolRegistry,
        tokenizer: Optional[Any] = None,
        tool_arg_extractor: Optional[ToolArgExtractor] = None,
        interrupt_cooldown_steps: int = 4,
        max_interrupts: Optional[int] = None,
    ) -> None:
        if interrupt_cooldown_steps < 0:
            raise ValueError("interrupt_cooldown_steps must be non-negative.")
        self.substrate = substrate
        self.cale_runtime = cale_runtime
        self.acc = acc
        self.mtp = mtp
        self.thalamus = thalamus
        self.titans = titans
        self.registry = registry
        self.tokenizer = tokenizer
        self.tool_arg_extractor = tool_arg_extractor
        self.interrupt_cooldown_steps = interrupt_cooldown_steps
        self.max_interrupts = max_interrupts

        self._in_passive_prefill: bool = False
        self.prefill_skip_invocations: int = 0
        self.last_prefill_skip_layers: Optional[Set[int]] = None

    @classmethod
    def from_orchestrator(
        cls,
        orchestrator: ArmstrongBrainOrchestrator,
        tokenizer: Optional[Any] = None,
        tool_arg_extractor: Optional[ToolArgExtractor] = None,
        interrupt_cooldown_steps: int = 4,
        max_interrupts: Optional[int] = None,
    ) -> "ArmstrongLiveDecoder":
        """Constructs a live decoder directly from an initialized `ArmstrongBrainOrchestrator`."""
        return cls(
            substrate=orchestrator.substrate,
            cale_runtime=orchestrator.mask_runtime,
            acc=orchestrator.acc,
            mtp=orchestrator.mtp_monitor,
            thalamus=orchestrator.thalamus,
            titans=orchestrator.titans,
            registry=orchestrator.registry,
            tokenizer=tokenizer,
            tool_arg_extractor=tool_arg_extractor,
            interrupt_cooldown_steps=interrupt_cooldown_steps,
            max_interrupts=max_interrupts,
        )

    def _make_router_interceptor(self) -> Callable[[int, torch.Tensor], torch.Tensor]:
        if hasattr(self.cale_runtime, "make_router_interceptor"):
            cale_fn = self.cale_runtime.make_router_interceptor()
        elif hasattr(self.cale_runtime, "mask_router_logits"):
            cale_fn = self.cale_runtime.mask_router_logits
        else:
            raise AttributeError(
                "cale_runtime must expose `make_router_interceptor()` or `mask_router_logits(layer_idx, logits)`."
            )

        def _intercept(layer_idx: int, router_logits: torch.Tensor) -> torch.Tensor:
            cale_acc = getattr(self.cale_runtime, "acc_monitor", None)
            if self._in_passive_prefill:
                # Apply Cale masking without mutating ACC nociceptor state during observation prefill.
                if cale_acc is not None:
                    self.cale_runtime.acc_monitor = None
                    try:
                        return cale_fn(layer_idx, router_logits)
                    finally:
                        self.cale_runtime.acc_monitor = cale_acc
                return cale_fn(layer_idx, router_logits)

            # Observe raw pre-mask router logits once via self.acc before Cale masking.
            if cale_acc is not self.acc:
                self.acc.observe_layer_logits(layer_idx, router_logits)
            return cale_fn(layer_idx, router_logits)

        return _intercept

    def attach_hooks(self) -> None:
        """Attaches combined ACC Ghost-Receptor + Cale MoE masking hooks to the substrate."""
        self.substrate.attach_router_hooks(interceptor=self._make_router_interceptor())

    def detach_hooks(self) -> None:
        """Removes all active router hooks from the substrate."""
        self.substrate.clear_hooks()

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
        """
        Converts `<obs>...</obs>` observation text into valid token IDs `< vocab_size`.

        Uses `self.tokenizer` when provided (supports Hugging Face tokenizers with `.encode(...)`
        or plain `Callable[[str], Sequence[int]]`), falling back to a deterministic UTF-8 byte
        encoder modulo `vocab_size` for `SyntheticQwen36MoE` CPU testing.
        """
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

        if not encoded:
            encoded = [0]
        return encoded

    def _decode_context_text(self, context_ids: List[int]) -> str:
        if self.tokenizer is not None and hasattr(self.tokenizer, "decode"):
            try:
                return str(self.tokenizer.decode(context_ids, skip_special_tokens=True))
            except TypeError:
                return str(self.tokenizer.decode(context_ids))
        # Best-effort printable ASCII reconstruction when using byte fallback
        tail_bytes = bytes(t for t in context_ids[-256:] if 32 <= t <= 126)
        return tail_bytes.decode("ascii", errors="ignore")

    def _default_tool_arg_extractor(
        self,
        context_ids: List[int],
        alarm_kind: AlarmKind,
    ) -> List[ToolCallSpec]:
        text = self._decode_context_text(context_ids).strip()

        def _extract_fact() -> ToolCallSpec:
            query = text[-256:].strip() if text else " ".join(str(t) for t in context_ids[-16:])
            if not query:
                query = "context"
            return ("hipporag_query", {"query": query})

        def _extract_calc() -> ToolCallSpec:
            if text:
                py_match = _PYTHON_FENCE_RE.search(text)
                if py_match and py_match.group(1).strip():
                    return ("python_sandbox", {"code": py_match.group(1).strip()})
                if "(assert" in text or "(declare-" in text or "==" in text:
                    return ("z3_solve", {"smt2_or_equations": text})
                # Find the longest arithmetic expression containing digits and an operator
                candidates = [
                    m.group(0).strip()
                    for m in _MATH_EXPR_RE.finditer(text)
                    if any(ch.isdigit() for ch in m.group(0))
                    and any(op in m.group(0) for op in "+-*/%")
                ]
                if candidates:
                    best = max(candidates, key=len)
                    return ("sympy_calc", {"expression": best})

            # Deterministic synthetic fallback for raw integer token IDs (e.g. SyntheticQwen36MoE)
            if len(context_ids) >= 2:
                expr = f"{context_ids[-2]} + {context_ids[-1]}"
            elif context_ids:
                expr = f"{context_ids[-1]} * 1"
            else:
                expr = "0"
            return ("sympy_calc", {"expression": expr})

        if alarm_kind == AlarmKind.RETRIEVE_FACT:
            return [_extract_fact()]
        if alarm_kind == AlarmKind.EXECUTE_CALC:
            return [_extract_calc()]
        if alarm_kind == AlarmKind.DUAL_GROUNDING:
            return [_extract_fact(), _extract_calc()]
        return []

    def _normalize_tool_calls(
        self,
        extracted: ToolExtractorOutput,
        context_ids: List[int],
        alarm_kind: AlarmKind,
    ) -> List[ToolCallSpec]:
        if extracted is None:
            return self._default_tool_arg_extractor(context_ids, alarm_kind)

        # Single (tool_name, kwargs) pair
        if (
            isinstance(extracted, tuple)
            and len(extracted) == 2
            and isinstance(extracted[0], str)
            and isinstance(extracted[1], dict)
        ):
            return [(extracted[0], dict(extracted[1]))]

        # Sequence of (tool_name, kwargs) pairs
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

        # Dict form: either {tool_name: kwargs_dict, ...} or flat kwargs dict
        if isinstance(extracted, dict):
            if not extracted:
                return self._default_tool_arg_extractor(context_ids, alarm_kind)

            registered = set(self.registry.list_tools())
            if all(isinstance(k, str) and k in registered and isinstance(v, dict) for k, v in extracted.items()):
                ordered: List[ToolCallSpec] = []
                # Run fact retrieval first when both fact and calc organs are supplied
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
                # Ensure both grounding sides execute if a flat dict only supplied one side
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

    def _forward_model(
        self,
        input_ids: torch.Tensor,
        skip_routed_moe_layers: Optional[Set[int]] = None,
    ) -> Any:
        target_fn = getattr(self.substrate.model, "forward", self.substrate.model)
        kwargs: Dict[str, Any] = {}
        passed_skip = False

        try:
            sig = inspect.signature(target_fn)
            params = sig.parameters
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        except (TypeError, ValueError):
            params = {}
            has_var_kw = False

        if skip_routed_moe_layers is not None and ("skip_routed_moe_layers" in params or has_var_kw):
            kwargs["skip_routed_moe_layers"] = skip_routed_moe_layers
            passed_skip = True

        if "output_hidden_states" in params:
            kwargs["output_hidden_states"] = True

        try:
            out = self.substrate.model(input_ids, **kwargs)
        except TypeError:
            if passed_skip:
                kwargs.pop("skip_routed_moe_layers", None)
                passed_skip = False
                out = self.substrate.model(input_ids, **kwargs)
            else:
                raise

        if passed_skip and skip_routed_moe_layers is not None:
            self.prefill_skip_invocations += 1
            self.last_prefill_skip_layers = set(skip_routed_moe_layers)

        return out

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

    def _maybe_write_titans(
        self,
        query_hidden: Optional[torch.Tensor],
        target_hidden: Optional[torch.Tensor],
        surprise_score: float,
    ) -> bool:
        if query_hidden is None:
            return False
        verified = target_hidden if target_hidden is not None else query_hidden
        if query_hidden.shape[-1] != self.titans.hidden_size or verified.shape[-1] != self.titans.hidden_size:
            return False

        titans_device = self.titans.fast_M.device
        q_state = query_hidden[:, -1:, :].to(device=titans_device)
        t_state = verified[:, -1:, :].to(device=titans_device)
        return self.titans.surprise_gated_write(
            query_state=q_state,
            verified_target_state=t_state,
            surprise_score=surprise_score,
        )

    @torch.no_grad()
    def decode(
        self,
        input_ids: Union[torch.Tensor, Sequence[int]],
        max_new_tokens: int = 32,
        eos_token_id: Optional[int] = None,
        tool_arg_extractor: Optional[ToolArgExtractor] = None,
        interrupt_cooldown_steps: Optional[int] = None,
        max_interrupts: Optional[int] = None,
    ) -> LiveDecodeResult:
        """
        Runs live autoregressive decoding with real-time Ghost-Receptor interrupts,
        Thalamus-gated observation injection, passive MoE prefill-skip, and Titans memory writes.
        """
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be non-negative.")

        cooldown_steps = (
            self.interrupt_cooldown_steps
            if interrupt_cooldown_steps is None
            else interrupt_cooldown_steps
        )
        if cooldown_steps < 0:
            raise ValueError("interrupt_cooldown_steps must be non-negative.")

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
        interrupts_triggered: List[AlarmKind] = []
        observations_injected: List[str] = []
        step_regimes: List[ComputeRegime] = []
        titans_writes = 0

        self.prefill_skip_invocations = 0
        self.last_prefill_skip_layers = None

        if max_new_tokens == 0:
            return LiveDecodeResult(
                generated_ids=generated_ids,
                interrupts_triggered=interrupts_triggered,
                observations_injected=observations_injected,
                step_regimes=step_regimes,
                titans_writes=titans_writes,
            )

        prev_mtp_logits: Optional[torch.Tensor] = None
        cooldown_remaining = 0
        emitted_greedy_tokens = 0

        self.attach_hooks()
        try:
            while emitted_greedy_tokens < max_new_tokens:
                self.acc.reset_step()
                outputs = self._forward_model(ctx)
                logits, mtp_logits, hidden = self._extract_outputs(outputs)

                alarm = self.acc.evaluate_alarm()
                fe = self.mtp.measure(logits, prev_mtp_logits)
                step_regimes.append(fe.regime)

                should_interrupt = (
                    alarm.kind in (AlarmKind.EXECUTE_CALC, AlarmKind.RETRIEVE_FACT, AlarmKind.DUAL_GROUNDING)
                    and cooldown_remaining == 0
                    and len(interrupts_triggered) < interrupt_budget
                )

                if should_interrupt:
                    interrupts_triggered.append(alarm.kind)
                    ctx_list = ctx[0].tolist()
                    extracted = extractor(ctx_list, alarm.kind) if extractor is not None else None
                    tool_calls = self._normalize_tool_calls(extracted, ctx_list, alarm.kind)

                    step_obs: List[str] = []
                    for tool_name, tool_kwargs in tool_calls:
                        try:
                            raw_output = str(self.registry.call(tool_name, **tool_kwargs))
                        except Exception as exc:
                            raw_output = f"TOOL_ERROR ({tool_name}): {exc}"
                        filtered_obs = self.thalamus.filter_tool_observation(tool_name, raw_output)
                        observations_injected.append(filtered_obs)
                        step_obs.append(filtered_obs)

                    post_obs_hidden: Optional[torch.Tensor] = None
                    prefill_mtp_logits: Optional[torch.Tensor] = None
                    if step_obs:
                        obs_text = "\n".join(step_obs)
                        obs_ids = self.encode_observation(obs_text)
                        obs_tensor = torch.tensor([obs_ids], dtype=torch.long, device=device)
                        ctx = torch.cat([ctx, obs_tensor], dim=1)
                        generated_ids.extend(obs_ids)

                        # Passive observation ingestion with Thalamus late-layer MoE prefill-skip
                        skip_layers = self.thalamus.prefill_skip_layers()
                        self._in_passive_prefill = True
                        try:
                            prefill_outputs = self._forward_model(
                                ctx,
                                skip_routed_moe_layers=skip_layers,
                            )
                        finally:
                            self._in_passive_prefill = False
                        _, prefill_mtp_logits, post_obs_hidden = self._extract_outputs(prefill_outputs)

                    surprise_score = max(fe.variational_surprise, alarm.epistemic_hunger * 3.0)
                    if self._maybe_write_titans(hidden, post_obs_hidden, surprise_score):
                        titans_writes += 1

                    prev_mtp_logits = prefill_mtp_logits if prefill_mtp_logits is not None else mtp_logits
                    cooldown_remaining = cooldown_steps
                    # Halt greedy token emission for this interrupt step and resume on updated context
                    continue

                if cooldown_remaining > 0:
                    cooldown_remaining -= 1

                prev_mtp_logits = mtp_logits
                next_token_id = int(torch.argmax(logits[:, -1, :], dim=-1).item())
                next_tok = torch.tensor([[next_token_id]], dtype=torch.long, device=device)
                ctx = torch.cat([ctx, next_tok], dim=1)
                generated_ids.append(next_token_id)
                emitted_greedy_tokens += 1

                if eos_token_id is not None and next_token_id == eos_token_id:
                    break
        finally:
            self._in_passive_prefill = False
            self.detach_hooks()

        return LiveDecodeResult(
            generated_ids=generated_ids,
            interrupts_triggered=interrupts_triggered,
            observations_injected=observations_injected,
            step_regimes=step_regimes,
            titans_writes=titans_writes,
        )
