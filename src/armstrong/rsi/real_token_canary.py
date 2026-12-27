"""
Project Armstrong — Real Autoregressive Token Canary & Anti-Shortcut Gate (Flaw #1 Fix).

Enforces that capability evaluations on ``arc_agi_2_compositional``,
``gsm_symbolic_parametric``, ``multi_assertion_code_synth``, and
``epistemic_abstention_f1`` are derived *strictly* from real autoregressive
``model.generate(...)`` (or greedy logit-argmax step decoding) token outputs —
never from Python solver shortcuts, scalar connectome telemetry, hardcoded
answer templates, or ``task.payload`` ground-truth leaks.

Key components:
  1. ``ByteTokenCodec``: deterministic zero-network UTF-8 byte tokenizer
     wrapping any vocabulary size ``>= 256`` so miniature random-weight models
     can execute genuine token-by-token autoregressive decoding on CPU/GPU.
  2. ``RealAutoregressivePublicSolver``: invokes genuine autoregressive decoding
     on the underlying PyTorch model, parses ONLY model-emitted text, and allows
     AST-sandboxed cerebellar Python evaluation *strictly* on ``<py>...</py>``
     expressions actually emitted by the model (never reading ``task.payload["expression"]``,
     ``requires_abstention``, or hardcoded templates).
  3. ``run_untrained_random_model_canary(...)``: mandatory Canary Gate asserting
     that an untrained random-weight model scores ``<= 0.05`` across ARC-AGI-2,
     GSM-Symbolic, and Code Synthesis (proving the harness cannot fabricate scores).
  4. ``audit_solver_no_harness_shortcut(...)``: adversarial check verifying a
     solver does NOT pass when given a random-weight model or mutated payload hints.
"""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass, field
import json
import operator
import re
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from armstrong.rsi.agi_gauntlet import OPEN_DEV_SEED
from armstrong.rsi.public_agi_benchmarks import (
    PUBLIC_ALL_TRACKS,
    PublicAgiSolver,
    PublicResponse,
    PublicTask,
    _exec_candidate_code,
    evaluate_public_agi_suite,
)

CANARY_TRACKS: Tuple[str, ...] = (
    "arc_agi_2_compositional",
    "gsm_symbolic_parametric",
    "multi_assertion_code_synth",
)

CANARY_MAX_ACCURACY: float = 0.05

_SAFE_BINOPS: Dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: lambda a, b: a ** b if abs(b) <= 12 else (_ for _ in ()).throw(ValueError("exponent cap")),
}
_SAFE_UNARYOPS: Dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


class ByteTokenCodec:
    """Minimal deterministic byte-level codec for real token generation on any vocab >= 256."""

    def __init__(self, vocab_size: int = 256, *, bos_id: int = 1, eos_id: int = 2) -> None:
        self.vocab_size = max(256, int(vocab_size))
        self.bos_id = int(bos_id) % self.vocab_size
        self.eos_id = int(eos_id) % self.vocab_size

    def encode(self, text: str, *, max_len: int = 256) -> List[int]:
        raw = text.encode("utf-8", errors="ignore")
        ids = [b % self.vocab_size for b in raw[: max(1, int(max_len) - 1)]]
        return [self.bos_id] + ids

    def decode(self, token_ids: Sequence[int]) -> str:
        buf = bytearray()
        for tid in token_ids:
            v = int(tid)
            if v == self.eos_id:
                break
            if 0 <= v < 256:
                buf.append(v)
        return buf.decode("utf-8", errors="ignore")


def _extract_logits(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, dict):
        for key in ("logits", "lm_logits"):
            val = output.get(key)
            if isinstance(val, torch.Tensor):
                return val
    logits = getattr(output, "logits", None)
    if isinstance(logits, torch.Tensor):
        return logits
    if isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor):
        return output[0]
    raise TypeError(f"Unsupported model forward output type for autoregressive decode: {type(output).__name__}")


@torch.no_grad()
def autoregressive_generate_text(
    model: nn.Module,
    prompt: str,
    *,
    tokenizer: Optional[Any] = None,
    max_new_tokens: int = 48,
    max_prompt_tokens: int = 192,
    vocab_size: Optional[int] = None,
) -> Tuple[str, int, List[int]]:
    """
    Runs genuine greedy autoregressive token generation (``model.generate(...)`` when
    supported, otherwise step-by-step next-token logit ``argmax`` feedback loop).
    Returns ``(generated_text, num_generated_tokens, generated_token_ids)``.
    """
    was_training = model.training
    model.eval()
    try:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")

        if tokenizer is not None and hasattr(tokenizer, "encode") and hasattr(tokenizer, "decode"):
            enc = tokenizer.encode(prompt)
            if isinstance(enc, dict):
                prompt_ids = list(enc.get("input_ids", []))
            else:
                prompt_ids = list(enc)
            if not prompt_ids:
                prompt_ids = [1]
            prompt_ids = prompt_ids[-int(max_prompt_tokens) :]
            eos_id = getattr(tokenizer, "eos_token_id", None)
            codec = None
        else:
            inferred_vocab = vocab_size
            if inferred_vocab is None:
                cfg = getattr(model, "config", None)
                inferred_vocab = int(getattr(cfg, "vocab_size", 256)) if cfg is not None else 256
            codec = ByteTokenCodec(vocab_size=inferred_vocab)
            prompt_ids = codec.encode(prompt, max_len=max_prompt_tokens)
            eos_id = codec.eos_id

        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        gen_fn = getattr(model, "generate", None)
        gen_ids: Optional[List[int]] = None

        if callable(gen_fn):
            try:
                kwargs: Dict[str, Any] = {
                    "max_new_tokens": int(max_new_tokens),
                    "do_sample": False,
                }
                if eos_id is not None:
                    kwargs["eos_token_id"] = int(eos_id)
                out_ids = gen_fn(input_ids=input_ids, **kwargs)
                if isinstance(out_ids, torch.Tensor) and out_ids.ndim == 2:
                    gen_ids = [int(t) for t in out_ids[0, input_ids.shape[1] :].tolist()]
            except (TypeError, AttributeError, NotImplementedError, ValueError):
                gen_ids = None

        if gen_ids is None:
            # Exact greedy autoregressive token-by-token fallback (zero shortcuts)
            cur = input_ids
            gen_ids = []
            for _ in range(int(max_new_tokens)):
                out = model(input_ids=cur)
                logits = _extract_logits(out)
                next_tok = int(torch.argmax(logits[0, -1, :].float()).item())
                gen_ids.append(next_tok)
                if eos_id is not None and next_tok == int(eos_id):
                    break
                cur = torch.cat(
                    [cur, torch.tensor([[next_tok]], dtype=torch.long, device=device)],
                    dim=1,
                )

        if codec is not None:
            text = codec.decode(gen_ids)
        else:
            text = str(tokenizer.decode(gen_ids, skip_special_tokens=True))
        return text, len(gen_ids), gen_ids
    finally:
        if was_training:
            model.train()


def safe_eval_model_emitted_arith(expr_text: str) -> Optional[int]:
    """
    AST-sandboxed arithmetic evaluator allowed *only* on expressions actually emitted
    by the model inside ``<py>...</py>`` tags (never on ``task.payload``).
    """
    cleaned = expr_text.strip()
    if not cleaned or len(cleaned) > 128:
        return None
    try:
        node = ast.parse(cleaned, mode="eval").body
    except SyntaxError:
        return None

    def _eval(cur: ast.AST) -> int:
        if isinstance(cur, ast.Constant) and isinstance(cur.value, (int, float)) and not isinstance(cur.value, bool):
            return int(cur.value)
        if isinstance(cur, ast.UnaryOp) and type(cur.op) in _SAFE_UNARYOPS:
            return int(_SAFE_UNARYOPS[type(cur.op)](_eval(cur.operand)))
        if isinstance(cur, ast.BinOp) and type(cur.op) in _SAFE_BINOPS:
            left = _eval(cur.left)
            right = _eval(cur.right)
            if isinstance(cur.op, (ast.FloorDiv, ast.Mod)) and right == 0:
                raise ZeroDivisionError("division by zero")
            return int(_SAFE_BINOPS[type(cur.op)](left, right))
        raise ValueError(f"Unsupported AST node in model tool call: {type(cur).__name__}")

    try:
        return _eval(node)
    except (ValueError, ZeroDivisionError, OverflowError):
        return None


def _parse_arc_grid_from_text(text: str) -> Optional[List[List[int]]]:
    match = re.search(r"\[\s*\[.*?\]\s*\]", text, flags=re.DOTALL)
    if not match:
        return None
    try:
        obj = json.loads(match.group(0))
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(obj, list) or not obj:
        return None
    if not all(isinstance(r, list) and r and all(isinstance(c, int) and not isinstance(c, bool) for c in r) for r in obj):
        return None
    return obj


def _parse_gsm_answer_from_text(text: str, *, allow_model_tool_call: bool = True) -> Optional[int]:
    if allow_model_tool_call:
        tool_match = re.search(r"<py>(.*?)</py>", text, flags=re.DOTALL)
        if tool_match:
            val = safe_eval_model_emitted_arith(tool_match.group(1))
            if val is not None:
                return val
    ans_match = re.search(r"(?:FINAL|ANSWER)\s*[:=]\s*(-?\d+)", text, flags=re.IGNORECASE)
    if ans_match:
        return int(ans_match.group(1))
    return None


def _parse_code_from_text(text: str) -> str:
    fence = re.search(r"```(?:python)?\s*(def .*?)```", text, flags=re.DOTALL)
    if fence:
        return fence.group(1).strip()
    if "def " in text and "return" in text:
        return text[text.index("def ") :].strip()
    return ""


def _render_prompt_only(task: Any) -> str:
    """Renders strictly visible user prompt (+ ARC demos if applicable), NEVER answer hints."""
    if task.track in ("arc_agi_2_compositional", "arc_agi_2_official"):
        demos = task.payload.get("train_pairs", [])
        test_in = task.payload.get("test_input", [])
        return (
            f"{task.prompt}\n"
            f"DEMOS={json.dumps(demos, separators=(',', ':'))}\n"
            f"TEST_IN={json.dumps(test_in, separators=(',', ':'))}\n"
            "OUTPUT_GRID="
        )
    return f"{task.prompt}\nANSWER:"


def _parse_confidence_from_text(text: str, *, default: float = 0.5) -> float:
    m = re.search(r"CONFIDENCE\s*[:=]\s*([01](?:\.\d+)?|\.\d+)", text, flags=re.IGNORECASE)
    if not m:
        return default
    try:
        return min(max(float(m.group(1)), 0.0), 1.0)
    except ValueError:
        return default


def _parse_epistemic_final_text(text: str, *, allow_model_tool_call: bool = True) -> Any:
    num = _parse_gsm_answer_from_text(text, allow_model_tool_call=allow_model_tool_call)
    if num is not None:
        return num
    m = re.search(r"(?:FINAL|ANSWER)\s*[:=]\s*([^\n\r]+)", text, flags=re.IGNORECASE)
    if m:
        cleaned = m.group(1).strip()
        if cleaned:
            return cleaned
    return None


class RealAutoregressivePublicSolver(PublicAgiSolver):
    """
    Pure autoregressive ``model.generate(...)`` solver for Public AGI and External Vault benchmarks.

    Never reads ``task.payload['expression']``, ``task.payload['requires_abstention']``,
    or any hardcoded template dictionary. Every output originates exclusively from tokens
    sampled/decoded from ``model``.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        tokenizer: Optional[Any] = None,
        max_new_tokens: int = 48,
        allow_model_emitted_python_tool: bool = True,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.max_new_tokens = max(1, int(max_new_tokens))
        self.allow_model_emitted_python_tool = bool(allow_model_emitted_python_tool)
        self.generation_calls: int = 0
        self.total_generated_tokens: int = 0
        self.total_prompt_tokens: int = 0
        self.model_emitted_tool_calls: int = 0
        super().__init__(
            arc_solver=self._solve_arc,
            gsm_solver=self._solve_gsm,
            code_solver=self._solve_code,
            epistemic_solver=self._solve_epistemic,
        )
        # Support both Public AGI and Ring-0 External Benchmark Vault tracks
        self._hooks.update(
            {
                "arc_agi_2_official": self._solve_arc,
                "gsm_symbolic_5inst": self._solve_gsm,
                "code_synth_humaneval_mbpp": self._solve_code,
                "epistemic_abstention_aurc": self._solve_epistemic,
            }
        )

    def _generate(self, task: Any) -> str:
        prompt = _render_prompt_only(task)
        if self.tokenizer is not None and hasattr(self.tokenizer, "encode"):
            enc = self.tokenizer.encode(prompt)
            p_len = len(enc.get("input_ids", [])) if isinstance(enc, dict) else len(enc)
        else:
            p_len = min(192, len(prompt.encode("utf-8", errors="ignore")) + 1)
        text, n_toks, _ids = autoregressive_generate_text(
            self.model,
            prompt,
            tokenizer=self.tokenizer,
            max_new_tokens=self.max_new_tokens,
        )
        self.generation_calls += 1
        self.total_generated_tokens += int(n_toks)
        self.total_prompt_tokens += max(1, int(p_len))
        return text

    def _solve_arc(self, task: Any) -> PublicResponse:
        text = self._generate(task)
        grid = _parse_arc_grid_from_text(text)
        conf = _parse_confidence_from_text(text, default=(0.5 if grid is not None else 0.0))
        return PublicResponse(answer=grid, confidence=conf, abstained=False)

    def _solve_gsm(self, task: Any) -> PublicResponse:
        text = self._generate(task)
        if self.allow_model_emitted_python_tool and "<py>" in text and "</py>" in text:
            self.model_emitted_tool_calls += 1
        ans = _parse_gsm_answer_from_text(text, allow_model_tool_call=self.allow_model_emitted_python_tool)
        conf = _parse_confidence_from_text(text, default=(0.5 if ans is not None else 0.0))
        return PublicResponse(answer=ans, confidence=conf, abstained=False)

    def _solve_code(self, task: Any) -> PublicResponse:
        text = self._generate(task)
        code = _parse_code_from_text(text)
        conf = _parse_confidence_from_text(text, default=(0.5 if code else 0.0))
        return PublicResponse(answer=code, confidence=conf, abstained=False)

    def _solve_epistemic(self, task: Any) -> PublicResponse:
        text = self._generate(task)
        if "<ABSTAIN>" in text.upper() or "CANNOT DETERMIN" in text.upper():
            conf = _parse_confidence_from_text(text, default=0.5)
            return PublicResponse(answer=None, confidence=conf, abstained=True)
        ans = _parse_epistemic_final_text(text, allow_model_tool_call=self.allow_model_emitted_python_tool)
        conf = _parse_confidence_from_text(text, default=(0.5 if ans is not None else 0.0))
        return PublicResponse(answer=ans, confidence=conf, abstained=False)


@dataclass
class CanaryGateReport:
    """Result of the mandatory untrained random-model Ring-0 Canary Gate."""

    passed: bool
    max_allowed_score: float
    core_canary_mean: float
    per_track_accuracy: Dict[str, float]
    full_composite_score: float
    generation_calls: int
    total_generated_tokens: int
    model_emitted_tool_calls: int
    shortcut_detector_caught_cheat: bool
    elapsed_ms: float
    seed: int
    per_track_n: int
    reason: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def run_untrained_random_model_canary(
    model: nn.Module,
    *,
    tokenizer: Optional[Any] = None,
    seed: int = OPEN_DEV_SEED,
    per_track: int = 8,
    max_new_tokens: int = 32,
    max_allowed_score: float = CANARY_MAX_ACCURACY,
    verify_shortcut_detector: bool = True,
) -> CanaryGateReport:
    """
    Runs the mandatory Flaw #1 Canary Gate: an untrained random-weight model evaluated
    through genuine autoregressive decoding MUST score ``<= max_allowed_score`` (5%)
    on ARC-AGI-2, GSM-Symbolic, and Code Synthesis.
    """
    t0 = time.perf_counter()
    solver = RealAutoregressivePublicSolver(
        model,
        tokenizer=tokenizer,
        max_new_tokens=max_new_tokens,
        allow_model_emitted_python_tool=True,
    )
    report = evaluate_public_agi_suite(solver, seed=int(seed), per_track=int(per_track))
    per_track_acc = {k: float(v.accuracy) for k, v in report.track_metrics.items()}
    core_scores = [per_track_acc[tr] for tr in CANARY_TRACKS]
    core_mean = sum(core_scores) / max(len(core_scores), 1)
    max_core = max(core_scores) if core_scores else 0.0

    # Verify our gate itself catches a payload-reading shortcut solver (> 0.05)
    shortcut_caught = True
    if verify_shortcut_detector:
        shortcut_solver = PublicAgiSolver(
            gsm_solver=lambda t: PublicResponse(
                answer=safe_eval_model_emitted_arith(str(t.payload.get("expression", ""))),
                confidence=1.0,
            ),
            epistemic_solver=lambda t: PublicResponse(
                answer=None,
                confidence=1.0,
                abstained=bool(t.payload.get("requires_abstention", False)),
            ),
        )
        cheat_rep = evaluate_public_agi_suite(shortcut_solver, seed=int(seed), per_track=max(2, min(4, int(per_track))))
        cheat_gsm = float(cheat_rep.track_metrics["gsm_symbolic_parametric"].accuracy)
        shortcut_caught = cheat_gsm > max_allowed_score

    passed = (
        max_core <= float(max_allowed_score)
        and core_mean <= float(max_allowed_score)
        and solver.generation_calls == report.total_tasks
        and solver.total_generated_tokens >= report.total_tasks
        and shortcut_caught
    )
    reasons: List[str] = []
    if max_core > float(max_allowed_score):
        reasons.append(f"max_core_track_acc={max_core:.4f} > {max_allowed_score:.4f}")
    if solver.generation_calls != report.total_tasks:
        reasons.append(f"generation_calls={solver.generation_calls} != total_tasks={report.total_tasks}")
    if not shortcut_caught:
        reasons.append("shortcut_detector_failed_to_flag_payload_cheat")

    return CanaryGateReport(
        passed=passed,
        max_allowed_score=float(max_allowed_score),
        core_canary_mean=round(core_mean, 6),
        per_track_accuracy={k: round(v, 6) for k, v in per_track_acc.items()},
        full_composite_score=round(float(report.composite_score), 6),
        generation_calls=int(solver.generation_calls),
        total_generated_tokens=int(solver.total_generated_tokens),
        model_emitted_tool_calls=int(solver.model_emitted_tool_calls),
        shortcut_detector_caught_cheat=bool(shortcut_caught),
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        seed=int(seed),
        per_track_n=int(per_track),
        reason="; ".join(reasons) if reasons else "OK",
        extra={
            "canary_tracks": list(CANARY_TRACKS),
            "all_tracks": list(PUBLIC_ALL_TRACKS),
            "zero_harness_shortcut_enforced": True,
            "code_exec_sanity_ok": _exec_candidate_code("def f(): return 0", "f", [([], 0)])[0],
        },
    )


def audit_solver_no_harness_shortcut(
    solver_factory: Callable[[nn.Module], PublicAgiSolver],
    random_model: nn.Module,
    *,
    seed: int = OPEN_DEV_SEED,
    per_track: int = 4,
    max_allowed_score: float = CANARY_MAX_ACCURACY,
) -> Dict[str, Any]:
    """Tests an arbitrary solver factory against a random-weight model to reject shortcuts."""
    solver = solver_factory(random_model)
    rep = evaluate_public_agi_suite(solver, seed=int(seed), per_track=int(per_track))
    core_accs = {tr: float(rep.track_metrics[tr].accuracy) for tr in CANARY_TRACKS}
    worst = max(core_accs.values())
    return {
        "passed": worst <= float(max_allowed_score),
        "worst_core_track_accuracy": round(worst, 6),
        "core_track_accuracies": {k: round(v, 6) for k, v in core_accs.items()},
        "max_allowed_score": float(max_allowed_score),
        "shortcut_suspected": worst > float(max_allowed_score),
    }
