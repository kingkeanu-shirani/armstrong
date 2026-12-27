from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F

from armstrong.cerebellum.mcp_hot_registry import McpHotToolRegistry
from armstrong.memory.hipporag_graph import HippoRagMemory, KnowledgeTriple


@dataclass
class GauntletItem:
    item_id: str
    track: str              # 'calc', 'fact', or 'logic_code'
    prompt: str
    expected_answer: str
    tool_name: str
    tool_kwargs: Dict[str, object]


@dataclass
class GauntletReport:
    total_items: int
    tool_augmented_passed: int
    track_scores: Dict[str, float]

    @property
    def overall_accuracy(self) -> float:
        return self.tool_augmented_passed / max(self.total_items, 1)


CALIBRATION_SEED = 1969
DEFAULT_EVAL_SEED = 2027


def build_disjoint_eval_gauntlet(per_track: int = 10, seed: int = DEFAULT_EVAL_SEED) -> List[GauntletItem]:
    """
    Constructs a held-out evaluation benchmark (`seed=2027`, disjoint from CHAP calibration `seed=1969`)
    across `calc`, `fact`, and `logic_code` verification tracks.
    """
    if seed == CALIBRATION_SEED:
        raise ValueError("Evaluation seed must be disjoint from CHAP calibration seed 1969!")
    if per_track < 1:
        raise ValueError("per_track must be >= 1.")

    rng = random.Random(seed)
    items: List[GauntletItem] = []

    for i in range(per_track):
        a = rng.randint(120_000, 990_000)
        b = rng.randint(14_000, 88_000)
        m = rng.randint(1_009, 9_973)
        expr = f"(({a} * {b}) + ({a} - {b})**2) % {m}"
        ans = str(((a * b) + (a - b) ** 2) % m)
        items.append(
            GauntletItem(
                item_id=f"calc_{i:03d}",
                track="calc",
                prompt=f"Compute exact residue: {expr}",
                expected_answer=ans,
                tool_name="sympy_calc",
                tool_kwargs={"expression": expr},
            )
        )

    fact_bank = [
        ("Project Armstrong Cortex", "substrate_architecture", "Qwen3_5MoeForConditionalGeneration"),
        ("Qwen3.6-35B-A3B", "hybrid_attention_ratio", "3 Gated DeltaNet to 1 Gated Full Attention"),
        ("Armstrong Ghost Receptors", "router_footprint", "10240 rows of 2048 dims (~16 MB FP8)"),
        ("Apollo 11 Guidance Computer", "clock_frequency", "2.048 MHz"),
        ("Brodmann Associative Layers 12-31", "target_retention", "38 percent routed experts"),
    ]
    for i in range(per_track):
        subj, rel, obj = fact_bank[i % len(fact_bank)]
        item_id = f"fact_{i:03d}"
        tag_obj = f"{obj} [case-{i}]"
        items.append(
            GauntletItem(
                item_id=item_id,
                track="fact",
                prompt=f"Query verified value of {rel} for {subj} case {i}",
                expected_answer=tag_obj,
                tool_name="hipporag_query",
                tool_kwargs={"query": f"{subj} {rel} {item_id} case-{i}"},
            )
        )

    for i in range(per_track):
        if i % 2 == 0:
            x_expected = rng.randint(18, 95) + i
            y_expected = rng.randint(6, x_expected - 2)
            s_sum = x_expected + y_expected
            diff = x_expected - y_expected
            items.append(
                GauntletItem(
                    item_id=f"logic_{i:03d}",
                    track="logic_code",
                    prompt=f"Find integer x, y where x + y == {s_sum} and x - y == {diff}",
                    expected_answer=f"x={x_expected}, y={y_expected}",
                    tool_name="z3_solve",
                    tool_kwargs={"smt2_or_equations": f"x + y == {s_sum}; x - y == {diff}", "variables": ["x", "y"]},
                )
            )
        else:
            n = 10 + i + rng.randint(0, 8)
            expected_primes = [
                p for p in range(2, n * 3) if all(p % d != 0 for d in range(2, int(p**0.5) + 1))
            ]
            code = (
                f"primes = [p for p in range(2, {n * 3}) if all(p % d != 0 for d in range(2, int(p**0.5) + 1))]\n"
                "print(sum(primes))"
            )
            items.append(
                GauntletItem(
                    item_id=f"code_{i:03d}",
                    track="logic_code",
                    prompt=f"Verify exact sum of primes below {n * 3}",
                    expected_answer=str(sum(expected_primes)),
                    tool_name="python_sandbox",
                    tool_kwargs={"code": code},
                )
            )

    return items


def run_subcortical_gauntlet(per_track: int = 6, seed: int = DEFAULT_EVAL_SEED) -> GauntletReport:
    hippo = HippoRagMemory()
    items = build_disjoint_eval_gauntlet(per_track=per_track, seed=seed)
    for it in items:
        if it.track == "fact":
            hippo.ingest_triple(
                KnowledgeTriple(
                    subject=f"fact_node {it.item_id}",
                    relation=str(it.tool_kwargs["query"]),
                    obj=it.expected_answer,
                )
            )

    registry = McpHotToolRegistry(hipporag=hippo)
    passed = 0
    track_hits: Dict[str, List[int]] = {"calc": [], "fact": [], "logic_code": []}

    for it in items:
        out = str(registry.call(it.tool_name, **it.tool_kwargs))
        ok = it.expected_answer in out
        passed += int(ok)
        track_hits[it.track].append(int(ok))

    track_scores = {k: sum(v) / max(len(v), 1) for k, v in track_hits.items()}
    return GauntletReport(
        total_items=len(items),
        tool_augmented_passed=passed,
        track_scores=track_scores,
    )


def run_tool_wrapper_unit_test(per_track: int = 6, seed: int = DEFAULT_EVAL_SEED) -> Dict[str, Any]:
    """Explicit tool-wrapper unit test (Issue 7.7): tests MCP tool wiring only, NEVER model capability."""
    rep = run_subcortical_gauntlet(per_track=per_track, seed=seed)
    return {
        "kind": "tool_unit_test",
        "evidence_class": "solver_or_simulation",
        "actual_param_count": 0,
        "sample_size_n": int(rep.total_items),
        "token_cap": 0,
        "total_items": int(rep.total_items),
        "tool_passed": int(rep.tool_augmented_passed),
        "overall_tool_pass_rate": round(float(rep.overall_accuracy), 6),
        "track_scores": dict(rep.track_scores),
    }


@torch.no_grad()
def evaluate_heldout_perplexity_and_kl(
    *,
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    input_ids: torch.Tensor,
    parent_hidden_states: Optional[torch.Tensor] = None,
    parent_lm_head_weight: Optional[torch.Tensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
    chunk_tokens: int = 128,
) -> Dict[str, Any]:
    """Compute teacher-forced NLL/perplexity and optional dense-parent KL in vocab-safe chunks.

    Never materializes full [B, L, vocab_size] FP32 logit tensors at once (Issue 2.2 & 2.4).
    """
    if hidden_states.ndim != 3:
        raise ValueError(f"hidden_states must be [B, L, H], got {tuple(hidden_states.shape)}")
    if input_ids.ndim != 2 or tuple(input_ids.shape) != tuple(hidden_states.shape[:2]):
        raise ValueError(f"input_ids shape {tuple(input_ids.shape)} != hidden_states[:2] {tuple(hidden_states.shape[:2])}")
    bsz, seq_len, hdim = hidden_states.shape
    if seq_len < 2:
        raise ValueError("Need sequence length >= 2 for next-token perplexity.")
    if chunk_tokens <= 0:
        raise ValueError(f"chunk_tokens must be positive, got {chunk_tokens}")

    shift_h = hidden_states[:, :-1, :].reshape(-1, hdim)
    shift_targets = input_ids[:, 1:].reshape(-1).long()
    if attention_mask is not None:
        valid_mask = attention_mask[:, 1:].reshape(-1).bool()
    else:
        valid_mask = torch.ones_like(shift_targets, dtype=torch.bool)

    shift_parent_h = (
        parent_hidden_states[:, :-1, :].reshape(-1, hdim)
        if parent_hidden_states is not None
        else None
    )
    p_lm_w = parent_lm_head_weight if parent_lm_head_weight is not None else lm_head_weight

    total_nll = 0.0
    total_kl = 0.0
    total_tokens = 0
    per_token_nll = torch.zeros((bsz * (seq_len - 1),), dtype=torch.float64)

    lm_w_f = lm_head_weight.float()
    p_lm_w_f = p_lm_w.float() if shift_parent_h is not None else None
    n_total = shift_h.shape[0]
    for start in range(0, n_total, int(chunk_tokens)):
        end = min(n_total, start + int(chunk_tokens))
        m_chunk = valid_mask[start:end]
        if not bool(m_chunk.any()):
            continue
        h_c = shift_h[start:end].float()
        t_c = shift_targets[start:end]
        logits_c = F.linear(h_c, lm_w_f)
        log_p_c = F.log_softmax(logits_c, dim=-1)
        nll_c = F.nll_loss(log_p_c, t_c, reduction="none")
        valid_nll = nll_c[m_chunk]
        total_nll += float(valid_nll.sum().item())
        total_tokens += int(m_chunk.sum().item())
        per_token_nll[start:end] = nll_c.double().cpu() * m_chunk.double().cpu()

        if shift_parent_h is not None and p_lm_w_f is not None:
            ph_c = shift_parent_h[start:end].float()
            p_logits_c = F.linear(ph_c, p_lm_w_f)
            p_log_probs_c = F.log_softmax(p_logits_c, dim=-1)
            p_probs_c = p_log_probs_c.exp()
            kl_c = (p_probs_c * (p_log_probs_c - log_p_c)).sum(dim=-1)
            total_kl += float(kl_c[m_chunk].clamp_min(0.0).sum().item())

    if total_tokens <= 0:
        raise ValueError("No valid target tokens found for perplexity computation.")
    mean_nll = total_nll / float(total_tokens)
    ppl = float(math.exp(min(mean_nll, 80.0)))
    seq_nlls = []
    pt_2d = per_token_nll.view(bsz, seq_len - 1)
    vm_2d = valid_mask.view(bsz, seq_len - 1).double().cpu()
    for i in range(bsz):
        cnt = float(vm_2d[i].sum().item())
        seq_nlls.append(round(float(pt_2d[i].sum().item() / max(cnt, 1.0)), 6))

    return {
        "num_sequences": int(bsz),
        "num_tokens": int(total_tokens),
        "mean_nll": round(mean_nll, 6),
        "perplexity": round(ppl, 6),
        "mean_kl_vs_parent": round(total_kl / float(total_tokens), 6) if shift_parent_h is not None else None,
        "per_sequence_nll": seq_nlls,
        "chunk_tokens": int(chunk_tokens),
    }
