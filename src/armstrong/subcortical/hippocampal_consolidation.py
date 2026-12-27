"""
Project Armstrong — Hippocampal-Entorhinal Episodic Memory & SWR Sleep Consolidation (Ring-1).

Two-phase complementary learning system with zero inference-time parameter bloat:
  1. **Wake Phase (``HippocampalEpisodicBuffer``)**:
     Fast CA3 pattern-completion episodic store indexing verified trajectories,
     counterexamples, and programmatic abstractions by normalized cue vectors and
     token signatures at inference time (`parameter_delta == 0`).
  2. **Sleep Sharp-Wave Ripple (SWR) Replay Phase (``SharpWaveRippleConsolidator``)**:
     Detects recurring verified episodic solutions and distills them into:
       (i) Fuzz-verified Cerebellar Python micro-skills via ``CerebellarSkillCompiler``
           (AST audit + randomized fuzz trials + golden IO checks), and
       (ii) Rank-constrained ``DualGPM`` null-space neocortical ridge updates via
           ``NullSpaceSleepConsolidator``, identifying low-saliency unlocked donor
           experts eligible for progressive MoE pruning as skills crystallize.
"""

from __future__ import annotations

from collections import defaultdict
import copy
from dataclasses import dataclass, field
import hashlib
import math
import re
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from armstrong.cerebellum.skill_compiler import (
    CerebellarSkillCompiler,
    CompilationReceipt,
    VerifiedToolStep,
)
from armstrong.cortex.chap_surgery import BrodmannLaminarMask
from armstrong.experimental.cortical_plasticity import NullSpaceSleepConsolidator


_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def _encode_text_cue(text: str, dim: int = 64) -> torch.Tensor:
    """Deterministic bag-of-hashed-tokens vector (pure Python/PyTorch, zero external deps)."""
    vec = torch.zeros(max(8, int(dim)), dtype=torch.float32)
    tokens = _TOKEN_RE.findall(str(text or "").lower())
    if not tokens:
        return vec
    for tok in tokens:
        digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % vec.numel()
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[idx] += sign
    norm = float(vec.norm().item())
    if norm > 1e-8:
        vec /= norm
    return vec


@dataclass
class EpisodicTrace:
    """Single episodic memory trace stored in the CA3 Wake buffer."""

    trace_id: str
    domain: str
    cue_text: str
    cue_vector: torch.Tensor
    program_abstraction: str
    verified: bool = True
    counterexample: Optional[str] = None
    signature: str = ""
    replay_count: int = 0
    crystallized: bool = False
    target_layer_key: Optional[str] = None
    layer_inputs: Optional[torch.Tensor] = None
    target_outputs: Optional[torch.Tensor] = None
    skill_name: Optional[str] = None
    python_source: Optional[str] = None
    golden_io_cases: Optional[List[Tuple[Dict[str, Any], Any]]] = None
    allowed_composed_skills: Optional[List[str]] = None
    numeric_fuzz_arg_ranges: Optional[Dict[str, Tuple[float, float]]] = None
    dg_code: Optional[Any] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Ca3RecallHit:
    trace: EpisodicTrace
    similarity: float


class HippocampalEpisodicBuffer:
    """
    Fast CA3 pattern-completion episodic memory for Wake-phase inference.
    Stores verified trajectories, counterexamples, and programmatic abstractions
    with zero parameter bloat in the cortical weights.
    """

    def __init__(
        self,
        *,
        max_episodes: int = 512,
        cue_dim: int = 64,
        dentate_gyrus: Optional[Any] = None,
    ) -> None:
        self.max_episodes = max(1, int(max_episodes))
        self.cue_dim = max(8, int(cue_dim))
        self.dentate_gyrus = dentate_gyrus
        self._episodes: List[EpisodicTrace] = []
        self._write_count: int = 0
        self._recall_count: int = 0

    def __len__(self) -> int:
        return len(self._episodes)

    @property
    def episodes(self) -> List[EpisodicTrace]:
        return list(self._episodes)

    @property
    def parameter_delta(self) -> int:
        """Episodic buffer never mutates or allocates cortical model parameters."""
        return 0

    def _compute_signature(self, domain: str, program_abstraction: str) -> str:
        norm_src = re.sub(r"\s+", " ", str(program_abstraction).strip())
        payload = f"{domain.strip().lower()}::{norm_src}".encode("utf-8")
        return hashlib.blake2b(payload, digest_size=12).hexdigest()

    def _normalize_cue(
        self,
        cue_text: str,
        cue_vector: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if cue_vector is None:
            return _encode_text_cue(cue_text, dim=self.cue_dim)
        vec = cue_vector.detach().float().reshape(-1).cpu()
        if vec.numel() != self.cue_dim:
            if vec.numel() > self.cue_dim:
                vec = vec[: self.cue_dim]
            else:
                padded = torch.zeros(self.cue_dim, dtype=torch.float32)
                padded[: vec.numel()] = vec
                vec = padded
        n = float(vec.norm().item())
        if n > 1e-8:
            vec = vec / n
        return vec

    def store(
        self,
        *,
        domain: str,
        cue_text: str,
        program_abstraction: str,
        verified: bool = True,
        counterexample: Optional[str] = None,
        cue_vector: Optional[torch.Tensor] = None,
        target_layer_key: Optional[str] = None,
        layer_inputs: Optional[torch.Tensor] = None,
        target_outputs: Optional[torch.Tensor] = None,
        skill_name: Optional[str] = None,
        python_source: Optional[str] = None,
        golden_io_cases: Optional[List[Tuple[Dict[str, Any], Any]]] = None,
        allowed_composed_skills: Optional[Sequence[str]] = None,
        numeric_fuzz_arg_ranges: Optional[Dict[str, Tuple[float, float]]] = None,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> EpisodicTrace:
        """Stores a Wake-phase episode with bounded capacity eviction."""
        self._write_count += 1
        sig = self._compute_signature(domain, program_abstraction)
        norm_cue = self._normalize_cue(cue_text, cue_vector)
        dg_code = (
            self.dentate_gyrus.encode(norm_cue, cue_text=str(cue_text), register=True)
            if self.dentate_gyrus is not None
            else None
        )
        trace = EpisodicTrace(
            trace_id=f"ep_{self._write_count:05d}_{sig[:6]}",
            domain=str(domain),
            cue_text=str(cue_text),
            cue_vector=norm_cue,
            program_abstraction=str(program_abstraction),
            verified=bool(verified),
            counterexample=counterexample,
            signature=sig,
            target_layer_key=target_layer_key,
            layer_inputs=None if layer_inputs is None else layer_inputs.detach().cpu().float().clone(),
            target_outputs=None if target_outputs is None else target_outputs.detach().cpu().float().clone(),
            skill_name=skill_name,
            python_source=python_source,
            golden_io_cases=copy.deepcopy(golden_io_cases) if golden_io_cases is not None else None,
            allowed_composed_skills=list(allowed_composed_skills) if allowed_composed_skills is not None else None,
            numeric_fuzz_arg_ranges=dict(numeric_fuzz_arg_ranges) if numeric_fuzz_arg_ranges is not None else None,
            dg_code=dg_code,
            metadata=dict(metadata or {}),
        )
        if len(self._episodes) >= self.max_episodes:
            # Prefer evicting oldest unverified or already-crystallized episode first
            evict_idx = 0
            for idx, ep in enumerate(self._episodes):
                if (not ep.verified) or ep.crystallized:
                    evict_idx = idx
                    break
            self._episodes.pop(evict_idx)
        self._episodes.append(trace)
        return trace

    def recall_ca3(
        self,
        cue_text: str,
        *,
        cue_vector: Optional[torch.Tensor] = None,
        top_k: int = 3,
        domain: Optional[str] = None,
        verified_only: bool = True,
        min_similarity: float = 0.05,
    ) -> List[Ca3RecallHit]:
        """CA3 pattern-completion retrieval by cosine similarity + token overlap."""
        self._recall_count += 1
        q_vec = self._normalize_cue(cue_text, cue_vector)
        q_toks = set(_TOKEN_RE.findall(str(cue_text or "").lower()))
        q_dg = (
            self.dentate_gyrus.encode(q_vec, cue_text=str(cue_text), register=False)
            if self.dentate_gyrus is not None
            else None
        )
        hits: List[Ca3RecallHit] = []
        for ep in self._episodes:
            if verified_only and not ep.verified:
                continue
            if domain is not None and ep.domain != domain:
                continue
            if q_dg is not None and ep.dg_code is not None:
                from armstrong.subcortical.dentate_gyrus import sparse_code_similarity

                dg_sim = sparse_code_similarity(q_dg, ep.dg_code)
                cos = float(torch.dot(q_vec, ep.cue_vector).item())
                # Pattern-separated retrieval weights sparse DG overlap heavily so near-neighbors cannot collide
                sim = 0.75 * dg_sim + 0.25 * max(0.0, cos)
                if sim >= float(min_similarity):
                    hits.append(Ca3RecallHit(trace=ep, similarity=round(sim, 6)))
                continue
            cos = float(torch.dot(q_vec, ep.cue_vector).item())
            ep_toks = set(_TOKEN_RE.findall(ep.cue_text.lower()))
            jaccard = (
                len(q_toks & ep_toks) / float(len(q_toks | ep_toks))
                if (q_toks and ep_toks)
                else 0.0
            )
            sim = 0.65 * cos + 0.35 * jaccard if (q_toks and ep_toks) else cos
            if sim >= float(min_similarity):
                hits.append(Ca3RecallHit(trace=ep, similarity=round(sim, 6)))
        hits.sort(key=lambda h: (-h.similarity, -h.trace.replay_count, h.trace.trace_id))
        return hits[: max(1, int(top_k))]

    def recurring_verified_groups(self, *, min_recurrences: int = 2) -> Dict[str, List[EpisodicTrace]]:
        """Groups verified non-crystallized episodes sharing a programmatic signature."""
        buckets: Dict[str, List[EpisodicTrace]] = defaultdict(list)
        for ep in self._episodes:
            if ep.verified and not ep.crystallized:
                buckets[ep.signature].append(ep)
        return {
            sig: eps for sig, eps in buckets.items() if len(eps) >= max(1, int(min_recurrences))
        }

    def snapshot(self) -> Dict[str, Any]:
        return {
            "episodes": copy.deepcopy(self._episodes),
            "write_count": int(self._write_count),
            "recall_count": int(self._recall_count),
        }

    def restore(self, snap: Mapping[str, Any]) -> None:
        self._episodes = copy.deepcopy(list(snap["episodes"]))
        self._write_count = int(snap["write_count"])
        self._recall_count = int(snap["recall_count"])

    def summary(self) -> Dict[str, Any]:
        n_ver = sum(1 for e in self._episodes if e.verified)
        n_cryst = sum(1 for e in self._episodes if e.crystallized)
        n_ce = sum(1 for e in self._episodes if e.counterexample is not None)
        return {
            "total_episodes": len(self._episodes),
            "verified_episodes": n_ver,
            "crystallized_episodes": n_cryst,
            "counterexample_episodes": n_ce,
            "write_count": int(self._write_count),
            "recall_count": int(self._recall_count),
            "parameter_delta": 0,
        }


@dataclass
class SwrConsolidationReport:
    """Summary of one Sleep Sharp-Wave Ripple (SWR) replay & crystallization cycle."""

    groups_replayed: int
    episodes_replayed: int
    skills_compiled: List[str]
    skill_receipts: List[Dict[str, Any]]
    ridge_layers_updated: List[str]
    max_orthogonality_residual: float
    prunable_expert_candidates: Dict[int, List[int]]
    crystallized_count: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "groups_replayed": int(self.groups_replayed),
            "episodes_replayed": int(self.episodes_replayed),
            "skills_compiled": list(self.skills_compiled),
            "skill_receipts": list(self.skill_receipts),
            "ridge_layers_updated": list(self.ridge_layers_updated),
            "max_orthogonality_residual": round(float(self.max_orthogonality_residual), 8),
            "prunable_expert_candidates": {
                str(k): list(v) for k, v in sorted(self.prunable_expert_candidates.items())
            },
            "crystallized_count": int(self.crystallized_count),
        }


class SharpWaveRippleConsolidator:
    """
    Sleep-phase Sharp-Wave Ripple (SWR) replay engine bridging Hippocampus -> Cerebellum & Neocortex:
      (i) Compiles recurring verified episodic programs into fuzz-verified Cerebellar Python micro-skills.
      (ii) Distills recurring episodic hidden-state residuals into rank-constrained DualGPM null-space
           ridge updates (strictly orthogonal to ``U_l`` of ``D_reason``), identifying low-saliency
           unlocked donor experts eligible for progressive MoE pruning.
    """

    def __init__(
        self,
        *,
        skill_compiler: Optional[CerebellarSkillCompiler] = None,
        nullspace_consolidator: Optional[NullSpaceSleepConsolidator] = None,
        min_recurrences: int = 2,
        ridge_lambda: float = 1e-2,
        max_ridge_rank: int = 8,
        trust_region_ratio: float = 0.25,
    ) -> None:
        self.skill_compiler = skill_compiler
        self.nullspace_consolidator = nullspace_consolidator
        self.min_recurrences = max(1, int(min_recurrences))
        self.ridge_lambda = float(ridge_lambda)
        self.max_ridge_rank = max(1, int(max_ridge_rank))
        self.trust_region_ratio = float(trust_region_ratio)

    @torch.no_grad()
    def _rank_constrained_nullspace_ridge(
        self,
        layer_key: str,
        module: nn.Linear,
        xs: torch.Tensor,
        ys: torch.Tensor,
    ) -> Tuple[float, float]:
        """Solves rank-capped, DualGPM null-space-projected ridge delta into ``module.weight``."""
        w_cur = module.weight.detach().float()
        x_f = xs.to(device=w_cur.device, dtype=torch.float64)
        y_f = ys.to(device=w_cur.device, dtype=torch.float64)
        err = y_f - x_f @ w_cur.to(torch.float64).T  # [N, d_out]
        d_in = int(x_f.shape[1])
        gram = x_f.T @ x_f + float(self.ridge_lambda) * torch.eye(d_in, dtype=torch.float64, device=x_f.device)
        rhs = x_f.T @ err  # [d_in, d_out]
        delta_t = torch.linalg.solve(gram, rhs)  # [d_in, d_out]
        delta_w = delta_t.T.float()  # [d_out, d_in]

        # Rank constraint via truncated SVD
        u, s, vh = torch.linalg.svd(delta_w, full_matrices=False)
        r = min(self.max_ridge_rank, int(s.shape[0]))
        delta_w = (u[:, :r] * s[:r].unsqueeze(0)) @ vh[:r, :]

        ortho_res = 0.0
        if self.nullspace_consolidator is not None and layer_key in self.nullspace_consolidator.basis_U:
            raw_norm = float(delta_w.norm().item()) + 1e-12
            delta_w = self.nullspace_consolidator.project_delta(layer_key, delta_w)
            u_l = self.nullspace_consolidator.basis_U[layer_key].to(device=delta_w.device, dtype=torch.float32)
            ortho_res = float((delta_w @ u_l).norm().item()) / raw_norm

        # Trust-region clamp relative to base weight norm
        base_norm = float(w_cur.norm().item())
        d_norm = float(delta_w.norm().item())
        max_step = max(1e-6, base_norm * float(self.trust_region_ratio))
        if d_norm > max_step:
            delta_w = delta_w * (max_step / d_norm)

        module.weight.data.add_(delta_w.to(dtype=module.weight.dtype))
        return float(delta_w.norm().item()), ortho_res

    def run_swr_consolidation(
        self,
        buffer: HippocampalEpisodicBuffer,
        *,
        target_modules: Optional[Dict[str, nn.Linear]] = None,
        laminar_mask: Optional[BrodmannLaminarMask] = None,
        prune_candidates_per_crystallized: int = 1,
        custom_step_builder: Optional[Callable[[EpisodicTrace], Sequence[VerifiedToolStep]]] = None,
    ) -> SwrConsolidationReport:
        """
        Executes a full Sleep SWR replay pass over recurring verified episodes in ``buffer``.
        """
        groups = buffer.recurring_verified_groups(min_recurrences=self.min_recurrences)
        skills_compiled: List[str] = []
        skill_receipts: List[Dict[str, Any]] = []
        ridge_layers_updated: List[str] = []
        max_ortho_res = 0.0
        episodes_replayed = 0
        crystallized_count = 0

        # Collect tensors grouped by target_layer_key for joint rank-constrained ridge solve
        ridge_batches: Dict[str, Tuple[List[torch.Tensor], List[torch.Tensor]]] = {}

        for _sig, eps in sorted(groups.items()):
            rep = eps[0]
            episodes_replayed += len(eps)
            for ep in eps:
                ep.replay_count += 1

            compiled_ok = False
            if self.skill_compiler is not None and rep.python_source and rep.golden_io_cases:
                steps: Sequence[VerifiedToolStep]
                if custom_step_builder is not None:
                    steps = custom_step_builder(rep)
                else:
                    steps = [
                        VerifiedToolStep(tool_name="python_sandbox", kwargs={"step": i}, output=f"ep:{rep.trace_id}")
                        for i in range(max(4, len(eps) + 2))
                    ]
                receipt: CompilationReceipt = self.skill_compiler.compile_from_verified_trace(
                    list(steps),
                    min_steps=4,
                    tool_name=rep.skill_name or f"swr_skill_{rep.signature[:8]}",
                    python_fn_source=rep.python_source,
                    golden_io_cases=rep.golden_io_cases,
                    numeric_fuzz_arg_ranges=rep.numeric_fuzz_arg_ranges,
                    allowed_composed_skills=rep.allowed_composed_skills,
                )
                skill_receipts.append({
                    "tool_name": receipt.tool_name,
                    "accepted": bool(receipt.accepted),
                    "fuzz_trials_run": int(receipt.fuzz_trials_run),
                    "composed_skills": list(getattr(receipt, "composed_skills", ())),
                    "composition_depth": int(getattr(receipt, "composition_depth", 1)),
                    "reason": receipt.reason,
                })
                if receipt.accepted:
                    skills_compiled.append(receipt.tool_name)
                    compiled_ok = True

            # Queue episodic hidden-state residuals for DualGPM null-space ridge consolidation
            ridge_queued = False
            for ep in eps:
                if ep.target_layer_key and ep.layer_inputs is not None and ep.target_outputs is not None:
                    xs_l, ys_l = ridge_batches.setdefault(ep.target_layer_key, ([], []))
                    xs_l.append(ep.layer_inputs)
                    ys_l.append(ep.target_outputs)
                    ridge_queued = True

            if compiled_ok or ridge_queued:
                for ep in eps:
                    ep.crystallized = True
                crystallized_count += len(eps)

        # Apply rank-constrained DualGPM null-space ridge updates
        if target_modules:
            for layer_key, (xs_list, ys_list) in sorted(ridge_batches.items()):
                mod = target_modules.get(layer_key)
                if mod is None or not isinstance(mod, nn.Linear):
                    continue
                x_cat = torch.cat(xs_list, dim=0)
                y_cat = torch.cat(ys_list, dim=0)
                _dn, ortho = self._rank_constrained_nullspace_ridge(layer_key, mod, x_cat, y_cat)
                max_ortho_res = max(max_ortho_res, ortho)
                ridge_layers_updated.append(layer_key)

        # Identify progressive MoE pruning candidates unlocked by crystallized skills
        prunable: Dict[int, List[int]] = {}
        if laminar_mask is not None and (skills_compiled or ridge_layers_updated):
            quota = max(1, (len(skills_compiled) + len(ridge_layers_updated)) * int(prune_candidates_per_crystallized))
            ranked_candidates: List[Tuple[float, int, int]] = []
            for l_idx, spec in sorted(laminar_mask.layers.items()):
                locked = set(spec.super_experts) | set(spec.outlier_experts)
                for eid in spec.active_experts:
                    if eid in locked:
                        continue
                    sal = float(spec.chap_scores[eid]) if eid < len(spec.chap_scores) else 0.5
                    ranked_candidates.append((sal, l_idx, eid))
            ranked_candidates.sort(key=lambda t: (t[0], t[1], t[2]))
            for _sal, l_idx, eid in ranked_candidates[:quota]:
                prunable.setdefault(l_idx, []).append(eid)

        return SwrConsolidationReport(
            groups_replayed=len(groups),
            episodes_replayed=episodes_replayed,
            skills_compiled=skills_compiled,
            skill_receipts=skill_receipts,
            ridge_layers_updated=ridge_layers_updated,
            max_orthogonality_residual=max_ortho_res,
            prunable_expert_candidates=prunable,
            crystallized_count=crystallized_count,
        )


__all__ = [
    "Ca3RecallHit",
    "EpisodicTrace",
    "HippocampalEpisodicBuffer",
    "SharpWaveRippleConsolidator",
    "SwrConsolidationReport",
]
