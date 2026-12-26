"""
Project Armstrong — Prefrontal Predictive-Coding World Model (Ring-1).

Lightweight symbolic + latent state-transition predictor and counterfactual rollout
scorer driven by prediction-error curiosity. Designed to lift:
  - ``interactive_frontier_env``: detects no-ops, predicts progress/regression, and
    ranks actions via bounded counterfactual lookahead + curiosity bonus.
  - ``abductive_program_inversion``: ranks candidate program witnesses by minimizing
    predicted-vs-observed input/output residual error.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch


def _hash_state_to_vec(state_key: Any, dim: int) -> torch.Tensor:
    vec = torch.zeros(max(4, int(dim)), dtype=torch.float32)
    raw = str(state_key).encode("utf-8")
    digest = hashlib.blake2b(raw, digest_size=min(64, max(16, dim))).digest()
    for i in range(vec.numel()):
        b = digest[i % len(digest)]
        vec[i] = (float(b) / 127.5) - 1.0
    norm = float(vec.norm().item())
    if norm > 1e-8:
        vec /= norm
    return vec


@dataclass
class TransitionStats:
    """Empirical symbolic statistics for an action across transitions."""

    attempts: int = 0
    progress_hits: int = 0
    regression_hits: int = 0
    noop_hits: int = 0
    cumulative_pred_error: float = 0.0
    mean_reward_delta: float = 0.0

    def update(self, *, progressed: bool, regressed: bool, is_noop: bool, pred_error: float, reward_delta: float) -> None:
        self.attempts += 1
        if progressed:
            self.progress_hits += 1
        if regressed:
            self.regression_hits += 1
        if is_noop:
            self.noop_hits += 1
        self.cumulative_pred_error += max(0.0, float(pred_error))
        alpha = 1.0 / float(self.attempts)
        self.mean_reward_delta = (1.0 - alpha) * self.mean_reward_delta + alpha * float(reward_delta)

    @property
    def mean_pred_error(self) -> float:
        return self.cumulative_pred_error / float(max(1, self.attempts))


@dataclass
class RolloutScore:
    action: int
    total_score: float
    predicted_progress: float
    curiosity_bonus: float
    noop_penalty: float
    regression_penalty: float
    depth_used: int


class PrefrontalWorldModel:
    """
    Predictive-coding world model combining:
      1. Symbolic transition graph ``(state_key, action) -> next_state_key`` with
         no-op / progress / regression accounting.
      2. Lightweight latent linear transition predictor ``s_{t+1} ≈ s_t + W_a s_t``
         updated via bounded online delta rule (curiosity = ||s_{t+1} - s_hat_{t+1}||).
      3. Bounded counterfactual rollout scorer (``horizon <= 3``) and abductive
         witness scorer minimizing IO prediction error.
    """

    def __init__(
        self,
        *,
        latent_dim: int = 16,
        lr: float = 0.25,
        curiosity_weight: float = 0.60,
        noop_penalty: float = 2.0,
        regression_penalty: float = 1.5,
        rollout_horizon: int = 2,
    ) -> None:
        self.latent_dim = max(4, int(latent_dim))
        self.lr = float(lr)
        self.curiosity_weight = float(curiosity_weight)
        self.noop_penalty = float(noop_penalty)
        self.regression_penalty = float(regression_penalty)
        self.rollout_horizon = max(1, min(3, int(rollout_horizon)))

        self._transitions: Dict[Tuple[str, int], Tuple[str, float, bool]] = {}
        self._action_stats: Dict[int, TransitionStats] = {}
        self._action_mats: Dict[int, torch.Tensor] = {}
        self._visited_states: Dict[str, int] = {}
        self._total_observations: int = 0
        self._prediction_errors: List[float] = []

    def reset(self) -> None:
        self._transitions.clear()
        self._action_stats.clear()
        self._action_mats.clear()
        self._visited_states.clear()
        self._total_observations = 0
        self._prediction_errors.clear()

    def _to_latent(self, state_key: Any, latent_vec: Optional[torch.Tensor]) -> torch.Tensor:
        if latent_vec is None:
            return _hash_state_to_vec(state_key, self.latent_dim)
        v = latent_vec.detach().float().reshape(-1).cpu()
        if v.numel() != self.latent_dim:
            if v.numel() > self.latent_dim:
                v = v[: self.latent_dim]
            else:
                out = torch.zeros(self.latent_dim, dtype=torch.float32)
                out[: v.numel()] = v
                v = out
        return v

    def _get_mat(self, action: int) -> torch.Tensor:
        a = int(action)
        if a not in self._action_mats:
            self._action_mats[a] = torch.zeros((self.latent_dim, self.latent_dim), dtype=torch.float32)
        return self._action_mats[a]

    @torch.no_grad()
    def predict_next_latent(
        self,
        state_key: Any,
        action: int,
        *,
        state_vec: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        s = self._to_latent(state_key, state_vec)
        w = self._get_mat(action)
        return s + (w @ s)

    @torch.no_grad()
    def observe_transition(
        self,
        state_key: Any,
        action: int,
        next_state_key: Any,
        *,
        reward_delta: float = 0.0,
        progressed: bool = False,
        regressed: bool = False,
        state_vec: Optional[torch.Tensor] = None,
        next_state_vec: Optional[torch.Tensor] = None,
    ) -> float:
        """
        Records a transition, updates the predictive-coding latent model, and returns
        the exact prediction error (intrinsic curiosity signal).
        """
        sk = str(state_key)
        nk = str(next_state_key)
        act = int(action)
        is_noop = (sk == nk) and (not progressed) and (not regressed)

        s_t = self._to_latent(sk, state_vec)
        s_next = self._to_latent(nk, next_state_vec)
        s_pred = self.predict_next_latent(sk, act, state_vec=s_t)
        err_vec = s_next - s_pred
        pred_error = float(err_vec.norm().item())

        # Bounded normalized delta-rule update (LMS / predictive-coding error projection)
        denom = float(torch.dot(s_t, s_t).item()) + 1.0
        w = self._get_mat(act)
        step = (self.lr / denom) * torch.outer(err_vec, s_t)
        w.add_(step.clamp(-0.5, 0.5))

        self._transitions[(sk, act)] = (nk, float(reward_delta), is_noop)
        st = self._action_stats.setdefault(act, TransitionStats())
        st.update(
            progressed=bool(progressed or reward_delta > 0.0),
            regressed=bool(regressed or reward_delta < 0.0),
            is_noop=is_noop,
            pred_error=pred_error,
            reward_delta=float(reward_delta),
        )
        self._visited_states[sk] = self._visited_states.get(sk, 0) + 1
        self._visited_states[nk] = self._visited_states.get(nk, 0)
        self._total_observations += 1
        self._prediction_errors.append(pred_error)
        return pred_error

    def _rollout_value(self, state_key: str, depth: int, visited: set[str]) -> float:
        if depth <= 0:
            return 0.0
        best = 0.0
        for (sk, act), (nk, rew, is_noop) in self._transitions.items():
            if sk != state_key or nk in visited:
                continue
            st = self._action_stats.get(act)
            val = rew - (self.noop_penalty * 0.5 if is_noop else 0.0)
            if st is not None and st.progress_hits > st.regression_hits:
                val += 0.5
            if nk not in visited and depth > 1:
                val += 0.6 * self._rollout_value(nk, depth - 1, visited | {nk})
            best = max(best, val)
        return best

    def rank_actions(
        self,
        state_key: Any,
        available_actions: Sequence[int],
    ) -> List[RolloutScore]:
        """
        Scores candidate actions using predicted progress, counterfactual lookahead,
        prediction-error curiosity, and learned no-op / regression penalties.
        """
        sk = str(state_key)
        scores: List[RolloutScore] = []
        for raw_a in available_actions:
            act = int(raw_a)
            st = self._action_stats.get(act)
            edge = self._transitions.get((sk, act))
            is_untried_here = edge is None

            if st is None:
                pred_prog = 0.0
                curiosity = self.curiosity_weight * 1.5
                n_pen = 0.0
                r_pen = 0.0
                lookahead = 0.0
                depth_used = 1
            else:
                p_rate = st.progress_hits / float(max(1, st.attempts))
                reg_rate = st.regression_hits / float(max(1, st.attempts))
                noop_rate = st.noop_hits / float(max(1, st.attempts))
                pred_prog = 2.0 * p_rate + st.mean_reward_delta
                novelty_factor = 1.0 if is_untried_here else 0.35
                curiosity = self.curiosity_weight * (novelty_factor + min(1.5, st.mean_pred_error))
                # Strongly suppress consistently no-op or regressing actions
                n_pen = self.noop_penalty * noop_rate if (st.progress_hits == 0 and st.attempts >= 1) else 0.25 * noop_rate
                r_pen = self.regression_penalty * reg_rate if (st.regression_hits > st.progress_hits) else 0.2 * reg_rate
                lookahead = 0.0
                depth_used = 1
                if edge is not None:
                    nk, rew, is_noop = edge
                    lookahead = rew + 0.6 * self._rollout_value(nk, self.rollout_horizon - 1, {sk, nk})
                    if is_noop:
                        n_pen += self.noop_penalty
                    depth_used = self.rollout_horizon

            total = pred_prog + curiosity + lookahead - n_pen - r_pen
            scores.append(
                RolloutScore(
                    action=act,
                    total_score=round(total, 6),
                    predicted_progress=round(pred_prog, 6),
                    curiosity_bonus=round(curiosity, 6),
                    noop_penalty=round(n_pen, 6),
                    regression_penalty=round(r_pen, 6),
                    depth_used=depth_used,
                )
            )
        scores.sort(key=lambda rs: (-rs.total_score, rs.action))
        return scores

    @staticmethod
    def score_abductive_witness(
        candidate_fn: Callable[[Any], Any],
        examples: Sequence[Tuple[Any, Any]],
    ) -> float:
        """
        Scores an abductive program-inversion hypothesis by negative prediction error
        across observed ``(input, target_output)`` pairs (``0.0`` = exact match).
        """
        if not examples:
            return float("-inf")
        total_err = 0.0
        for x, y_true in examples:
            try:
                y_pred = candidate_fn(x)
            except (ArithmeticError, ValueError, TypeError, IndexError, KeyError):
                return float("-inf")
            if isinstance(y_true, (int, float)) and isinstance(y_pred, (int, float)):
                total_err += abs(float(y_pred) - float(y_true))
            else:
                total_err += 0.0 if y_pred == y_true else 1.0
        return -total_err / float(len(examples))

    def invert_abductive_candidates(
        self,
        candidates: Sequence[Any],
        eval_candidate_on_input: Callable[[Any, Any], Any],
        examples: Sequence[Tuple[Any, Any]],
    ) -> Tuple[Optional[Any], float]:
        """Selects the candidate witness minimizing IO prediction error."""
        best_cand: Optional[Any] = None
        best_score = float("-inf")
        for cand in candidates:
            sc = self.score_abductive_witness(lambda x, c=cand: eval_candidate_on_input(c, x), examples)
            if sc > best_score:
                best_score = sc
                best_cand = cand
                if sc == 0.0:
                    break
        return best_cand, best_score

    def mean_prediction_error(self) -> float:
        if not self._prediction_errors:
            return 0.0
        return sum(self._prediction_errors) / float(len(self._prediction_errors))

    def summary(self) -> Dict[str, Any]:
        return {
            "total_observations": int(self._total_observations),
            "unique_edges": len(self._transitions),
            "unique_actions_modeled": len(self._action_stats),
            "mean_prediction_error": round(self.mean_prediction_error(), 6),
            "rollout_horizon": int(self.rollout_horizon),
        }

    def select_arc_pipeline_with_d2(
        self,
        train_pairs: Sequence[Mapping[str, Any]],
        base_pipelines: Sequence[Sequence[str]],
        deliberate_pipelines: Sequence[Sequence[str]],
        apply_fn: Callable[[Any, Sequence[str], Dict[int, int]], Any],
        *,
        bg_gate: Optional[Any] = None,
        trn_controller: Optional[Any] = None,
        recurrent_engine: Optional[Any] = None,
        sample_input_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[List[str], Dict[int, int], Dict[str, Any]]:
        """
        D1 -> D2 counterfactual pipeline search for ``arc_agi_2_compositional``:
          1. Fast D1 scan over ``base_pipelines`` scoring IO prediction error (``0.0`` = exact).
          2. When D1 leaves nonzero prediction error, arbitrates via ``BasalGangliaGate``
             (``INDIRECT_D2_NOGO_DELIBERATE``, shifting TRN to ``CORE_AUDITOR`` and
             optionally executing a KL-halted ``MacroBlockRecurrentDepthEngine`` unroll),
             then evaluates ``deliberate_pipelines`` minimizing residual pixel mismatch.
        """
        from armstrong.subcortical.acc_ghost_monitor import AlarmKind, NociceptiveAlarm
        from armstrong.subcortical.mtp_free_energy import ComputeRegime, FreeEnergyReading

        def _fit_and_score(ops: Sequence[str]) -> Tuple[Optional[Dict[int, int]], float]:
            cmap: Dict[int, int] = {}
            for pair in train_pairs:
                t_in = apply_fn(pair["input"], ops, {})
                t_out = pair["output"]
                if len(t_in) != len(t_out) or len(t_in[0]) != len(t_out[0]):
                    return None, -1.0
                for r_in, r_out in zip(t_in, t_out):
                    for a, b in zip(r_in, r_out):
                        if a in cmap and cmap[a] != b:
                            return None, -1.0
                        cmap[a] = b
            full_ops = list(ops) + ["recolor"]
            err = 0.0
            total_cells = 0
            for pair in train_pairs:
                pred = apply_fn(pair["input"], full_ops, cmap)
                gt = pair["output"]
                for rp, rg in zip(pred, gt):
                    for a, b in zip(rp, rg):
                        total_cells += 1
                        if a != b:
                            err += 1.0
            score = -(err / float(max(1, total_cells)))
            return (cmap if err == 0.0 else None), score

        best_score = float("-inf")
        for cand in base_pipelines:
            cmap, sc = _fit_and_score(cand)
            best_score = max(best_score, sc)
            if cmap is not None:
                pathway = "DIRECT_D1_GO"
                if bg_gate is not None:
                    dec = bg_gate.arbitrate(
                        NociceptiveAlarm(AlarmKind.NONE, 0.02, 0.01, [], 0.02),
                        FreeEnergyReading(0.05, 0.12, 0.10, ComputeRegime.SYSTEM1_REFLEX),
                        routing_entropy=0.6,
                        trn_controller=trn_controller,
                    )
                    pathway = dec.pathway.value
                return list(cand) + ["recolor"], cmap, {
                    "pathway": pathway,
                    "residual_error": 0.0,
                    "d2_unrolls_executed": 0,
                }

        # D1 residual nonzero -> escalate through BasalGangliaGate D2 deliberation
        d2_unrolls = 0
        pathway = "INDIRECT_D2_NOGO_DELIBERATE"
        if bg_gate is not None:
            surprise = min(1.5, 0.75 + abs(best_score if math.isfinite(best_score) else 1.0))
            dec = bg_gate.arbitrate(
                NociceptiveAlarm(AlarmKind.NONE, 0.05, 0.03, [], 0.05),
                FreeEnergyReading(0.70, 1.80, surprise, ComputeRegime.SYSTEM2_DELIBERATE),
                routing_entropy=1.85,
                trn_controller=trn_controller,
            )
            pathway = dec.pathway.value
            if recurrent_engine is not None and sample_input_ids is not None:
                rec_out = bg_gate.dispatch_d2_recurrent_unroll(
                    dec, recurrent_engine, sample_input_ids, use_cache=False
                )
                d2_unrolls = int(getattr(rec_out, "unrolls_executed", 1))

        for cand in deliberate_pipelines:
            cmap, sc = _fit_and_score(cand)
            best_score = max(best_score, sc)
            if cmap is not None:
                self.observe_transition("arc_d1_miss", 1, "arc_d2_exact", reward_delta=1.0, progressed=True)
                return list(cand) + ["recolor"], cmap, {
                    "pathway": pathway,
                    "residual_error": 0.0,
                    "d2_unrolls_executed": d2_unrolls,
                }

        return [], {}, {
            "pathway": pathway,
            "residual_error": round(abs(best_score) if math.isfinite(best_score) else 1.0, 6),
            "d2_unrolls_executed": d2_unrolls,
        }


__all__ = [
    "PrefrontalWorldModel",
    "RolloutScore",
    "TransitionStats",
]
