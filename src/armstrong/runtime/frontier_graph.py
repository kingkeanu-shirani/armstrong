"""
Project Armstrong — Epistemic Frontier-Graph & Moore-Machine World Model (Track B).

Implements ``FrontierGraph`` enhanced with ``NIMI-research/Tycho``'s ``UNKNOWN = -1``
epistemic Moore-machine world model for interactive black-box environments:
  1. Canonical ``blake2b`` state-action multigraph ignoring volatile step counters.
  2. Dead self-loop detection (``s' == s``) and trap/reset regression blocking
     (``s' == s_start`` from a non-start state, inventory loss, or lower-progress
     state regression), plus global trap blacklisting and soft ``joint_noop`` ranking.
  3. Explicit ``UNKNOWN = -1`` frontier tracking + ``first_divergence`` latent-state
     splitting: when an identical visible observation transitions differently before vs.
     after acquiring a latent key/switch, splits the latent node key on minimal
     distinguishing action/flag history.
  4. Shortest-path BFS planner routing directly to maximum-curiosity unexplored
     ``(state, action)`` frontiers under tight step budgets, exposing
     ``solve_interactive_env(env)`` and ``as_env_solver(...)`` hooks compatible with
     ``ArmstrongGauntletSolver(env_solver=...)``.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import hashlib
import json
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple


UNKNOWN: int = -1
BLOCKED_NOOP: str = "__NOOP__"
BLOCKED_TRAP: str = "__TRAP__"
BLOCKED_REGRESS: str = "__REGRESS__"

# Strict anti-hang caps for short-horizon Bayesian action-outcome DP
MAX_SHORT_HORIZON_REM: int = 4
MAX_DP_STATES_VISITED: int = 256
MAX_DP_CANDIDATES: int = 6
MAX_STEP_DECISION_SEC: float = 0.05

_VOLATILE_OBS_KEYS: Set[str] = {
    "step",
    "episode_step",
    "steps_remaining",
    "last_effect",
    "done",
    "elapsed_ms",
    "timestamp",
}


class ActionTrajectory(list):
    """
    List subclass carrying ``.action_history`` and metadata so it works seamlessly both
    as a plain action list AND when returned directly to ``ArmstrongGauntletSolver``.
    """

    def __init__(
        self,
        actions: Sequence[int],
        *,
        goal_reached: bool = False,
        confidence: float = 0.5,
        stats: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(int(a) for a in actions)
        self.action_history: List[int] = list(self)
        self.goal_reached: bool = bool(goal_reached)
        self.confidence: float = float(confidence)
        self.stats: Dict[str, Any] = dict(stats or {})


@dataclass
class FrontierNode:
    node_key: str
    obs_hash: str
    latent_tag: str
    depth: int
    inventory_hint: int = 0
    # Maps action_id -> destination node_key (str) OR UNKNOWN (-1)
    transitions: Dict[int, Any] = field(default_factory=dict)
    blocked_actions: Dict[int, str] = field(default_factory=dict)


@dataclass
class FrontierSolveResult:
    goal_reached: bool
    action_history: List[int]
    steps_used: int
    step_budget: int
    states_discovered: int
    latent_splits: int
    traps_blocked: List[int]
    noops_detected: int
    confidence: float


def canonical_obs_hash(obs: Any) -> str:
    """
    Computes a canonical ``blake2b`` digest of an environment observation while
    stripping volatile counters (``step``, ``episode_step``, ``steps_remaining``, etc.).
    """
    if isinstance(obs, dict):
        if "state_hash" in obs and obs["state_hash"] is not None:
            core: Dict[str, Any] = {
                "state_hash": obs["state_hash"],
                "zone": obs.get("zone"),
                "inventory_size": obs.get("inventory_size"),
                "door_locked": obs.get("door_locked"),
                "goal_reached": bool(obs.get("goal_reached", False)),
            }
        else:
            core = {k: v for k, v in obs.items() if k not in _VOLATILE_OBS_KEYS}
        payload = json.dumps(core, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    else:
        payload = repr(obs).encode("utf-8")
    return hashlib.blake2b(payload, digest_size=10).hexdigest()


def _compose_latent_key(obs_hash: str, latent_tag: str) -> str:
    if not latent_tag:
        return obs_hash
    raw = f"{obs_hash}|latent:{latent_tag}".encode("utf-8")
    return f"{obs_hash}:{hashlib.blake2b(raw, digest_size=4).hexdigest()}"


def _obs_inventory(obs: Any) -> int:
    if isinstance(obs, dict):
        val = obs.get("inventory_size", obs.get("keys", 0))
        if isinstance(val, (int, float)):
            return int(val)
    return 0


def _obs_goal_reached(obs: Any) -> bool:
    if isinstance(obs, dict):
        return bool(obs.get("goal_reached", False))
    return False


def _obs_done(obs: Any) -> bool:
    if isinstance(obs, dict):
        return bool(obs.get("done", False))
    return False


def _obs_last_effect(obs: Any) -> str:
    if isinstance(obs, dict):
        return str(obs.get("last_effect", "")).lower()
    return ""


class FrontierGraph:
    """
    Epistemic Moore-Machine World Model & Shortest-Path Frontier Explorer.

    Tracks every ``(state, action)`` slot explicitly as ``UNKNOWN = -1`` until observed,
    blocks dead self-loops and trap/reset regressions, splits aliased latent states upon
    transition divergence, and plans shortest safe BFS paths to maximum-curiosity frontiers.
    """

    def __init__(
        self,
        num_actions: int,
        *,
        curiosity_tiebreak_mode: str = "default",
        max_dp_horizon: int = MAX_SHORT_HORIZON_REM,
        max_dp_states: int = MAX_DP_STATES_VISITED,
        max_step_budget_sec: float = MAX_STEP_DECISION_SEC,
    ) -> None:
        if num_actions < 1:
            raise ValueError("num_actions must be >= 1.")
        self.num_actions = int(num_actions)
        self.curiosity_tiebreak_mode = str(curiosity_tiebreak_mode or "default")
        self.max_dp_horizon: int = max(0, min(int(max_dp_horizon), MAX_SHORT_HORIZON_REM))
        self.max_dp_states: int = max(1, min(int(max_dp_states), MAX_DP_STATES_VISITED))
        self.max_step_budget_sec: float = min(max(float(max_step_budget_sec), 1e-4), MAX_STEP_DECISION_SEC)
        self.nodes: Dict[str, FrontierNode] = {}
        self.start_key: Optional[str] = None
        self.start_obs_hash: Optional[str] = None

        # Global action diagnostics across discovered states
        self.global_trap_actions: Set[int] = set()
        self.action_noop_states: Dict[int, Set[str]] = {a: set() for a in range(self.num_actions)}
        self.action_safe_depth_noops: Dict[int, Set[str]] = {a: set() for a in range(self.num_actions)}
        self.action_progress_count: Dict[int, int] = {a: 0 for a in range(self.num_actions)}
        self.action_regress_count: Dict[int, int] = {a: 0 for a in range(self.num_actions)}
        self.action_lateral_count: Dict[int, int] = {a: 0 for a in range(self.num_actions)}
        self.action_try_count: Dict[int, int] = {a: 0 for a in range(self.num_actions)}

        # Latent-state splitting ledger (maps obs_hash -> list of known distinguishing action tags)
        self.obs_to_latent_tags: Dict[str, List[str]] = {}
        self.latent_splits: int = 0
        self.noops_detected: int = 0

        # Active episode latent trajectory & clean entry-action tracking (preserved across no-ops)
        self._episode_actions: List[int] = []
        self._active_latent_tag: str = ""
        self._current_key: Optional[str] = None
        self._node_entry_action: Dict[str, int] = {}
        self._last_entry_action: Optional[int] = None
        self._steps_remaining: int = 64

        # Measurable Explore-Exploit no-progress segment staleness tracking (S_t = c_t + e_t + n_t)
        self._max_depth_seen: int = 0
        self._max_inv_seen: int = 0
        self._seg_nodes: Set[str] = set()
        self._seg_edge_counts: Dict[Tuple[str, str], int] = {}
        self._seg_node_counts: Dict[str, int] = {}

        # Bounded DP telemetry
        self.last_dp_states_visited: int = 0
        self.max_dp_states_visited: int = 0
        self.max_decision_elapsed_sec: float = 0.0

    def _ensure_node(
        self,
        obs_hash: str,
        *,
        latent_tag: str = "",
        depth: int = 0,
        inventory_hint: int = 0,
    ) -> FrontierNode:
        key = _compose_latent_key(obs_hash, latent_tag)
        if key not in self.nodes:
            node = FrontierNode(
                node_key=key,
                obs_hash=obs_hash,
                latent_tag=latent_tag,
                depth=depth,
                inventory_hint=inventory_hint,
                transitions={a: UNKNOWN for a in range(self.num_actions)},
                blocked_actions={},
            )
            self.nodes[key] = node
            tags = self.obs_to_latent_tags.setdefault(obs_hash, [])
            if latent_tag not in tags:
                tags.append(latent_tag)
        else:
            node = self.nodes[key]
            if depth < node.depth:
                node.depth = depth
            if inventory_hint > node.inventory_hint:
                node.inventory_hint = inventory_hint
        return node

    def _reset_no_progress_segment(self, anchor_key: str) -> None:
        self._seg_nodes = {anchor_key}
        self._seg_edge_counts = {}
        self._seg_node_counts = {anchor_key: 1}

    def segment_staleness(self) -> int:
        """
        Computes explore-exploit cyclomatic + repeat staleness ``S_t = c_t + e_t + n_t``
        since the most recent max-depth or inventory progress event.
        """
        v_cnt = len(self._seg_nodes)
        e_cnt = len(self._seg_edge_counts)
        c_t = max(e_cnt - v_cnt + 1, 0) if v_cnt > 0 else 0
        e_t = sum(max(m - 2, 0) for m in self._seg_edge_counts.values())
        n_t = sum(max(c - 2, 0) for c in self._seg_node_counts.values())
        return c_t + e_t + n_t

    def reset_episode(self, initial_obs: Any) -> str:
        """Registers episode start observation and resets current latent trace."""
        obs_h = canonical_obs_hash(initial_obs)
        inv0 = _obs_inventory(initial_obs)
        self._episode_actions = []
        self._active_latent_tag = ""
        self._last_entry_action = None
        node = self._ensure_node(obs_h, latent_tag="", depth=0, inventory_hint=inv0)
        if self.start_key is None:
            self.start_key = node.node_key
            self.start_obs_hash = obs_h
        self._current_key = node.node_key
        if inv0 > self._max_inv_seen:
            self._max_inv_seen = inv0
        self._reset_no_progress_segment(node.node_key)
        return node.node_key

    def _distinguishing_tag(self, prev_actions: Sequence[int]) -> str:
        """Builds a minimal distinguishing latent-flag signature from the recent episode actions."""
        if not prev_actions:
            return "split_0"
        # Minimal suffix of unique non-trap actions that could toggle a latent switch/key
        unique_tail: List[int] = []
        for a in prev_actions[-6:]:
            if a not in self.global_trap_actions and a not in unique_tail:
                unique_tail.append(a)
        if not unique_tail:
            unique_tail = list(prev_actions[-2:])
        return "act:" + ",".join(str(a) for a in unique_tail)

    def record_transition(
        self,
        src_key: str,
        action_id: int,
        next_obs: Any,
    ) -> Tuple[str, str]:
        """
        Records ``(src_key, action_id) -> next_obs`` into the Moore-machine multigraph.

        Detects:
          - Dead self-loops (``s' == s``) -> marks ``(src, action)`` as ``BLOCKED_NOOP``.
          - Trap/reset regressions (explicit ``trap_reset``, return to start from depth > 0,
            or inventory drop to 0) -> marks ``action_id`` in ``global_trap_actions`` or ``BLOCKED_REGRESS``.
          - Latent-state divergence (same ``(src_key, action_id)`` previously led to a different
            observation hash ``prev_dst != next_obs_hash``) -> splits the node on minimal
            distinguishing history!

        Returns ``(new_current_key, transition_kind)``.
        """
        if src_key not in self.nodes:
            raise KeyError(f"Unknown source node key: {src_key}")

        src_node = self.nodes[src_key]
        next_obs_h = canonical_obs_hash(next_obs)
        next_inv = _obs_inventory(next_obs)
        effect = _obs_last_effect(next_obs)
        self.action_try_count[action_id] = self.action_try_count.get(action_id, 0) + 1

        # 1. Check latent-state transition divergence on an already-known transition!
        prev_target = src_node.transitions.get(action_id, UNKNOWN)
        if isinstance(prev_target, str) and prev_target in self.nodes:
            prev_target_obs_h = self.nodes[prev_target].obs_hash
            if prev_target_obs_h != next_obs_h:
                # Divergence detected! The agent's visible obs matched src_node, but a latent
                # flag/key changed the transition outcome -> split the latent node!
                split_tag = self._distinguishing_tag(self._episode_actions)
                if split_tag == src_node.latent_tag:
                    split_tag = f"{split_tag}#s{self.latent_splits + 1}"
                self.latent_splits += 1
                self._active_latent_tag = split_tag
                src_node = self._ensure_node(
                    src_node.obs_hash,
                    latent_tag=split_tag,
                    depth=src_node.depth,
                    inventory_hint=max(src_node.inventory_hint, next_inv),
                )
                src_key = src_node.node_key

        self._episode_actions.append(action_id)

        # 2. Classify trap / reset regression
        is_explicit_trap = effect == "trap_reset"
        is_reset_to_start = (
            self.start_obs_hash is not None
            and next_obs_h == self.start_obs_hash
            and src_node.depth > 0
            and (next_inv < src_node.inventory_hint or src_node.depth >= 2 or is_explicit_trap)
        )
        if is_explicit_trap or (is_reset_to_start and effect != "backtrack"):
            self.global_trap_actions.add(action_id)
            src_node.blocked_actions[action_id] = BLOCKED_TRAP
            src_node.transitions[action_id] = self.start_key
            self._episode_actions = []
            self._active_latent_tag = ""
            self._last_entry_action = None
            assert self.start_key is not None
            self._current_key = self.start_key
            self._seg_nodes.add(self.start_key)
            self._seg_node_counts[self.start_key] = self._seg_node_counts.get(self.start_key, 0) + 1
            return self.start_key, "trap"

        # 3. Classify dead self-loop (s' == s) — NEVER overwrite _last_entry_action on no-ops!
        if next_obs_h == src_node.obs_hash and not _obs_goal_reached(next_obs):
            self.noops_detected += 1
            self.action_noop_states[action_id].add(src_key)
            if src_node.depth > 0:
                self.action_safe_depth_noops[action_id].add(src_key)
            src_node.blocked_actions[action_id] = BLOCKED_NOOP
            src_node.transitions[action_id] = src_key
            self._current_key = src_key
            self._seg_nodes.add(src_key)
            self._seg_node_counts[src_key] = self._seg_node_counts.get(src_key, 0) + 1
            return src_key, "noop"

        # 4. Resolve destination node (keeping current latent tag if non-empty & not reset)
        dst_tag = self._active_latent_tag
        # If this obs_hash already exists at shallower depth with no latent tag, reuse it on backtrack
        plain_dst_key = _compose_latent_key(next_obs_h, "")
        if plain_dst_key in self.nodes and self.nodes[plain_dst_key].depth < src_node.depth:
            dst_node = self.nodes[plain_dst_key]
            src_node.blocked_actions[action_id] = BLOCKED_REGRESS
            src_node.transitions[action_id] = dst_node.node_key
            self.action_regress_count[action_id] = self.action_regress_count.get(action_id, 0) + 1
            self._last_entry_action = action_id
            self._current_key = dst_node.node_key
            edge = (src_key, dst_node.node_key) if src_key <= dst_node.node_key else (dst_node.node_key, src_key)
            self._seg_nodes.add(dst_node.node_key)
            self._seg_edge_counts[edge] = self._seg_edge_counts.get(edge, 0) + 1
            self._seg_node_counts[dst_node.node_key] = self._seg_node_counts.get(dst_node.node_key, 0) + 1
            return dst_node.node_key, "regress"

        dst_node = self._ensure_node(
            next_obs_h,
            latent_tag=dst_tag,
            depth=src_node.depth + 1,
            inventory_hint=next_inv,
        )
        src_node.transitions[action_id] = dst_node.node_key
        if dst_node.depth > src_node.depth or _obs_goal_reached(next_obs):
            self.action_progress_count[action_id] = self.action_progress_count.get(action_id, 0) + 1
            self._node_entry_action[dst_node.node_key] = action_id
            kind = "progress"
        elif dst_node.depth < src_node.depth:
            src_node.blocked_actions[action_id] = BLOCKED_REGRESS
            self.action_regress_count[action_id] = self.action_regress_count.get(action_id, 0) + 1
            kind = "regress"
        else:
            self.action_lateral_count[action_id] = self.action_lateral_count.get(action_id, 0) + 1
            kind = "lateral"

        self._last_entry_action = action_id
        self._current_key = dst_node.node_key
        if dst_node.depth > self._max_depth_seen or next_inv > self._max_inv_seen:
            self._max_depth_seen = max(self._max_depth_seen, dst_node.depth)
            self._max_inv_seen = max(self._max_inv_seen, next_inv)
            self._reset_no_progress_segment(dst_node.node_key)
        else:
            edge = (src_key, dst_node.node_key) if src_key <= dst_node.node_key else (dst_node.node_key, src_key)
            self._seg_nodes.add(dst_node.node_key)
            self._seg_edge_counts[edge] = self._seg_edge_counts.get(edge, 0) + 1
            self._seg_node_counts[dst_node.node_key] = self._seg_node_counts.get(dst_node.node_key, 0) + 1
        return dst_node.node_key, kind

    def unknown_actions(self, node_key: str) -> List[int]:
        """Returns all non-blacklisted ``UNKNOWN = -1`` actions at ``node_key``."""
        node = self.nodes[node_key]
        return [
            a
            for a in range(self.num_actions)
            if node.transitions.get(a, UNKNOWN) == UNKNOWN
            and a not in self.global_trap_actions
            and a not in node.blocked_actions
        ]

    # EVOLVE-BLOCK-START: frontier_curiosity_key
    def _action_posterior_profile(
        self,
        action_id: int,
        *,
        depth: int = 0,
        entry_action: Optional[int] = None,
    ) -> Tuple[float, float, List[Tuple[float, int]], int, int, int, int, int]:
        """
        Computes the 4-tier Bayesian active-pool posterior weight and expected failure
        recovery cost ``(weight, c_fail, cost_dist, active_hits, noop_cnt, try_cnt,
        safe_at_depth, is_entry)`` for an unexplored action at ``depth``.

        4-Tier Active-Pool Ranking (never locks out proven-active actions):
          - Tier 0/1: Proven Active actions (``active_hits > 0``, including earlier-stage
            backtrackers, ordered by safe non-regressing -> untested entry -> regressing)
            and shallow-depth globally Untried actions (``try_cnt == 0`` with early trap
            screening Value-of-Information at ``depth <= 1``).
          - Tier 2: 1-hit No-op actions (``noop_cnt == 1, active_hits == 0``), empirically
            proven non-traps (cost ~1 step) that outrank high-trap-risk untried actions
            at ``depth >= 2``.
          - Tier 3: Confirmed Global No-ops (``noop_cnt >= 2, active_hits == 0``),
            exponentially down-weighted by ``(1 - theta)^noop_cnt``.
        """
        noop_cnt = len(self.action_noop_states.get(action_id, set()))
        prog_hits = self.action_progress_count.get(action_id, 0)
        reg_hits = self.action_regress_count.get(action_id, 0)
        lat_hits = self.action_lateral_count.get(action_id, 0)
        active_hits = prog_hits + reg_hits + lat_hits
        try_cnt = self.action_try_count.get(action_id, 0)
        is_entry = 1 if (entry_action is not None and action_id == entry_action) else 0
        safe_at_depth = 1 if len(self.action_safe_depth_noops.get(action_id, set())) > 0 else 0

        n_known_traps = len(self.global_trap_actions)
        n_known_active = sum(
            1
            for x in range(self.num_actions)
            if (
                self.action_progress_count.get(x, 0)
                + self.action_regress_count.get(x, 0)
                + self.action_lateral_count.get(x, 0)
            )
            > 0
        )
        n_known_reg = sum(1 for x in range(self.num_actions) if self.action_regress_count.get(x, 0) > 0)
        n_tried = sum(1 for x in range(self.num_actions) if self.action_try_count.get(x, 0) > 0)
        n_untried = max(1, self.num_actions - n_tried)

        v_est = max(float(n_known_active), 0.5 * self.num_actions)
        theta = 1.0 / max(v_est, 2.0)
        p_back_prior = 0.05 if n_known_reg > 0 else (1.0 / max(v_est, 2.0))

        exp_traps_total = max(1.0, 0.25 * self.num_actions)
        t_rem = max(0.10, exp_traps_total - n_known_traps)
        g_rem = max(1.5, 0.28 * self.num_actions)
        v_rem = max(0.35, v_est - n_known_active)

        if active_hits > 0:
            weight = 1.0
            if depth == 0 or safe_at_depth:
                c_fail = 1.0
                cost_dist = [(1.0, 1)]
            elif reg_hits > 0:
                c_fail = 2.0
                cost_dist = [(1.0, 2)]
            else:
                pb = min(0.85, p_back_prior * (1.35 if (is_entry and depth >= 2 and n_known_reg == 0) else 0.7))
                c_fail = 1.0 + pb
                cost_dist = [(1.0 - pb, 1), (pb, 2)]
        elif try_cnt == 0:
            p_trap = min(0.65, t_rem / max(n_untried, 1))
            p_act = (1.0 - p_trap) * (v_rem / max(v_rem + g_rem, 1e-6))
            p_back = (p_act * p_back_prior) if depth >= 1 else 0.0
            p_noop_f = max(0.0, 1.0 - p_trap - p_back)
            norm_f = max(p_noop_f + p_back + p_trap, 1e-9)
            if depth == 1:
                weight = p_act * 1.65
                c_fail = 1.0 + 0.5 * p_trap + p_back
            else:
                weight = p_act
                c_fail = 1.0 + p_trap * depth + p_back
            cost_dist = [
                (p_noop_f / norm_f, 1),
                (p_back / norm_f, 2),
                (p_trap / norm_f, 1 + depth),
            ]
        else:
            like_act = (1.0 - theta) ** noop_cnt
            p_act = (v_rem * like_act) / (v_rem * like_act + g_rem)
            weight = p_act
            if depth == 0 or safe_at_depth:
                c_fail = 1.0
                cost_dist = [(1.0, 1)]
            else:
                pb = p_act * p_back_prior
                c_fail = 1.0 + pb
                cost_dist = [(1.0 - pb, 1), (pb, 2)]

        return weight, c_fail, cost_dist, active_hits, noop_cnt, try_cnt, safe_at_depth, is_entry

    def _action_curiosity_key(
        self,
        action_id: int,
        last_action: Optional[int] = None,
        *,
        node_key: Optional[str] = None,
    ) -> Tuple[float, int, int, int, int]:
        """
        Smith's-Rule Bayesian 4-tier active-pool curiosity ranking (higher tuple = higher
        priority). Never locks out proven-active actions behind 1-hit/2-hit no-ops while
        deprioritizing confirmed global no-ops and high-replay-cost traps at deeper stages.
        """
        depth = self.nodes[node_key].depth if (node_key is not None and node_key in self.nodes) else 0
        entry_act = (
            self._node_entry_action.get(node_key, self._last_entry_action)
            if node_key is not None
            else (last_action if last_action is not None else self._last_entry_action)
        )
        weight, c_fail, _, active_hits, _, try_cnt, safe_at_depth, is_entry = self._action_posterior_profile(
            action_id,
            depth=depth,
            entry_action=entry_act,
        )
        score = weight if self._steps_remaining <= 1 else (weight / max(c_fail, 1e-6))
        if self.curiosity_tiebreak_mode == "anti_repeat" and is_entry:
            score *= 0.92
        return (
            round(score, 6),
            1 if active_hits > 0 else 0,
            safe_at_depth,
            -is_entry,
            -try_cnt,
        )
    # EVOLVE-BLOCK-END

    def select_local_frontier_action(self, node_key: str) -> Optional[int]:
        """
        Selects the highest-value ``UNKNOWN`` action at ``node_key`` using Smith's-Rule
        Bayesian 4-tier active-pool ranking, upgraded to strictly bounded short-horizon
        Bayesian search DP when ``2 <= steps_remaining <= max_dp_horizon`` (hard-capped at
        ``rem <= 4``, ``<= 256`` visited DP states, and ``< 50 ms`` per decision step).
        """
        unknowns = self.unknown_actions(node_key)
        if not unknowns:
            return None

        t0 = time.perf_counter()
        depth = self.nodes[node_key].depth
        rem = self._steps_remaining
        entry_act = self._node_entry_action.get(node_key, self._last_entry_action)

        if (
            self.max_dp_horizon >= 2
            and 2 <= rem <= self.max_dp_horizon
            and depth >= 1
            and len(unknowns) >= 2
        ):
            deadline = t0 + self.max_step_budget_sec
            profiles = {
                a: self._action_posterior_profile(a, depth=depth, entry_action=entry_act)
                for a in unknowns
            }
            w_sum = sum(p[0] for p in profiles.values())
            norm = {a: (p[0] / max(w_sum, 1e-9),) + p[1:] for a, p in profiles.items()}
            cands = sorted(
                unknowns,
                key=lambda a: (
                    round(norm[a][0] / max(norm[a][1], 1e-6), 6),
                    1 if norm[a][3] > 0 else 0,
                    -a,
                ),
                reverse=True,
            )[:MAX_DP_CANDIDATES]

            memo: Dict[Tuple[int, int], float] = {}
            states_visited = 0
            state_cap = self.max_dp_states

            def _dp_uncond(r: int, mask: int) -> float:
                nonlocal states_visited
                if r <= 0:
                    return 0.0
                st = (r, mask)
                cached = memo.get(st)
                if cached is not None:
                    return cached
                if states_visited >= state_cap or time.perf_counter() >= deadline:
                    best_fallback = 0.0
                    for idx_c, act in enumerate(cands):
                        if not (mask & (1 << idx_c)):
                            p_act = norm[act][0]
                            if p_act > best_fallback:
                                best_fallback = p_act
                    return best_fallback
                states_visited += 1
                best = 0.0
                for idx_c, act in enumerate(cands):
                    if mask & (1 << idx_c):
                        continue
                    pa, _, cdist, *_ = norm[act]
                    if r == 1:
                        val = pa
                    else:
                        nmask = mask | (1 << idx_c)
                        cont = 0.0
                        for pr, cost in cdist:
                            if pr > 0.0 and r > cost:
                                cont += pr * _dp_uncond(r - cost, nmask)
                        val = pa + cont
                    if val > best:
                        best = val
                memo[st] = best
                return best

            best_a = cands[0]
            best_key = (-1.0, -1, -1, -2, -self.num_actions - 1)
            for idx_c, act in enumerate(cands):
                pa, _, cdist, act_hits, _, _, safe_d, is_ent = norm[act]
                nmask = 1 << idx_c
                cont = 0.0
                for pr, cost in cdist:
                    if pr > 0.0 and rem > cost:
                        cont += pr * _dp_uncond(rem - cost, nmask)
                win_p = pa + cont
                cand_key = (round(win_p, 6), 1 if act_hits > 0 else 0, safe_d, -is_ent, -act)
                if cand_key > best_key:
                    best_key = cand_key
                    best_a = act

            self.last_dp_states_visited = states_visited
            if states_visited > self.max_dp_states_visited:
                self.max_dp_states_visited = states_visited
            elapsed = time.perf_counter() - t0
            if elapsed > self.max_decision_elapsed_sec:
                self.max_decision_elapsed_sec = elapsed
            return best_a

        self.last_dp_states_visited = 0
        chosen = max(
            unknowns,
            key=lambda a: (
                self._action_curiosity_key(a, last_action=entry_act, node_key=node_key),
                -a,
            ),
        )
        elapsed = time.perf_counter() - t0
        if elapsed > self.max_decision_elapsed_sec:
            self.max_decision_elapsed_sec = elapsed
        return chosen

    def shortest_path_to_frontier(self, start_key: str) -> Optional[Tuple[str, List[int]]]:
        """
        Runs shortest-path BFS over known non-trap, non-noop edges to route from ``start_key``
        to the nearest maximum-curiosity node that still has ``UNKNOWN = -1`` actions.

        Returns ``(target_node_key, action_path)`` or ``None`` if no frontier remains.
        """
        if start_key not in self.nodes:
            return None

        # Collect all reachable frontier candidates with their shortest BFS path
        visited: Set[str] = {start_key}
        q: deque[Tuple[str, List[int]]] = deque([(start_key, [])])
        candidates: List[Tuple[int, int, int, int, int, str, List[int]]] = []

        while q:
            cur_key, path = q.popleft()
            unk = self.unknown_actions(cur_key)
            if unk:
                cur_node = self.nodes[cur_key]
                non_global_unk = sum(
                    1
                    for a in unk
                    if not (
                        len(self.action_noop_states.get(a, set())) >= 2
                        and (
                            self.action_progress_count.get(a, 0)
                            + self.action_regress_count.get(a, 0)
                            + self.action_lateral_count.get(a, 0)
                        )
                        == 0
                    )
                )
                # Prefer highest-depth frontier first (deepest progress), then nodes with
                # Tier 0/1/2 actions remaining, then shortest path, then most unexplored actions
                candidates.append(
                    (
                        -cur_node.depth,
                        0 if non_global_unk > 0 else 1,
                        len(path),
                        -non_global_unk,
                        -len(unk),
                        cur_key,
                        path,
                    )
                )

            cur_node = self.nodes[cur_key]
            for a, dst in cur_node.transitions.items():
                if a in self.global_trap_actions:
                    continue
                if cur_node.blocked_actions.get(a) in {BLOCKED_NOOP, BLOCKED_TRAP}:
                    continue
                if not isinstance(dst, str) or dst not in self.nodes or dst in visited:
                    continue
                visited.add(dst)
                q.append((dst, path + [a]))

        if not candidates:
            return None
        candidates.sort(key=lambda item: (item[0], item[1], item[2], item[3], item[4], item[5]))
        _, _, _, _, _, best_key, best_path = candidates[0]
        return best_key, best_path

    def plan_next_action(self, current_key: str) -> Optional[int]:
        """
        Plans the next action from ``current_key``:
          1. If there is a strictly deeper unexplored frontier reachable via known safe
             edges (e.g. immediately after a trap reset back to start!), follow shortest-path
             BFS directly back to the deepest frontier!
          2. Otherwise, pick the highest-curiosity ``UNKNOWN`` action at ``current_key``.
          3. Fallback: follow shortest-path BFS to any remaining ``UNKNOWN`` frontier.
        """
        cur_node = self.nodes[current_key]
        plan = self.shortest_path_to_frontier(current_key)
        if plan is not None:
            target_key, path = plan
            target_node = self.nodes[target_key]
            # If we fell back to a shallower state (e.g. trap reset or backtrack) and a deeper
            # frontier is already reachable via known safe edges, rush straight back to it!
            if target_node.depth > cur_node.depth and path:
                return path[0]

        local_act = self.select_local_frontier_action(current_key)
        if local_act is not None:
            return local_act

        if plan is not None:
            target_key, path = plan
            if path:
                return path[0]
            return self.select_local_frontier_action(target_key)

        # Last-resort non-trap action if every state is fully explored
        for a in range(self.num_actions):
            if a not in self.global_trap_actions:
                return a
        return 0

    def solve_interactive_env(
        self,
        env: Any,
        *,
        max_steps: Optional[int] = None,
    ) -> FrontierSolveResult:
        """
        Explores and solves a black-box interactive environment implementing
        ``.reset()`` / ``.step(action_id)`` under tight step budgets.
        """
        obs = env.reset()
        budget = int(
            max_steps
            if max_steps is not None
            else getattr(env, "step_budget", obs.get("steps_remaining", 64) if isinstance(obs, dict) else 64)
        )
        cur_key = self.reset_episode(obs)

        steps_taken = 0
        while not _obs_done(obs) and not _obs_goal_reached(obs) and steps_taken < budget:
            rem = (
                int(obs.get("steps_remaining", budget - steps_taken))
                if isinstance(obs, dict)
                else (budget - steps_taken)
            )
            if rem <= 0:
                break
            self._steps_remaining = rem
            action = self.plan_next_action(cur_key)
            if action is None:
                break
            next_obs = env.step(int(action))
            steps_taken += 1
            cur_key, _ = self.record_transition(cur_key, int(action), next_obs)
            obs = next_obs
            if _obs_goal_reached(obs):
                break

        goal_ok = _obs_goal_reached(obs) or bool(getattr(env, "goal_reached", False))
        history = list(getattr(env, "action_history", self._episode_actions))
        confidence = 0.98 if goal_ok else round(
            min(0.45, 0.1 + 0.08 * max((n.depth for n in self.nodes.values()), default=0)),
            4,
        )
        return FrontierSolveResult(
            goal_reached=goal_ok,
            action_history=history,
            steps_used=int(getattr(env, "total_steps_used", steps_taken)),
            step_budget=budget,
            states_discovered=len(self.nodes),
            latent_splits=self.latent_splits,
            traps_blocked=sorted(self.global_trap_actions),
            noops_detected=self.noops_detected,
            confidence=confidence,
        )

    @classmethod
    def solve_env(
        cls,
        env: Any,
        *,
        max_steps: Optional[int] = None,
        curiosity_tiebreak_mode: str = "default",
    ) -> FrontierSolveResult:
        num_actions = int(getattr(env, "num_actions", 6))
        graph = cls(num_actions=num_actions, curiosity_tiebreak_mode=curiosity_tiebreak_mode)
        return graph.solve_interactive_env(env, max_steps=max_steps)

    @classmethod
    def as_env_solver(
        cls,
        response_cls: Optional[Callable[..., Any]] = None,
        *,
        curiosity_tiebreak_mode: str = "default",
    ) -> Callable[[Any, Any], Any]:
        """
        Returns a clean hook compatible with ``ArmstrongGauntletSolver(env_solver=...)``.
        Pass ``response_cls=SolverResponse`` for calibrated confidence and tool metadata.
        """

        def _hook(task: Any, env: Any) -> Any:
            num_actions = int(getattr(env, "num_actions", task.payload.get("num_actions", 6)))
            graph = cls(num_actions=num_actions, curiosity_tiebreak_mode=curiosity_tiebreak_mode)
            result = graph.solve_interactive_env(env)
            if response_cls is not None:
                return response_cls(
                    answer=result.action_history,
                    action_history=result.action_history,
                    confidence=result.confidence,
                    used_tools=["frontier_graph_moore_bfs"],
                    ghost_delegated=True,
                    metadata={
                        "states_discovered": result.states_discovered,
                        "latent_splits": result.latent_splits,
                        "traps_blocked": result.traps_blocked,
                        "noops_detected": result.noops_detected,
                    },
                )
            return ActionTrajectory(
                result.action_history,
                goal_reached=result.goal_reached,
                confidence=result.confidence,
                stats={
                    "states_discovered": result.states_discovered,
                    "latent_splits": result.latent_splits,
                    "traps_blocked": result.traps_blocked,
                },
            )

        return _hook


def solve_interactive_env(env: Any, *, max_steps: Optional[int] = None) -> FrontierSolveResult:
    """Module-level convenience hook delegating to ``FrontierGraph.solve_env(env)``."""
    return FrontierGraph.solve_env(env, max_steps=max_steps)
