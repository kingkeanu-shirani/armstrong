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
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple


UNKNOWN: int = -1
BLOCKED_NOOP: str = "__NOOP__"
BLOCKED_TRAP: str = "__TRAP__"
BLOCKED_REGRESS: str = "__REGRESS__"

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

    def __init__(self, num_actions: int) -> None:
        if num_actions < 1:
            raise ValueError("num_actions must be >= 1.")
        self.num_actions = int(num_actions)
        self.nodes: Dict[str, FrontierNode] = {}
        self.start_key: Optional[str] = None
        self.start_obs_hash: Optional[str] = None

        # Global action diagnostics across discovered states
        self.global_trap_actions: Set[int] = set()
        self.action_noop_states: Dict[int, Set[str]] = {a: set() for a in range(self.num_actions)}
        self.action_progress_count: Dict[int, int] = {a: 0 for a in range(self.num_actions)}
        self.action_regress_count: Dict[int, int] = {a: 0 for a in range(self.num_actions)}
        self.action_try_count: Dict[int, int] = {a: 0 for a in range(self.num_actions)}

        # Latent-state splitting ledger (maps obs_hash -> list of known distinguishing action tags)
        self.obs_to_latent_tags: Dict[str, List[str]] = {}
        self.latent_splits: int = 0
        self.noops_detected: int = 0

        # Active episode latent trajectory
        self._episode_actions: List[int] = []
        self._active_latent_tag: str = ""
        self._current_key: Optional[str] = None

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

    def reset_episode(self, initial_obs: Any) -> str:
        """Registers episode start observation and resets current latent trace."""
        obs_h = canonical_obs_hash(initial_obs)
        self._episode_actions = []
        self._active_latent_tag = ""
        node = self._ensure_node(obs_h, latent_tag="", depth=0, inventory_hint=_obs_inventory(initial_obs))
        if self.start_key is None:
            self.start_key = node.node_key
            self.start_obs_hash = obs_h
        self._current_key = node.node_key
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
            assert self.start_key is not None
            self._current_key = self.start_key
            return self.start_key, "trap"

        # 3. Classify dead self-loop (s' == s)
        if next_obs_h == src_node.obs_hash and not _obs_goal_reached(next_obs):
            self.noops_detected += 1
            self.action_noop_states[action_id].add(src_key)
            src_node.blocked_actions[action_id] = BLOCKED_NOOP
            src_node.transitions[action_id] = src_key
            self._current_key = src_key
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
            self._current_key = dst_node.node_key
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
            kind = "progress"
        elif dst_node.depth < src_node.depth:
            src_node.blocked_actions[action_id] = BLOCKED_REGRESS
            self.action_regress_count[action_id] = self.action_regress_count.get(action_id, 0) + 1
            kind = "regress"
        else:
            kind = "lateral"

        self._current_key = dst_node.node_key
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
    def _action_curiosity_key(self, action_id: int, last_action: Optional[int] = None) -> Tuple[int, int, int, int, int]:
        """
        Ranks unexplored actions at a frontier node (higher tuple = higher priority):
          1. Push confirmed global no-ops (self-looped in >=2 states with 0 active transitions)
             to the very back (Tycho ``joint_noop`` pruning).
          2. Deprioritize actions already known to cause costly backtracks/regressions.
          3. Maximize epistemic curiosity: prefer completely untried actions (``try_count == 0``)
             and fewer self-loops (``-noop_cnt``).
          4. Among actions with equal self-loop history, prefer proven-active non-repeating
             actions before repeating the immediately preceding entry action.
        """
        noop_cnt = len(self.action_noop_states.get(action_id, set()))
        prog_hits = self.action_progress_count.get(action_id, 0)
        reg_hits = self.action_regress_count.get(action_id, 0)
        active_hits = prog_hits + reg_hits
        is_untried = 1 if self.action_try_count.get(action_id, 0) == 0 else 0
        suspected_global_noop = 1 if (noop_cnt >= 2 and active_hits == 0) else 0
        known_backtrack = 1 if (reg_hits > 0 and prog_hits == 0) else 0
        is_repeat_entry = 1 if (last_action is not None and action_id == last_action) else 0
        return (
            -suspected_global_noop,
            -known_backtrack,
            -noop_cnt,
            is_untried + (1 if prog_hits > 0 and not is_repeat_entry else 0),
            -is_repeat_entry,
        )
    # EVOLVE-BLOCK-END

    def select_local_frontier_action(self, node_key: str) -> Optional[int]:
        """Selects the highest-curiosity ``UNKNOWN`` action at ``node_key``, or ``None``."""
        unknowns = self.unknown_actions(node_key)
        if not unknowns:
            return None
        last_act = self._episode_actions[-1] if self._episode_actions else None
        return max(
            unknowns,
            key=lambda a: (self._action_curiosity_key(a, last_action=last_act), -self.action_try_count.get(a, 0), -a),
        )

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
        candidates: List[Tuple[int, int, int, str, List[int]]] = []

        while q:
            cur_key, path = q.popleft()
            unk = self.unknown_actions(cur_key)
            if unk:
                cur_node = self.nodes[cur_key]
                # Prefer highest-depth frontier first (deepest progress), then shortest path, then most unknowns
                candidates.append((-cur_node.depth, len(path), -len(unk), cur_key, path))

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
        candidates.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
        _, _, _, best_key, best_path = candidates[0]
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
            if isinstance(obs, dict) and obs.get("steps_remaining", 1) <= 0:
                break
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
    def solve_env(cls, env: Any, *, max_steps: Optional[int] = None) -> FrontierSolveResult:
        num_actions = int(getattr(env, "num_actions", 6))
        graph = cls(num_actions=num_actions)
        return graph.solve_interactive_env(env, max_steps=max_steps)

    @classmethod
    def as_env_solver(
        cls,
        response_cls: Optional[Callable[..., Any]] = None,
    ) -> Callable[[Any, Any], Any]:
        """
        Returns a clean hook compatible with ``ArmstrongGauntletSolver(env_solver=...)``.
        Pass ``response_cls=SolverResponse`` for calibrated confidence and tool metadata.
        """

        def _hook(task: Any, env: Any) -> Any:
            num_actions = int(getattr(env, "num_actions", task.payload.get("num_actions", 6)))
            graph = cls(num_actions=num_actions)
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
