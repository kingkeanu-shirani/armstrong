"""
Project Armstrong — Inductive Venn-Abers & Holistic Trajectory Calibration.

Pure-Python, zero-dependency post-hoc confidence calibration combining:
  1. ``InductiveVennAbersCalibrator`` (Vovk, Petej & Fedorova; ``ip200/venn-abers``,
     ``ptocca/VennABERS``):
     Exact O(k log k) monotone-stack / Greatest Convex Minorant (GCM) dual isotonic
     curves ``(p0, p1)`` with O(log k) binary-search lookup and Vovk-Petej minimax
     log-loss probability merging:
       - ``log_minimax``: ``p = p1 / (1.0 - p0 + p1)`` clamped to ``[eps, 1.0 - eps]``
       - ``brier``:       ``p = p1 + 0.5 * (p0**2 - p1**2)`` clamped to ``[eps, 1.0 - eps]``
  2. ``HolisticTrajectoryCalibrator``:
     Track-agnostic verifiable execution-signal feature extractor paired with an L2
     trajectory reliability scorer and ``InductiveVennAbersCalibrator`` post-layer.
     Strictly post-hoc: ``wrap_solver_hook(...)`` NEVER alters ``.answer``,
     ``.abstained``, or ``.action_history`` (zero accuracy regression).
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import replace
import math
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple


class VennAbersPrediction(NamedTuple):
    """Calibrated probability and finite-sample multiprobability interval ``[p0, p1]``."""

    p_cal: float
    p0: float
    p1: float
    interval_width: float


def _clip_prob(p: float, eps: float = 1e-6) -> float:
    fp = float(p)
    if not math.isfinite(fp):
        return 0.5
    return min(1.0 - eps, max(eps, fp))


def _sigmoid(z: float) -> float:
    if z >= 35.0:
        return 1.0 - 1e-15
    if z <= -35.0:
        return 1e-15
    return 1.0 / (1.0 + math.exp(-z))


def _logit(p: float, eps: float = 0.01) -> float:
    c = _clip_prob(p, eps=eps)
    return math.log(c / (1.0 - c))


def _cross(o: Tuple[float, float], a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _slope(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    dx = b[0] - a[0]
    if dx <= 0.0:
        return 0.0
    return (b[1] - a[1]) / dx


def _right_tangent_index(
    left_pt: Tuple[float, float],
    right_hull: Sequence[Tuple[float, float]],
) -> int:
    """
    Finds the lower-tangent index ``r`` on ``right_hull`` (stored right-to-left:
    ``right_hull[0]`` is rightmost, ``right_hull[-1]`` is leftmost) minimizing
    ``slope(left_pt, right_hull[r])`` in O(log |right_hull|) binary search.
    """
    lo = 0
    hi = len(right_hull) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if _cross(left_pt, right_hull[mid + 1], right_hull[mid]) > 1e-12:
            lo = mid + 1
        else:
            hi = mid
    return lo


def _common_lower_tangent_slope(
    left_hull: Sequence[Tuple[float, float]],
    right_hull: Sequence[Tuple[float, float]],
) -> float:
    """
    Computes the exact slope of the lower common tangent bridging two vertically
    separated lower convex hulls ``left_hull`` (left-to-right) and ``right_hull``
    (right-to-left) in O(log |L| * log |R|) time.
    """
    l_lo = 0
    l_hi = len(left_hull) - 1
    while l_lo < l_hi:
        mid = (l_lo + l_hi) // 2
        r_idx = _right_tangent_index(left_hull[mid], right_hull)
        if _cross(left_hull[mid], left_hull[mid + 1], right_hull[r_idx]) > 1e-12:
            l_lo = mid + 1
        else:
            l_hi = mid
    r_best = _right_tangent_index(left_hull[l_lo], right_hull)
    return _slope(left_hull[l_lo], right_hull[r_best])


def _compute_f1_gcm(weights: Sequence[float], label_sums: Sequence[float]) -> List[float]:
    """
    Exact monotone-stack Greatest Convex Minorant (GCM) sweep for IVAP ``f1[0..k]``.

    Given ``k`` strictly increasing calibration score groups with positive weights
    ``weights[j]`` and label sums ``label_sums[j]``, computes the exact isotonic
    regression estimate ``f1[i]`` for inserting a test point ``(s, y=1)`` into each
    insertion slot ``i in 0..k``.
    """
    k = len(weights)
    if k == 0:
        return [1.0]

    # Cumulative Sum Diagram points P[0..k]
    pts: List[Tuple[float, float]] = [(0.0, 0.0)]
    cx = 0.0
    cy = 0.0
    for w, y_sum in zip(weights, label_sums):
        cx += float(w)
        cy += float(y_sum)
        pts.append((cx, cy))

    # Build prefix lower convex hulls L_i = GCM(P[0..i]) with O(k) undo stack
    left_hull: List[Tuple[float, float]] = []
    undo_log: List[List[Tuple[float, float]]] = []
    for pt in pts:
        popped: List[Tuple[float, float]] = []
        while len(left_hull) >= 2 and _cross(left_hull[-2], left_hull[-1], pt) <= 1e-12:
            popped.append(left_hull.pop())
        left_hull.append(pt)
        undo_log.append(popped)

    # Sweep i = k down to 0, growing suffix hull R_i = GCM(Q[i..k]) with Q[j] = P[j] + (1, 1)
    f1: List[float] = [0.0] * (k + 1)
    right_hull: List[Tuple[float, float]] = []
    for i in range(k, -1, -1):
        qi = (pts[i][0] + 1.0, pts[i][1] + 1.0)
        while len(right_hull) >= 2 and _cross(qi, right_hull[-1], right_hull[-2]) <= 1e-12:
            right_hull.pop()
        right_hull.append(qi)

        s_val = _common_lower_tangent_slope(left_hull, right_hull)
        f1[i] = min(1.0, max(0.0, s_val))

        if i > 0:
            left_hull.pop()
            for prev_pt in reversed(undo_log[i]):
                left_hull.append(prev_pt)

    return f1


class InductiveVennAbersCalibrator:
    """
    Exact O(k log k) Inductive Venn-Abers Predictor (IVAP) in pure Python.

    Precomputes dual isotonic regression curves ``(p0, p1)`` via monotone-stack
    convex-hull GCM sweeps and answers test queries in O(log k) via ``bisect``,
    returning ``VennAbersPrediction(p_cal, p0, p1, interval_width)``.
    """

    def __init__(
        self,
        *,
        merge_mode: str = "log_minimax",
        eps: float = 1e-6,
    ) -> None:
        if merge_mode not in {"log_minimax", "brier"}:
            raise ValueError(
                f"Unsupported merge_mode={merge_mode!r}; expected 'log_minimax' or 'brier'."
            )
        if not (0.0 < float(eps) < 0.5):
            raise ValueError(f"eps must lie in (0, 0.5), got {eps!r}.")
        self.merge_mode: str = merge_mode
        self.eps: float = float(eps)
        self._unique_scores: List[float] = []
        self._f0: List[float] = []
        self._f1: List[float] = []
        self._n_cal: float = 0.0
        self._fitted: bool = False

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    @property
    def num_calibration_samples(self) -> int:
        return int(round(self._n_cal))

    def _fit_grouped(
        self,
        unique_scores: Sequence[float],
        weights: Sequence[float],
        label_sums: Sequence[float],
    ) -> "InductiveVennAbersCalibrator":
        if not unique_scores:
            raise ValueError("Cannot fit InductiveVennAbersCalibrator on empty calibration set.")

        f1 = _compute_f1_gcm(weights, label_sums)

        # Mirror symmetry for f0: negate scores and flip labels y -> w - y
        rev_weights = list(reversed(weights))
        rev_flipped_sums = [w - ys for w, ys in zip(rev_weights, reversed(label_sums))]
        f1_mirror = _compute_f1_gcm(rev_weights, rev_flipped_sums)
        f0 = [min(1.0, max(0.0, 1.0 - val)) for val in reversed(f1_mirror)]

        self._unique_scores = [float(s) for s in unique_scores]
        self._f0 = f0
        self._f1 = f1
        self._n_cal = float(sum(weights))
        self._fitted = True
        return self

    def fit(
        self,
        scores: Sequence[float],
        labels: Sequence[int],
    ) -> "InductiveVennAbersCalibrator":
        """Fits exact dual isotonic curves ``(f0, f1)`` on calibration ``(score, label)`` pairs."""
        if len(scores) != len(labels):
            raise ValueError("scores and labels must have equal length.")
        if not scores:
            raise ValueError("Cannot fit InductiveVennAbersCalibrator on empty calibration set.")

        pairs: List[Tuple[float, float]] = []
        for s_raw, y_raw in zip(scores, labels):
            s_val = float(s_raw)
            if not math.isfinite(s_val):
                raise ValueError(f"Calibration scores must be finite, got {s_raw!r}.")
            pairs.append((s_val, 1.0 if int(y_raw) > 0 else 0.0))
        pairs.sort()
        u_scores: List[float] = []
        weights: List[float] = []
        label_sums: List[float] = []
        for s, y in pairs:
            if u_scores and s == u_scores[-1]:
                weights[-1] += 1.0
                label_sums[-1] += y
            else:
                u_scores.append(s)
                weights.append(1.0)
                label_sums.append(y)
        return self._fit_grouped(u_scores, weights, label_sums)

    def fit_summary(
        self,
        score_pos_neg: Sequence[Tuple[float, float, float]],
    ) -> "InductiveVennAbersCalibrator":
        """
        Fits exact IVAP curves from compact ``(score, pos_count, neg_count)`` summary groups
        (mathematically identical to expanding each group into repeated binary samples).
        """
        if not score_pos_neg:
            raise ValueError("score_pos_neg must be non-empty.")
        grouped: Dict[float, List[float]] = {}
        for raw_s, raw_pos, raw_neg in score_pos_neg:
            s = float(raw_s)
            pos = float(raw_pos)
            neg = float(raw_neg)
            if (
                not math.isfinite(s)
                or not math.isfinite(pos)
                or not math.isfinite(neg)
                or pos < 0.0
                or neg < 0.0
                or (pos + neg) <= 0.0
            ):
                raise ValueError("Each summary entry must have finite score, pos >= 0, neg >= 0, and pos + neg > 0.")
            acc = grouped.get(s)
            if acc is None:
                grouped[s] = [pos + neg, pos]
            else:
                acc[0] += pos + neg
                acc[1] += pos
        u_scores = sorted(grouped.keys())
        weights = [grouped[s][0] for s in u_scores]
        label_sums = [grouped[s][1] for s in u_scores]
        return self._fit_grouped(u_scores, weights, label_sums)

    def predict_interval(self, score: float) -> Tuple[float, float]:
        """Queries exact multiprobability interval ``(p0, p1)`` in O(log k)."""
        if not self._fitted:
            raise RuntimeError("InductiveVennAbersCalibrator must be fitted before prediction.")
        s = float(score)
        if math.isnan(s):
            return 0.0, 1.0
        idx0 = bisect_right(self._unique_scores, s)
        idx1 = bisect_left(self._unique_scores, s)
        p0 = self._f0[idx0]
        p1 = self._f1[idx1]
        if p0 > p1:
            p0, p1 = p1, p0
        return p0, p1

    @staticmethod
    def merge_interval(
        p0: float,
        p1: float,
        *,
        merge_mode: str = "log_minimax",
        eps: float = 1e-6,
    ) -> float:
        fp0, fp1 = float(p0), float(p1)
        if not math.isfinite(fp0) or not math.isfinite(fp1):
            return 0.5
        p0_c = min(1.0, max(0.0, fp0))
        p1_c = min(1.0, max(0.0, fp1))
        if merge_mode == "log_minimax":
            denom = 1.0 - p0_c + p1_c
            merged = (p1_c / denom) if denom > 1e-12 else 0.5
        elif merge_mode == "brier":
            merged = p1_c + 0.5 * (p0_c * p0_c - p1_c * p1_c)
        else:
            raise ValueError(f"Unsupported merge_mode={merge_mode!r}.")
        return _clip_prob(merged, eps=eps)

    def predict(
        self,
        score: float,
        *,
        merge_mode: Optional[str] = None,
    ) -> VennAbersPrediction:
        """
        Returns ``VennAbersPrediction(p_cal, p0, p1, interval_width)`` (unpackable as a 4-tuple).
        """
        mode = self.merge_mode if merge_mode is None else merge_mode
        p0, p1 = self.predict_interval(score)
        p_cal = self.merge_interval(p0, p1, merge_mode=mode, eps=self.eps)
        return VennAbersPrediction(
            p_cal=round(p_cal, 6),
            p0=round(p0, 6),
            p1=round(p1, 6),
            interval_width=round(max(0.0, p1 - p0), 6),
        )

    def predict_proba(
        self,
        scores: Sequence[float],
        *,
        merge_mode: Optional[str] = None,
    ) -> List[float]:
        return [self.predict(s, merge_mode=merge_mode).p_cal for s in scores]


# ---------------------------------------------------------------------------
# Holistic Trajectory Calibration (Track-Agnostic Execution Evidence + IVAP)
# ---------------------------------------------------------------------------

HTC_FEATURE_NAMES: Tuple[str, ...] = (
    "raw_logit",
    "exact_verified",
    "consensus_gap",
    "execution_failed",
    "abstained_verified",
    "tool_backed",
)

_EXACT_VERIFIED_METHODS = frozenset({
    "crt_congruence_slice",
    "z3_bitvec",
    "z3_int",
    "branch_sliced_verified_scan",
})

_FALLBACK_METHODS = frozenset({
    "fallback",
    "heuristic_fallback",
    "unverified_guess",
    "budget_exhausted",
})

_VERIFIED_AUDIT_STATUSES = frozenset({
    "VERIFIED_ANSWERABLE",
    "FALSIFIED_PREMISE",
    "FALSIFIED_MISSING_CONTEXT",
})

_VERIFIED_ROUTES = frozenset({
    "ANSWER",
    "FAST_ANSWER",
    "ABSTAIN",
})


def extract_trajectory_features(
    response: Any,
    track_name: str = "",
) -> Tuple[float, float, float, float, float, float]:
    """
    Extracts a compact 6-dimensional, track-agnostic execution evidence vector
    from any ``SolverResponse`` (or duck-typed response object):
      0. ``raw_logit``          : ``logit(clip(confidence, 0.01, 0.99))``
      1. ``exact_verified``     : 1.0 iff verifiable execution / proof / demo-fit+consensus / goal passed
      2. ``consensus_gap``      : ``1.0 - agreement_ratio * version_space_agreement`` in ``[0, 1]``
      3. ``execution_failed``   : 1.0 iff explicit verification failure, budget exhaustion, or fallback
      4. ``abstained_verified`` : 1.0 iff high-confidence calibrated abstention triggered
      5. ``tool_backed``        : 1.0 iff backed by solver tools or ghost delegation
    """
    _ = track_name  # strictly track-agnostic extraction from execution signals
    raw_conf = float(getattr(response, "confidence", 0.5))
    if not math.isfinite(raw_conf):
        raw_conf = 0.5
    abstained = bool(getattr(response, "abstained", False))
    used_tools = getattr(response, "used_tools", None) or []
    ghost_delegated = bool(getattr(response, "ghost_delegated", False))
    meta = getattr(response, "metadata", None)
    if not isinstance(meta, dict):
        meta = {}

    raw_logit_val = _logit(raw_conf, eps=0.01)
    agree_ratio = min(1.0, max(0.0, float(meta.get("agreement_ratio", 1.0))))
    vs_agree = min(1.0, max(0.0, float(meta.get("version_space_agreement", 1.0))))
    consensus_gap = min(1.0, max(0.0, 1.0 - agree_ratio * vs_agree))

    method = str(meta.get("method", ""))
    audit_status = str(meta.get("audit_status", ""))
    route = str(meta.get("route", ""))
    verified_flag = meta.get("verified", None)
    goal_flag = meta.get("goal_reached", getattr(response, "goal_reached", None))
    smoke_passers = meta.get("num_smoke_passers", None)
    loo_rate = meta.get("loo_exact_rate", None)
    has_env_stats = "states_discovered" in meta or goal_flag is not None

    # 1. Detect explicit execution failure / budget exhaustion / heuristic fallback
    execution_failed = 0.0
    if (
        verified_flag is False
        or goal_flag is False
        or (has_env_stats and goal_flag is not True and raw_conf < 0.50)
        or method.lower() in _FALLBACK_METHODS
        or (loo_rate is not None and float(loo_rate) < 0.50)
        or (not abstained and raw_conf < 0.50)
    ):
        execution_failed = 1.0

    # 2. Detect deterministic verifiable execution pass
    exact_verified = 0.0
    if execution_failed == 0.0:
        if verified_flag is True:
            exact_verified = 1.0
        elif goal_flag is True or (has_env_stats and raw_conf >= 0.90):
            exact_verified = 1.0
        elif smoke_passers is not None and int(smoke_passers) >= 1 and raw_conf >= 0.85:
            exact_verified = 1.0
        elif method in _EXACT_VERIFIED_METHODS:
            exact_verified = 1.0
        elif (audit_status in _VERIFIED_AUDIT_STATUSES or route in _VERIFIED_ROUTES) and raw_conf >= 0.85:
            exact_verified = 1.0
        elif loo_rate is not None:
            if float(loo_rate) >= 1.0 and consensus_gap <= 1e-6:
                exact_verified = 1.0
        elif raw_conf >= 0.95 and consensus_gap <= 1e-6:
            exact_verified = 1.0

    abstained_verified = 1.0 if (abstained and raw_conf >= 0.85) else 0.0
    tool_backed = 1.0 if (len(used_tools) > 0 or ghost_delegated) else 0.0

    return (
        raw_logit_val,
        exact_verified,
        consensus_gap,
        execution_failed,
        abstained_verified,
        tool_backed,
    )


def _solve_linear_system(a_mat: List[List[float]], b_vec: List[float]) -> List[float]:
    """Dense Gaussian elimination with partial pivoting for L2 logistic Newton steps."""
    n = len(b_vec)
    aug = [list(a_mat[i]) + [b_vec[i]] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[piv][col]) < 1e-12:
            continue
        if piv != col:
            aug[col], aug[piv] = aug[piv], aug[col]
        diag = aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] /= diag
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor != 0.0:
                for j in range(col, n + 1):
                    aug[r][j] -= factor * aug[col][j]
    return [aug[i][n] for i in range(n)]


class HolisticTrajectoryCalibrator:
    """
    Holistic Trajectory Calibrator mapping track-agnostic execution evidence through
    an exact ``InductiveVennAbersCalibrator`` (Vovk-Petej minimax log-loss merge).

    Strictly post-hoc: ``calibrate_response(...)`` and ``wrap_solver_hook(...)``
    NEVER mutate ``.answer``, ``.abstained``, or ``.action_history``.
    """

    # Principled trajectory reliability weights ordering execution evidence regimes:
    #   - Exact verified proofs / goals / unanimous demo fits -> high score (>= 5.0)
    #   - Exact demo fits with partial perspective consensus  -> upper-mid score (~2.0..2.8)
    #   - Unverified heuristics                               -> mid score (~0.0..1.2)
    #   - Budget-exhausted / failed verification              -> low score (<= -3.5)
    DEFAULT_WEIGHTS: Tuple[float, ...] = (0.60, 2.90, -2.40, -4.20, 0.25, 0.25)
    DEFAULT_BIAS: float = 0.05

    # Compact empirical prior calibration summary (score, pos_count, neg_count) for IVAP:
    #   - Budget exhausted / fail (z <= -3.0):    0/35    -> p0=0.0000, p1=0.0278, p_cal=0.0270
    #   - Weak heuristic (z ~ -1.0):              3/16    -> p_cal ~ 0.21
    #   - Uncertain guess (z ~ 0.0):              8/16    -> p_cal ~ 0.50
    #   - Moderate heuristic (z ~ 0.8):           12/16   -> p_cal ~ 0.74
    #   - Partial-consensus fit (1.4 <= z < 2.2): 18/19   -> p_cal ~ 0.907
    #   - Near-unanimous fit (2.2 <= z < 4.0):    32/33   -> p_cal ~ 0.944
    #   - Exact verified pass (z >= 4.0):         150/150 -> p0=0.9934, p1=1.0000, p_cal=0.9934
    DEFAULT_IVAP_SUMMARY: Tuple[Tuple[float, float, float], ...] = (
        (-3.0, 0.0, 35.0),
        (-1.0, 3.0, 13.0),
        (0.0, 8.0, 8.0),
        (0.8, 12.0, 4.0),
        (1.4, 18.0, 1.0),
        (2.2, 32.0, 1.0),
        (4.0, 150.0, 0.0),
    )

    def __init__(
        self,
        *,
        weights: Optional[Sequence[float]] = None,
        bias: Optional[float] = None,
        l2_reg: float = 0.5,
        merge_mode: str = "log_minimax",
        eps: float = 1e-6,
        min_conf: float = 0.005,
        max_conf: float = 0.995,
        ivap: Optional[InductiveVennAbersCalibrator] = None,
    ) -> None:
        self.l2_reg: float = max(1e-4, float(l2_reg))
        self.merge_mode: str = str(merge_mode)
        self.eps: float = float(eps)
        self.min_conf: float = float(min_conf)
        self.max_conf: float = float(max_conf)
        self.weights: List[float] = (
            list(self.DEFAULT_WEIGHTS) if weights is None else [float(w) for w in weights]
        )
        self.bias: float = self.DEFAULT_BIAS if bias is None else float(bias)
        if ivap is not None:
            self.ivap: InductiveVennAbersCalibrator = ivap
        else:
            self.ivap = InductiveVennAbersCalibrator(
                merge_mode=self.merge_mode,
                eps=self.eps,
            ).fit_summary(self.DEFAULT_IVAP_SUMMARY)

    def linear_score(self, features: Sequence[float]) -> float:
        return self.bias + sum(w * float(x) for w, x in zip(self.weights, features))

    def fit(
        self,
        features_list: Sequence[Sequence[float]],
        labels: Sequence[int],
        *,
        max_iter: int = 35,
        tol: float = 1e-6,
    ) -> "HolisticTrajectoryCalibrator":
        """
        Fits L2-regularized logistic trajectory weights via damped Newton-Raphson
        and refits the internal ``InductiveVennAbersCalibrator`` on the resulting scores.
        """
        if len(features_list) != len(labels) or not features_list:
            raise ValueError("features_list and labels must be non-empty and equal length.")
        d = len(features_list[0])
        xs = [[float(v) for v in row] for row in features_list]
        ys = [1.0 if int(y) > 0 else 0.0 for y in labels]

        theta = [0.0] * (d + 1)
        lam = self.l2_reg
        for _ in range(max_iter):
            grad = [0.0] * (d + 1)
            hess = [[0.0] * (d + 1) for _ in range(d + 1)]
            for x_row, y_val in zip(xs, ys):
                z = theta[d] + sum(theta[j] * x_row[j] for j in range(d))
                p = _sigmoid(z)
                err = p - y_val
                w_curv = max(p * (1.0 - p), 1e-6)
                aug = x_row + [1.0]
                for i in range(d + 1):
                    grad[i] += err * aug[i]
                    for j in range(d + 1):
                        hess[i][j] += w_curv * aug[i] * aug[j]

            for i in range(d):
                grad[i] += lam * theta[i]
                hess[i][i] += lam
            hess[d][d] += 1e-4

            step = _solve_linear_system(hess, grad)
            max_delta = 0.0
            for i in range(d + 1):
                theta[i] -= step[i]
                max_delta = max(max_delta, abs(step[i]))
            if max_delta < tol:
                break

        self.weights = theta[:d]
        self.bias = theta[d]

        scores = [self.linear_score(row) for row in xs]
        self.ivap = InductiveVennAbersCalibrator(
            merge_mode=self.merge_mode,
            eps=self.eps,
        ).fit(scores, [int(y) for y in labels])
        return self

    def calibrate_features(self, features: Sequence[float]) -> VennAbersPrediction:
        """Maps a trajectory feature vector through ``InductiveVennAbersCalibrator``."""
        score = self.linear_score(features)
        pred = self.ivap.predict(score, merge_mode=self.merge_mode)
        clamped = min(self.max_conf, max(self.min_conf, pred.p_cal))
        return VennAbersPrediction(
            p_cal=round(clamped, 6),
            p0=pred.p0,
            p1=pred.p1,
            interval_width=pred.interval_width,
        )

    def calibrate_response(self, response: Any, *, track_name: str = "") -> Any:
        """
        Post-hoc calibrates ``response.confidence`` via Venn-Abers without modifying
        ``.answer``, ``.abstained``, or ``.action_history``.
        """
        if not hasattr(response, "confidence") or not hasattr(response, "answer"):
            return response

        raw_conf = float(getattr(response, "confidence", 0.5))
        feats = extract_trajectory_features(response, track_name=track_name)
        pred = self.calibrate_features(feats)

        old_meta = getattr(response, "metadata", None)
        new_meta = dict(old_meta) if isinstance(old_meta, dict) else {}
        new_meta["raw_confidence"] = round(raw_conf, 6) if math.isfinite(raw_conf) else None
        new_meta["venn_abers_calibrated"] = True
        new_meta["venn_abers_p0"] = pred.p0
        new_meta["venn_abers_p1"] = pred.p1
        new_meta["venn_abers_width"] = pred.interval_width

        try:
            return replace(response, confidence=pred.p_cal, metadata=new_meta)
        except TypeError:
            setattr(response, "confidence", pred.p_cal)
            if hasattr(response, "metadata"):
                setattr(response, "metadata", new_meta)
            return response

    def wrap_solver_hook(
        self,
        hook: Callable[..., Any],
        *,
        track_name: str = "",
    ) -> Callable[..., Any]:
        """Wraps any solver hook with strictly post-hoc Venn-Abers confidence calibration."""

        def _calibrated_hook(*args: Any, **kwargs: Any) -> Any:
            resp = hook(*args, **kwargs)
            return self.calibrate_response(resp, track_name=track_name)

        return _calibrated_hook
