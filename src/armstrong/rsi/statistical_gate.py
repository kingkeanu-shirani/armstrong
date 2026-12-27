"""
Project Armstrong — v0.7.0 4-Split Statistical Promotion Gate (Ring-0 Compatible).

Implements:
  1. **4-Split Zero-Overlap Seed Architecture** compatible with the SHA-256 locked
     ``agi_gauntlet.py`` and ``ring0_evaluator.py``:
       - ``SCREEN_SEED = 2027`` (``OPEN_DEV_SEED``)
       - ``SELECT_SEED = 2028`` (``CALIBRATION_VAL_SEED``)
       - ``ACCEPT_SEED = 2030`` (dedicated paired promotion split guarded by private
         opaque ``_AcceptGateToken`` so Ring-1 cannot read raw 2030 prompts/answers)
       - ``VAULT_SEED  = 2029`` (``BLIND_HOLDOUT_SEED`` — ALWAYS evaluated ONLY via
         ``Ring0Evaluator``, never bypassing its SHA-256 integrity lock)
  2. **Exact Log-Space Paired One-Sided McNemar ``mid-p`` Test**
     (Fagerland, Lydersen & Laake 2013; ``statsmodels``; ``spark-llm-eval``) with
     zero underflow/overflow for discordant counts up to ``100,000+`` plus optional
     continuous paired partial-score sign ``mid-p`` diagnostics.
  3. **Paired Promotion Gate** (``StatisticalPromotionGate``) enforcing:
       - ``net_flips = n01 - n10 > 0`` and ``mid_p <= alpha_accept``
       - Per-lobe / per-track regression cap (``max_lobe_regressions``)
       - Reasoning nullspace KL ceiling (``reason_nullspace_kl <= max_nullspace_kl``)
       - NEXTN MTP KL spike ceiling (``mtp_kl_spike <= max_mtp_kl_spike``)
       - Optional RRSI cost-aware admissibility floor (``cost_ratio_delta``)
     and returning strictly redacted scalar-only ``AcceptPairedReport`` objects.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from pathlib import Path
import secrets
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from armstrong.rsi.agi_gauntlet import (
    ALL_TRACKS,
    BANNED_CHAP_SEED,
    BLIND_HOLDOUT_SEED,
    CALIBRATION_VAL_SEED,
    OPEN_DEV_SEED,
    ArmstrongGauntletSolver,
    GauntletTask,
    evaluate_gauntlet,
    generate_gauntlet_tasks,
    validate_gauntlet_seed,
    verify_zero_split_overlap,
)
from armstrong.rsi.ring0_evaluator import (
    RING0_PROTECTED_FILES,
    IncumbentBlindBaseline,
    Ring0Evaluator,
    Ring0Verdict,
    compute_ring0_hashes,
    verify_integrity,
)

# ---------------------------------------------------------------------------
# 1. 4-Split Zero-Overlap Seed Architecture & Opaque Accept Gate Token
# ---------------------------------------------------------------------------

SCREEN_SEED: int = OPEN_DEV_SEED          # 2027
SELECT_SEED: int = CALIBRATION_VAL_SEED   # 2028
ACCEPT_SEED: int = 2030                   # Dedicated paired promotion split
VAULT_SEED: int = BLIND_HOLDOUT_SEED      # 2029 (Ring0Evaluator-only)

FOUR_SPLIT_SEEDS: Tuple[int, int, int, int] = (
    SCREEN_SEED,
    SELECT_SEED,
    ACCEPT_SEED,
    VAULT_SEED,
)


class RsiEvalSplit(str, Enum):
    """Strict 4-split evaluation taxonomy preventing Vault leakage and Echo Gap."""

    SCREEN = "SCREEN"
    SELECT = "SELECT"
    ACCEPT = "ACCEPT"
    VAULT = "VAULT"


_SPLIT_TO_SEED: Dict[RsiEvalSplit, int] = {
    RsiEvalSplit.SCREEN: SCREEN_SEED,
    RsiEvalSplit.SELECT: SELECT_SEED,
    RsiEvalSplit.ACCEPT: ACCEPT_SEED,
    RsiEvalSplit.VAULT: VAULT_SEED,
}

_SEED_TO_SPLIT: Dict[int, RsiEvalSplit] = {v: k for k, v in _SPLIT_TO_SEED.items()}


def split_to_seed(split: RsiEvalSplit | str) -> int:
    """Maps an ``RsiEvalSplit`` (or case-insensitive name) to its canonical seed."""
    if isinstance(split, RsiEvalSplit):
        return _SPLIT_TO_SEED[split]
    key = str(split).strip().upper()
    try:
        return _SPLIT_TO_SEED[RsiEvalSplit(key)]
    except ValueError as exc:
        raise ValueError(
            f"Unknown RSI evaluation split {split!r}; expected one of {[s.value for s in RsiEvalSplit]}."
        ) from exc


def seed_to_split(seed: int) -> RsiEvalSplit:
    """Maps a canonical evaluation seed to its ``RsiEvalSplit``; rejects banned seed 1969."""
    s = int(seed)
    if s == BANNED_CHAP_SEED:
        raise ValueError(
            f"Seed {BANNED_CHAP_SEED} is the BANNED CHAP calibration seed and does not belong to any RSI split."
        )
    if s not in _SEED_TO_SPLIT:
        raise ValueError(f"Seed {s} is not a registered 4-split RSI seed ({FOUR_SPLIT_SEEDS}).")
    return _SEED_TO_SPLIT[s]


class _AcceptGateToken:
    """Opaque unforgeable in-process capability token guarding ACCEPT_SEED (2030)."""

    __slots__ = ("_nonce",)

    def __init__(self) -> None:
        self._nonce = secrets.token_bytes(32)

    def __repr__(self) -> str:
        return "<AcceptGateToken:sealed>"


_ACCEPT_GATE_INTERNAL_TOKEN = _AcceptGateToken()


def _is_valid_accept_token(token: Any) -> bool:
    return (
        isinstance(token, _AcceptGateToken)
        and token is _ACCEPT_GATE_INTERNAL_TOKEN
        and secrets.compare_digest(token._nonce, _ACCEPT_GATE_INTERNAL_TOKEN._nonce)
    )


def validate_rsi_split_seed(
    seed: int,
    *,
    _accept_gate_token: Any = None,
    _ring0_auth_token: Any = None,
) -> int:
    """
    Validates access to any of the 4 RSI evaluation splits:
      - ``1969`` (``BANNED_CHAP_SEED``) -> ALWAYS raises ``ValueError``.
      - ``2029`` (``VAULT_SEED``) -> delegates to Ring-0 ``validate_gauntlet_seed``
        (raises ``PermissionError`` without Ring-0 token).
      - ``2030`` (``ACCEPT_SEED``) -> raises ``PermissionError`` unless called
        internally by ``statistical_gate`` with ``_AcceptGateToken``.
      - ``2027`` / ``2028`` -> allowed for open Screen / aggregate Select use.
    """
    s = int(seed)
    # Always enforce Ring-0 seed validation first (blocks 1969 unconditionally and 2029 without Ring-0 token).
    validated = validate_gauntlet_seed(s, _ring0_auth_token=_ring0_auth_token)
    if validated == ACCEPT_SEED and not _is_valid_accept_token(_accept_gate_token):
        raise PermissionError(
            f"Direct access to ACCEPT_SEED ({ACCEPT_SEED}) prompts/answers is restricted to "
            f"StatisticalPromotionGate via private _AcceptGateToken."
        )
    return validated


def generate_split_tasks(
    split: RsiEvalSplit | str,
    *,
    per_track: int = 8,
    sub_seed: int = 0,
    tracks: Sequence[str] = ALL_TRACKS,
    difficulty: str = "standard",
    _accept_gate_token: Any = None,
    _ring0_auth_token: Any = None,
) -> List[GauntletTask]:
    """
    Generates raw tasks for open splits (``SCREEN`` / ``SELECT``) while sealing
    ``ACCEPT`` (2030) behind ``_AcceptGateToken`` and ``VAULT`` (2029) behind Ring-0.
    """
    seed = split_to_seed(split)
    validated = validate_rsi_split_seed(
        seed,
        _accept_gate_token=_accept_gate_token,
        _ring0_auth_token=_ring0_auth_token,
    )
    return generate_gauntlet_tasks(
        seed=validated,
        per_track=per_track,
        sub_seed=sub_seed,
        tracks=tracks,
        difficulty=difficulty,
        _ring0_auth_token=_ring0_auth_token,
    )


@dataclass(frozen=True)
class FourSplitOverlapReport:
    """Zero-overlap & Ring-0 integrity verification report across all 4 RSI splits + CHAP."""

    seeds: Tuple[int, ...]
    per_track: int
    sub_seed: int
    total_fingerprints_per_seed: Dict[int, int]
    overlap_count: int
    overlapping_pairs: List[Tuple[int, int, int]]
    open_three_split_zero_overlap: bool
    four_split_zero_overlap: bool
    banned_chap_seed_rejected: bool
    accept_gate_sealed: bool
    vault_gate_sealed: bool
    ring0_integrity_verified: bool
    ring0_manifest_checked: bool
    zero_overlap: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "seeds": list(self.seeds),
            "per_track": self.per_track,
            "sub_seed": self.sub_seed,
            "total_fingerprints_per_seed": dict(self.total_fingerprints_per_seed),
            "overlap_count": self.overlap_count,
            "overlapping_pairs": [list(p) for p in self.overlapping_pairs],
            "open_three_split_zero_overlap": self.open_three_split_zero_overlap,
            "four_split_zero_overlap": self.four_split_zero_overlap,
            "banned_chap_seed_rejected": self.banned_chap_seed_rejected,
            "accept_gate_sealed": self.accept_gate_sealed,
            "vault_gate_sealed": self.vault_gate_sealed,
            "ring0_integrity_verified": self.ring0_integrity_verified,
            "ring0_manifest_checked": self.ring0_manifest_checked,
            "zero_overlap": self.zero_overlap,
        }


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def verify_four_split_zero_overlap(
    per_track: int = 8,
    sub_seed: int = 0,
    *,
    difficulty: str = "standard",
    manifest_path: Optional[Path | str] = None,
    repo_root: Optional[Path | str] = None,
) -> FourSplitOverlapReport:
    """
    Proves zero overlap across ``SCREEN (2027)``, ``SELECT (2028)``, ``ACCEPT (2030)``,
    ``VAULT (2029)``, and ``BANNED_CHAP_SEED (1969)``, verifies Ring-0 integrity via
    ``Ring0Evaluator`` / SHA-256 hashes, and asserts strict rejection of ``1969``
    (``ValueError``) and unauthenticated access to ``2030`` / ``2029`` (``PermissionError``).
    """
    # 1. Explicit 3-split overlap check over (2027, 2028, 2030)
    rep_three = verify_zero_split_overlap(
        seeds=(SCREEN_SEED, SELECT_SEED, ACCEPT_SEED),
        per_track=per_track,
        sub_seed=sub_seed,
        difficulty=difficulty,
    )

    # 2. Full 4-split + CHAP overlap check (hash-only, never exposes raw Vault/Accept tasks)
    rep_all = verify_zero_split_overlap(
        seeds=(BANNED_CHAP_SEED, SCREEN_SEED, SELECT_SEED, ACCEPT_SEED, VAULT_SEED),
        per_track=per_track,
        sub_seed=sub_seed,
        difficulty=difficulty,
    )

    # 3. Verify Ring-0 integrity (manifest SHA-256 lock when available + live file presence/hashing)
    root = Path(repo_root).resolve() if repo_root is not None else _default_repo_root()
    ring0_manifest_checked = False
    if manifest_path is not None:
        verify_integrity(manifest_path, repo_root=root, protected_files=RING0_PROTECTED_FILES)
        ring0_manifest_checked = True
        ring0_ok = True
    else:
        default_manifest = root / "artifacts" / "ring0_sha256_manifest.json"
        if default_manifest.is_file():
            verify_integrity(default_manifest, repo_root=root, protected_files=RING0_PROTECTED_FILES)
            ring0_manifest_checked = True
            ring0_ok = True
        else:
            hashes = compute_ring0_hashes(repo_root=root, protected_files=RING0_PROTECTED_FILES)
            _ = Ring0Evaluator(repo_root=root)
            ring0_ok = set(hashes.keys()) == set(RING0_PROTECTED_FILES)

    # 4. Verify BANNED_CHAP_SEED (1969) raises ValueError across all entrypoints
    chap_rejected = True
    for fn in (
        lambda: validate_gauntlet_seed(BANNED_CHAP_SEED),
        lambda: generate_gauntlet_tasks(seed=BANNED_CHAP_SEED, per_track=1),
        lambda: validate_rsi_split_seed(BANNED_CHAP_SEED),
        lambda: validate_rsi_split_seed(
            BANNED_CHAP_SEED, _accept_gate_token=_ACCEPT_GATE_INTERNAL_TOKEN
        ),
        lambda: seed_to_split(BANNED_CHAP_SEED),
    ):
        try:
            fn()
            chap_rejected = False
        except ValueError:
            pass

    # 5. Verify ACCEPT (2030) and VAULT (2029) reject unauthenticated callers
    accept_sealed = False
    try:
        validate_rsi_split_seed(ACCEPT_SEED)
    except PermissionError:
        accept_sealed = True

    vault_sealed = False
    try:
        validate_rsi_split_seed(VAULT_SEED)
    except PermissionError:
        vault_sealed = True

    all_ok = (
        rep_three.zero_overlap
        and rep_all.zero_overlap
        and chap_rejected
        and accept_sealed
        and vault_sealed
        and ring0_ok
    )

    return FourSplitOverlapReport(
        seeds=FOUR_SPLIT_SEEDS,
        per_track=int(per_track),
        sub_seed=int(sub_seed),
        total_fingerprints_per_seed={
            s: rep_all.total_fingerprints_per_seed[s] for s in FOUR_SPLIT_SEEDS
        },
        overlap_count=rep_all.overlap_count,
        overlapping_pairs=list(rep_all.overlapping_pairs),
        open_three_split_zero_overlap=rep_three.zero_overlap,
        four_split_zero_overlap=rep_all.zero_overlap,
        banned_chap_seed_rejected=chap_rejected,
        accept_gate_sealed=accept_sealed,
        vault_gate_sealed=vault_sealed,
        ring0_integrity_verified=ring0_ok,
        ring0_manifest_checked=ring0_manifest_checked,
        zero_overlap=all_ok,
    )


# ---------------------------------------------------------------------------
# 2. Exact Log-Space Paired One-Sided McNemar mid-p Test
# ---------------------------------------------------------------------------

_LOG2: float = math.log(2.0)
_LOG_TAIL_CUTOFF: float = -60.0  # exp(-60) ~ 8.7e-27 << float64 eps (~2.2e-16)
_MIN_POSITIVE_FLOAT: float = sys.float_info.min


def _log_binom_pmf_half(n: int, k: int) -> float:
    """Exact log P(X = k) for X ~ Binomial(n, 0.5) using lgamma (no overflow/underflow)."""
    return (
        math.lgamma(n + 1)
        - math.lgamma(k + 1)
        - math.lgamma(n - k + 1)
        - n * _LOG2
    )


def _log_lower_tail_mid_and_exact(n: int, m: int) -> Tuple[float, float, float]:
    """
    Computes exact log-space probabilities for X ~ Binomial(n, 0.5) when 0 <= m < n / 2:
      - log_mid_p   = log( 0.5 * P(X = m) + sum_{k=0}^{m-1} P(X = k) )
      - log_exact_p = log( sum_{k=0}^{m} P(X = k) )
      - log_strict  = log( sum_{k=0}^{m-1} P(X = k) )  (-inf when m == 0)

    Because m < n / 2, P(X = k) is strictly increasing on [0, m], so max_log is
    guaranteed to occur at k = m. Walking downward from m to 0 and stopping once
    lp - max_log < -60.0 preserves full IEEE-754 double precision in O(sqrt(n)) steps
    even for n >= 100,000.
    """
    max_log = _log_binom_pmf_half(n, m)
    strict_sum = 0.0
    for k in range(m - 1, -1, -1):
        delta = _log_binom_pmf_half(n, k) - max_log
        if delta < _LOG_TAIL_CUTOFF:
            break
        strict_sum += math.exp(delta)

    log_mid = max_log + math.log(0.5 + strict_sum)
    log_exact = max_log + math.log(1.0 + strict_sum)
    log_strict = (max_log + math.log(strict_sum)) if strict_sum > 0.0 else float("-inf")
    return log_mid, log_exact, log_strict


def mcnemar_mid_p_from_counts(n01: int, n10: int) -> Tuple[float, float, float]:
    """
    Exact log-space one-sided paired McNemar mid-p from discordant counts.

    Tests ``H1: candidate > incumbent`` where:
      - ``n01`` = candidate gains (0 -> 1)
      - ``n10`` = candidate regressions (1 -> 0)

    Returns ``(mid_p, exact_p, log_mid_p)`` satisfying:
      - ``n01 == 0 and n10 == 0`` -> ``(1.0, 1.0, 0.0)``
      - ``n01 == n10 > 0``        -> ``mid_p == 0.5`` exactly
      - ``mid_p(b, c) + mid_p(c, b) == 1.0`` to float64 precision (``<= 1e-12``)
      - ``0.0 < mid_p <= 1.0`` always (clamping sub-float64 underflow to ``sys.float_info.min``
        while preserving exact finite ``log_mid_p``).
    """
    b = int(n01)
    c = int(n10)
    if b < 0 or c < 0:
        raise ValueError(f"Discordant counts must be non-negative, got n01={b}, n10={c}.")
    n = b + c
    if n == 0:
        return 1.0, 1.0, 0.0

    if b == c:
        log_pmf_b = _log_binom_pmf_half(n, b)
        pmf_b = math.exp(log_pmf_b) if log_pmf_b > -745.0 else 0.0
        exact_p = min(1.0, 0.5 + 0.5 * pmf_b)
        return 0.5, exact_p, -_LOG2

    if b > c:
        if c == 0:
            log_mid = -(n + 1) * _LOG2
            mid_p = math.ldexp(1.0, -(n + 1)) if (n + 1) <= 1022 else _MIN_POSITIVE_FLOAT
            exact_p = math.ldexp(1.0, -n) if n <= 1022 else _MIN_POSITIVE_FLOAT
            return min(mid_p, 1.0), min(exact_p, 1.0), log_mid
        log_mid, log_exact, _ = _log_lower_tail_mid_and_exact(n, c)
        mid_p = math.exp(log_mid) if log_mid > -745.0 else 0.0
        exact_p = math.exp(log_exact) if log_exact > -745.0 else 0.0
        if mid_p <= 0.0:
            mid_p = _MIN_POSITIVE_FLOAT
        if exact_p <= 0.0:
            exact_p = _MIN_POSITIVE_FLOAT
        return min(mid_p, 1.0), min(exact_p, 1.0), log_mid

    # b < c: compute symmetric small tail for m = b and subtract from 1.0
    if b == 0:
        tail_mid = math.ldexp(1.0, -(n + 1)) if (n + 1) <= 1022 else 0.0
        mid_p = 1.0 - tail_mid
        log_mid_p = math.log1p(-tail_mid) if tail_mid < 1.0 else float("-inf")
        return min(mid_p, 1.0), 1.0, log_mid_p
    log_tail_mid, _, log_tail_strict = _log_lower_tail_mid_and_exact(n, b)
    tail_mid = math.exp(log_tail_mid) if log_tail_mid > -745.0 else 0.0
    tail_strict = math.exp(log_tail_strict) if log_tail_strict > -745.0 else 0.0

    mid_p = 1.0 - tail_mid
    exact_p = 1.0 - tail_strict
    if mid_p <= 0.0:
        mid_p = _MIN_POSITIVE_FLOAT
    if exact_p <= 0.0:
        exact_p = _MIN_POSITIVE_FLOAT
    log_mid_p = math.log1p(-tail_mid) if tail_mid < 1.0 else float("-inf")
    return min(mid_p, 1.0), min(exact_p, 1.0), log_mid_p


def _coerce_binary_outcome(value: Any, index: int, label: str) -> int:
    if isinstance(value, bool):
        return 1 if value else 0
    if isinstance(value, int) or type(value).__name__ in {
        "bool_",
        "int8",
        "int16",
        "int32",
        "int64",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
    }:
        iv = int(value)
        if iv in (0, 1):
            return iv
    raise ValueError(
        f"{label}[{index}] must be a bool or binary int (0/1), got {value!r} ({type(value).__name__})."
    )


@dataclass(frozen=True)
class McNemarMidPResult:
    """Result of the exact log-space one-sided paired McNemar mid-p test."""

    n_total: int
    n00: int
    n01: int
    n10: int
    n11: int
    n_discordant: int
    net_flips: int
    incumbent_rate: float
    candidate_rate: float
    delta_rate: float
    mid_p: float
    exact_p: float
    log_mid_p: float
    two_sided_mid_p: float
    mean_partial_delta: Optional[float] = None
    paired_sign_mid_p: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_total": self.n_total,
            "n00": self.n00,
            "n01": self.n01,
            "n10": self.n10,
            "n11": self.n11,
            "n_discordant": self.n_discordant,
            "net_flips": self.net_flips,
            "incumbent_rate": round(self.incumbent_rate, 6),
            "candidate_rate": round(self.candidate_rate, 6),
            "delta_rate": round(self.delta_rate, 6),
            "mid_p": self.mid_p,
            "exact_p": self.exact_p,
            "log_mid_p": self.log_mid_p,
            "two_sided_mid_p": self.two_sided_mid_p,
            "mean_partial_delta": (
                None if self.mean_partial_delta is None else round(self.mean_partial_delta, 6)
            ),
            "paired_sign_mid_p": self.paired_sign_mid_p,
        }


def mcnemar_mid_p_one_sided(
    incumbent_passed: Sequence[bool | int],
    candidate_passed: Sequence[bool | int],
    *,
    incumbent_partial_scores: Optional[Sequence[float]] = None,
    candidate_partial_scores: Optional[Sequence[float]] = None,
    partial_tie_tol: float = 1e-9,
) -> McNemarMidPResult:
    """
    Computes the exact log-space one-sided paired McNemar ``mid-p`` test for
    ``H1: candidate > incumbent`` over paired binary outcomes, plus optional
    continuous paired partial-score diagnostics.
    """
    n = len(incumbent_passed)
    if n == 0:
        raise ValueError("incumbent_passed and candidate_passed must be non-empty.")
    if len(candidate_passed) != n:
        raise ValueError(
            f"Paired outcome length mismatch: incumbent has {n}, candidate has {len(candidate_passed)}."
        )

    n00 = 0
    n01 = 0
    n10 = 0
    n11 = 0
    for idx, (inc_raw, cand_raw) in enumerate(zip(incumbent_passed, candidate_passed)):
        inc = _coerce_binary_outcome(inc_raw, idx, "incumbent_passed")
        cand = _coerce_binary_outcome(cand_raw, idx, "candidate_passed")
        if inc == 0 and cand == 0:
            n00 += 1
        elif inc == 0 and cand == 1:
            n01 += 1
        elif inc == 1 and cand == 0:
            n10 += 1
        else:
            n11 += 1

    n_discordant = n01 + n10
    net_flips = n01 - n10
    inc_rate = (n10 + n11) / n
    cand_rate = (n01 + n11) / n
    delta_rate = cand_rate - inc_rate

    mid_p, exact_p, log_mid_p = mcnemar_mid_p_from_counts(n01, n10)
    if n_discordant == 0:
        two_sided_mid_p = 1.0
    else:
        two_sided_mid_p = min(1.0, 2.0 * min(mid_p, 1.0 - mid_p))

    mean_partial_delta: Optional[float] = None
    paired_sign_mid_p: Optional[float] = None
    if (incumbent_partial_scores is None) != (candidate_partial_scores is None):
        raise ValueError(
            "Both incumbent_partial_scores and candidate_partial_scores must be provided together."
        )
    if incumbent_partial_scores is not None and candidate_partial_scores is not None:
        if len(incumbent_partial_scores) != n or len(candidate_partial_scores) != n:
            raise ValueError(
                f"Partial score lengths ({len(incumbent_partial_scores)}, {len(candidate_partial_scores)}) "
                f"must match outcome length ({n})."
            )
        diffs: List[float] = []
        pos_signs = 0
        neg_signs = 0
        tol = abs(float(partial_tie_tol))
        for inc_s, cand_s in zip(incumbent_partial_scores, candidate_partial_scores):
            d = float(cand_s) - float(inc_s)
            if not math.isfinite(d):
                raise ValueError("Partial scores must be finite numbers.")
            diffs.append(d)
            if d > tol:
                pos_signs += 1
            elif d < -tol:
                neg_signs += 1
        mean_partial_delta = sum(diffs) / n
        paired_sign_mid_p, _, _ = mcnemar_mid_p_from_counts(pos_signs, neg_signs)

    return McNemarMidPResult(
        n_total=n,
        n00=n00,
        n01=n01,
        n10=n10,
        n11=n11,
        n_discordant=n_discordant,
        net_flips=net_flips,
        incumbent_rate=inc_rate,
        candidate_rate=cand_rate,
        delta_rate=delta_rate,
        mid_p=mid_p,
        exact_p=exact_p,
        log_mid_p=log_mid_p,
        two_sided_mid_p=two_sided_mid_p,
        mean_partial_delta=mean_partial_delta,
        paired_sign_mid_p=paired_sign_mid_p,
    )


# ---------------------------------------------------------------------------
# 3. Paired Promotion Gate & Strictly Redacted AcceptPairedReport
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PairedPromotionDecision:
    """Decision record from ``StatisticalPromotionGate.evaluate`` (scalar-only)."""

    promoted: bool
    mcnemar: McNemarMidPResult
    alpha_accept: float
    max_lobe_regressions: int
    regressed_groups: Tuple[str, ...]
    per_group_flips: Dict[str, Dict[str, int]]
    reason_nullspace_kl: float
    max_nullspace_kl: float
    mtp_kl_spike: float
    max_mtp_kl_spike: float
    cost_ratio_delta: Optional[float]
    cost_admissible: bool
    rejection_reasons: Tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "promoted": self.promoted,
            "mcnemar": self.mcnemar.to_dict(),
            "alpha_accept": self.alpha_accept,
            "max_lobe_regressions": self.max_lobe_regressions,
            "regressed_groups": list(self.regressed_groups),
            "per_group_flips": {k: dict(v) for k, v in self.per_group_flips.items()},
            "reason_nullspace_kl": self.reason_nullspace_kl,
            "max_nullspace_kl": self.max_nullspace_kl,
            "mtp_kl_spike": self.mtp_kl_spike,
            "max_mtp_kl_spike": self.max_mtp_kl_spike,
            "cost_ratio_delta": self.cost_ratio_delta,
            "cost_admissible": self.cost_admissible,
            "rejection_reasons": list(self.rejection_reasons),
        }


@dataclass(frozen=True)
class AcceptPairedReport:
    """
    Strictly redacted paired promotion report for ``ACCEPT_SEED (2030)``.

    Contains ONLY scalar contingency counts, McNemar ``mid-p`` statistics, per-track
    flip tallies, and the promotion decision — ZERO prompts, ZERO task IDs, ZERO traces.
    """

    split: str
    total_tasks: int
    sub_seed_count: int
    n00: int
    n01: int
    n10: int
    n11: int
    net_flips: int
    mid_p: float
    exact_p: float
    log_mid_p: float
    incumbent_score: float
    candidate_score: float
    delta_score: float
    mean_partial_delta: Optional[float]
    paired_sign_mid_p: Optional[float]
    per_track_flips: Dict[str, Dict[str, int]]
    decision: PairedPromotionDecision
    promoted: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "split": self.split,
            "total_tasks": self.total_tasks,
            "sub_seed_count": self.sub_seed_count,
            "n00": self.n00,
            "n01": self.n01,
            "n10": self.n10,
            "n11": self.n11,
            "net_flips": self.net_flips,
            "mid_p": self.mid_p,
            "exact_p": self.exact_p,
            "log_mid_p": self.log_mid_p,
            "incumbent_score": round(self.incumbent_score, 6),
            "candidate_score": round(self.candidate_score, 6),
            "delta_score": round(self.delta_score, 6),
            "mean_partial_delta": (
                None if self.mean_partial_delta is None else round(self.mean_partial_delta, 6)
            ),
            "paired_sign_mid_p": self.paired_sign_mid_p,
            "per_track_flips": {k: dict(v) for k, v in self.per_track_flips.items()},
            "decision": self.decision.to_dict(),
            "promoted": self.promoted,
        }


class StatisticalPromotionGate:
    """
    Paired statistical promotion gate combining exact McNemar ``mid-p``, per-lobe/track
    regression caps, reasoning nullspace KL & MTP KL spike invariants, and optional
    RRSI cost-aware admissibility.
    """

    def __init__(
        self,
        *,
        alpha_accept: float = 0.05,
        max_lobe_regressions: int = 0,
        max_nullspace_kl: float = 1e-5,
        max_mtp_kl_spike: float = 0.05,
        cost_beta0: float = 0.15,
        cost_beta1: float = 1.0,
        max_cost_ratio_delta: Optional[float] = None,
    ) -> None:
        if not math.isfinite(float(alpha_accept)) or not (0.0 < float(alpha_accept) <= 1.0):
            raise ValueError(f"alpha_accept must be finite and lie in (0, 1], got {alpha_accept!r}.")
        if isinstance(max_lobe_regressions, bool) or int(max_lobe_regressions) < 0:
            raise ValueError(f"max_lobe_regressions must be >= 0, got {max_lobe_regressions!r}.")
        if not math.isfinite(float(max_nullspace_kl)) or float(max_nullspace_kl) < 0.0:
            raise ValueError(f"max_nullspace_kl must be finite and >= 0, got {max_nullspace_kl!r}.")
        if not math.isfinite(float(max_mtp_kl_spike)) or float(max_mtp_kl_spike) < 0.0:
            raise ValueError(f"max_mtp_kl_spike must be finite and >= 0, got {max_mtp_kl_spike!r}.")
        if not math.isfinite(float(cost_beta0)) or not math.isfinite(float(cost_beta1)):
            raise ValueError("cost_beta0 and cost_beta1 must be finite.")
        if max_cost_ratio_delta is not None and not math.isfinite(float(max_cost_ratio_delta)):
            raise ValueError(f"max_cost_ratio_delta must be finite, got {max_cost_ratio_delta!r}.")

        self.alpha_accept = float(alpha_accept)
        self.max_lobe_regressions = int(max_lobe_regressions)
        self.max_nullspace_kl = float(max_nullspace_kl)
        self.max_mtp_kl_spike = float(max_mtp_kl_spike)
        self.cost_beta0 = float(cost_beta0)
        self.cost_beta1 = float(cost_beta1)
        self.max_cost_ratio_delta = (
            None if max_cost_ratio_delta is None else float(max_cost_ratio_delta)
        )

    @staticmethod
    def _tally_group_flips(
        incumbent_outcomes: Sequence[bool | int],
        candidate_outcomes: Sequence[bool | int],
        group_labels: Optional[Sequence[str]] = None,
        per_group_breakdown: Optional[
            Mapping[str, Tuple[Sequence[bool | int], Sequence[bool | int]]]
        ] = None,
    ) -> Dict[str, Dict[str, int]]:
        flips: Dict[str, Dict[str, int]] = {}

        if per_group_breakdown is not None:
            for gname, (g_inc, g_cand) in per_group_breakdown.items():
                res = mcnemar_mid_p_one_sided(g_inc, g_cand)
                flips[str(gname)] = {
                    "n00": res.n00,
                    "n01": res.n01,
                    "n10": res.n10,
                    "n11": res.n11,
                    "net_flips": res.net_flips,
                }
            return flips

        if group_labels is not None:
            if len(group_labels) != len(incumbent_outcomes):
                raise ValueError(
                    f"group_labels length ({len(group_labels)}) must match outcomes length ({len(incumbent_outcomes)})."
                )
            grouped: Dict[str, Tuple[List[int], List[int]]] = {}
            for idx, (lbl, inc_raw, cand_raw) in enumerate(
                zip(group_labels, incumbent_outcomes, candidate_outcomes)
            ):
                key = str(lbl)
                bucket = grouped.setdefault(key, ([], []))
                bucket[0].append(_coerce_binary_outcome(inc_raw, idx, "incumbent_outcomes"))
                bucket[1].append(_coerce_binary_outcome(cand_raw, idx, "candidate_outcomes"))
            for key, (g_inc, g_cand) in grouped.items():
                res = mcnemar_mid_p_one_sided(g_inc, g_cand)
                flips[key] = {
                    "n00": res.n00,
                    "n01": res.n01,
                    "n10": res.n10,
                    "n11": res.n11,
                    "net_flips": res.net_flips,
                }
        return flips

    def evaluate(
        self,
        incumbent_outcomes: Sequence[bool | int],
        candidate_outcomes: Sequence[bool | int],
        *,
        group_labels: Optional[Sequence[str]] = None,
        per_group_breakdown: Optional[
            Mapping[str, Tuple[Sequence[bool | int], Sequence[bool | int]]]
        ] = None,
        incumbent_partial_scores: Optional[Sequence[float]] = None,
        candidate_partial_scores: Optional[Sequence[float]] = None,
        reason_nullspace_kl: float = 0.0,
        mtp_kl_spike: float = 0.0,
        cost_ratio_delta: Optional[float] = None,
        alpha_accept: Optional[float] = None,
        max_lobe_regressions: Optional[int] = None,
        max_nullspace_kl: Optional[float] = None,
        max_mtp_kl_spike: Optional[float] = None,
    ) -> PairedPromotionDecision:
        """Evaluates all statistical, regression, KL-safety, and cost-admissibility gates."""
        alpha = self.alpha_accept if alpha_accept is None else float(alpha_accept)
        max_reg = (
            self.max_lobe_regressions
            if max_lobe_regressions is None
            else int(max_lobe_regressions)
        )
        max_ns_kl = (
            self.max_nullspace_kl if max_nullspace_kl is None else float(max_nullspace_kl)
        )
        max_mtp = self.max_mtp_kl_spike if max_mtp_kl_spike is None else float(max_mtp_kl_spike)

        mcnemar = mcnemar_mid_p_one_sided(
            incumbent_outcomes,
            candidate_outcomes,
            incumbent_partial_scores=incumbent_partial_scores,
            candidate_partial_scores=candidate_partial_scores,
        )
        per_group_flips = self._tally_group_flips(
            incumbent_outcomes,
            candidate_outcomes,
            group_labels=group_labels,
            per_group_breakdown=per_group_breakdown,
        )
        regressed_groups = tuple(
            sorted(g for g, counts in per_group_flips.items() if counts["net_flips"] < 0)
        )

        reasons: List[str] = []

        # Gate 1: Positive net flips AND one-sided McNemar mid-p <= alpha_accept
        if mcnemar.net_flips <= 0:
            reasons.append(
                f"non_positive_net_flips: net_flips={mcnemar.net_flips} "
                f"(n01={mcnemar.n01}, n10={mcnemar.n10})"
            )
        if mcnemar.mid_p > alpha:
            reasons.append(
                f"mcnemar_not_significant: mid_p={mcnemar.mid_p:.6g} > alpha={alpha:.6g}"
            )

        # Gate 2: Per-lobe / per-track regression cap
        if len(regressed_groups) > max_reg:
            reasons.append(
                f"lobe_regression_cap_exceeded: {len(regressed_groups)} > {max_reg} "
                f"({', '.join(regressed_groups)})"
            )

        # Gate 3: Reasoning nullspace KL invariant
        ns_kl = float(reason_nullspace_kl)
        if not math.isfinite(ns_kl) or ns_kl < 0.0 or ns_kl > max_ns_kl:
            reasons.append(
                f"reason_nullspace_kl_exceeded: {ns_kl:.6g} not in [0, {max_ns_kl:.6g}]"
            )

        # Gate 4: NEXTN MTP KL spike invariant
        mtp_kl = float(mtp_kl_spike)
        if not math.isfinite(mtp_kl) or mtp_kl < 0.0 or mtp_kl > max_mtp:
            reasons.append(
                f"mtp_kl_spike_exceeded: {mtp_kl:.6g} not in [0, {max_mtp:.6g}]"
            )

        # Gate 5: Optional RRSI cost-aware admissibility floor
        cost_admissible = True
        cost_val: Optional[float] = None
        if cost_ratio_delta is not None:
            cost_val = float(cost_ratio_delta)
            cost_cap = self.cost_beta0 + self.cost_beta1 * max(0.0, mcnemar.delta_rate)
            if self.max_cost_ratio_delta is not None:
                cost_cap = min(cost_cap, self.max_cost_ratio_delta)
            if not math.isfinite(cost_val) or cost_val > cost_cap:
                cost_admissible = False
                reasons.append(
                    f"cost_inadmissible: cost_ratio_delta={cost_val:.6g} > limit={cost_cap:.6g}"
                )

        promoted = len(reasons) == 0
        return PairedPromotionDecision(
            promoted=promoted,
            mcnemar=mcnemar,
            alpha_accept=alpha,
            max_lobe_regressions=max_reg,
            regressed_groups=regressed_groups,
            per_group_flips=per_group_flips,
            reason_nullspace_kl=ns_kl,
            max_nullspace_kl=max_ns_kl,
            mtp_kl_spike=mtp_kl,
            max_mtp_kl_spike=max_mtp,
            cost_ratio_delta=cost_val,
            cost_admissible=cost_admissible,
            rejection_reasons=tuple(reasons),
        )

    def evaluate_accept_paired(
        self,
        incumbent_solver: ArmstrongGauntletSolver,
        candidate_solver: ArmstrongGauntletSolver,
        *,
        per_track: int = 8,
        sub_seeds: Sequence[int] = (0, 1),
        tracks: Sequence[str] = ALL_TRACKS,
        difficulty: str = "standard",
        alpha_accept: Optional[float] = None,
        max_lobe_regressions: Optional[int] = None,
        reason_nullspace_kl: float = 0.0,
        mtp_kl_spike: float = 0.0,
        cost_ratio_delta: Optional[float] = None,
    ) -> AcceptPairedReport:
        """
        Runs paired evaluation of ``incumbent_solver`` vs ``candidate_solver`` on
        sealed ``ACCEPT_SEED (2030)`` across ``sub_seeds``, returning ONLY a strictly
        redacted scalar ``AcceptPairedReport`` (ZERO prompts, task IDs, or traces).
        """
        if not sub_seeds:
            raise ValueError("sub_seeds must be a non-empty sequence of integers.")
        accept_seed = validate_rsi_split_seed(
            ACCEPT_SEED,
            _accept_gate_token=_ACCEPT_GATE_INTERNAL_TOKEN,
        )

        inc_outcomes: List[int] = []
        cand_outcomes: List[int] = []
        inc_partials: List[float] = []
        cand_partials: List[float] = []
        track_labels: List[str] = []

        for ss in sub_seeds:
            inc_rep = evaluate_gauntlet(
                incumbent_solver,
                seed=accept_seed,
                per_track=per_track,
                sub_seed=int(ss),
                tracks=tracks,
                difficulty=difficulty,
            )
            cand_rep = evaluate_gauntlet(
                candidate_solver,
                seed=accept_seed,
                per_track=per_track,
                sub_seed=int(ss),
                tracks=tracks,
                difficulty=difficulty,
            )
            inc_tasks = inc_rep.task_results or []
            cand_tasks = cand_rep.task_results or []
            if len(inc_tasks) != len(cand_tasks):
                raise RuntimeError(
                    f"Accept paired run length mismatch on sub_seed={ss}: "
                    f"{len(inc_tasks)} vs {len(cand_tasks)}."
                )
            for inc_r, cand_r in zip(inc_tasks, cand_tasks):
                if inc_r.task_id != cand_r.task_id or inc_r.track != cand_r.track:
                    raise RuntimeError("Paired Accept task alignment mismatch.")
                inc_outcomes.append(1 if inc_r.passed else 0)
                cand_outcomes.append(1 if cand_r.passed else 0)
                inc_partials.append(float(inc_r.partial_score))
                cand_partials.append(float(cand_r.partial_score))
                track_labels.append(str(inc_r.track))
            # Immediately drop raw report objects containing per-task details
            del inc_rep, cand_rep, inc_tasks, cand_tasks

        decision = self.evaluate(
            inc_outcomes,
            cand_outcomes,
            group_labels=track_labels,
            incumbent_partial_scores=inc_partials,
            candidate_partial_scores=cand_partials,
            reason_nullspace_kl=reason_nullspace_kl,
            mtp_kl_spike=mtp_kl_spike,
            cost_ratio_delta=cost_ratio_delta,
            alpha_accept=alpha_accept,
            max_lobe_regressions=max_lobe_regressions,
        )
        mc = decision.mcnemar
        return AcceptPairedReport(
            split=RsiEvalSplit.ACCEPT.value,
            total_tasks=mc.n_total,
            sub_seed_count=len(sub_seeds),
            n00=mc.n00,
            n01=mc.n01,
            n10=mc.n10,
            n11=mc.n11,
            net_flips=mc.net_flips,
            mid_p=mc.mid_p,
            exact_p=mc.exact_p,
            log_mid_p=mc.log_mid_p,
            incumbent_score=round(mc.incumbent_rate, 6),
            candidate_score=round(mc.candidate_rate, 6),
            delta_score=round(mc.delta_rate, 6),
            mean_partial_delta=mc.mean_partial_delta,
            paired_sign_mid_p=mc.paired_sign_mid_p,
            per_track_flips={k: dict(v) for k, v in decision.per_group_flips.items()},
            decision=decision,
            promoted=decision.promoted,
        )

    @staticmethod
    def evaluate_vault_via_ring0(
        ring0_evaluator: Ring0Evaluator,
        candidate_solver: ArmstrongGauntletSolver,
        incumbent: ArmstrongGauntletSolver | IncumbentBlindBaseline,
        **kwargs: Any,
    ) -> Ring0Verdict:
        """
        Routes ``VAULT_SEED (2029)`` evaluation exclusively through ``Ring0Evaluator``,
        preserving its cryptographic SHA-256 lock and AST firewall without bypass.
        """
        if not isinstance(ring0_evaluator, Ring0Evaluator):
            raise TypeError("ring0_evaluator must be a Ring0Evaluator instance.")
        return ring0_evaluator.evaluate_blind_promotion(
            candidate_solver=candidate_solver,
            incumbent=incumbent,
            **kwargs,
        )


def evaluate_accept_paired(
    incumbent_solver: ArmstrongGauntletSolver,
    candidate_solver: ArmstrongGauntletSolver,
    *,
    per_track: int = 8,
    sub_seeds: Sequence[int] = (0, 1),
    tracks: Sequence[str] = ALL_TRACKS,
    difficulty: str = "standard",
    alpha_accept: float = 0.05,
    max_lobe_regressions: int = 0,
    reason_nullspace_kl: float = 0.0,
    max_nullspace_kl: float = 1e-5,
    mtp_kl_spike: float = 0.0,
    max_mtp_kl_spike: float = 0.05,
    cost_ratio_delta: Optional[float] = None,
) -> AcceptPairedReport:
    """Module-level convenience wrapper around ``StatisticalPromotionGate.evaluate_accept_paired``."""
    gate = StatisticalPromotionGate(
        alpha_accept=alpha_accept,
        max_lobe_regressions=max_lobe_regressions,
        max_nullspace_kl=max_nullspace_kl,
        max_mtp_kl_spike=max_mtp_kl_spike,
    )
    return gate.evaluate_accept_paired(
        incumbent_solver,
        candidate_solver,
        per_track=per_track,
        sub_seeds=sub_seeds,
        tracks=tracks,
        difficulty=difficulty,
        reason_nullspace_kl=reason_nullspace_kl,
        mtp_kl_spike=mtp_kl_spike,
        cost_ratio_delta=cost_ratio_delta,
    )


def verify_distinct_paired_checkpoints_and_mcnemar(
    *,
    before_checkpoint_sha: str,
    after_checkpoint_sha: str,
    incumbent_outcomes: Sequence[int],
    candidate_outcomes: Sequence[int],
    num_hypotheses: int = 1,
    alpha: float = 0.05,
    before_obj: Optional[Any] = None,
    after_obj: Optional[Any] = None,
) -> Dict[str, Any]:
    """Verify two distinct cold-reloaded checkpoints on exact paired binary item outcomes (Issues 4.4-4.8).

    Rejects identical checkpoint SHA-256s or same-object before/after wrappers, refuses
    marginal ``n10=0`` reconstructions by requiring full paired item vectors, and computes
    exact one-sided McNemar binomial p-value with Holm-Bonferroni correction.
    """
    b_sha = str(before_checkpoint_sha or "").strip()
    a_sha = str(after_checkpoint_sha or "").strip()
    if not b_sha or not a_sha:
        raise ValueError("before_checkpoint_sha and after_checkpoint_sha must be non-empty.")
    if b_sha == a_sha:
        raise ValueError(
            f"Before and after checkpoints share identical SHA ({b_sha!r}); same-checkpoint promotion is banned (Issue 4.6)."
        )
    if before_obj is not None and after_obj is not None and before_obj is after_obj:
        raise ValueError("before_obj and after_obj refer to the exact same Python object (Issue 4.6).")

    inc = [_coerce_binary_outcome(v, i, "incumbent_outcomes") for i, v in enumerate(incumbent_outcomes)]
    cand = [_coerce_binary_outcome(v, i, "candidate_outcomes") for i, v in enumerate(candidate_outcomes)]
    if not inc or len(inc) != len(cand):
        raise ValueError(f"Paired outcome vectors must be non-empty and equal length ({len(inc)} vs {len(cand)}).")

    n00 = sum(1 for a, b in zip(inc, cand) if a == 0 and b == 0)
    n01 = sum(1 for a, b in zip(inc, cand) if a == 0 and b == 1)
    n10 = sum(1 for a, b in zip(inc, cand) if a == 1 and b == 0)
    n11 = sum(1 for a, b in zip(inc, cand) if a == 1 and b == 1)
    mid_p, exact_p, _ = mcnemar_mid_p_from_counts(n01, n10)
    m_hyp = max(1, int(num_hypotheses))
    holm_p = min(1.0, float(exact_p) * float(m_hyp))
    promoted = bool(n01 > n10 and holm_p < float(alpha))
    return {
        "before_checkpoint_sha": b_sha,
        "after_checkpoint_sha": a_sha,
        "n_items": len(inc),
        "n00": n00,
        "n01": n01,
        "n10": n10,
        "n11": n11,
        "incumbent_accuracy": round(sum(inc) / float(len(inc)), 6),
        "candidate_accuracy": round(sum(cand) / float(len(cand)), 6),
        "exact_mcnemar_p": round(float(exact_p), 8),
        "mid_p": round(float(mid_p), 8),
        "num_hypotheses": m_hyp,
        "holm_bonferroni_p": round(holm_p, 8),
        "alpha": float(alpha),
        "promoted": promoted,
    }


__all__ = [
    "ACCEPT_SEED",
    "AcceptPairedReport",
    "FOUR_SPLIT_SEEDS",
    "FourSplitOverlapReport",
    "McNemarMidPResult",
    "PairedPromotionDecision",
    "RsiEvalSplit",
    "SCREEN_SEED",
    "SELECT_SEED",
    "StatisticalPromotionGate",
    "VAULT_SEED",
    "evaluate_accept_paired",
    "generate_split_tasks",
    "mcnemar_mid_p_from_counts",
    "mcnemar_mid_p_one_sided",
    "seed_to_split",
    "split_to_seed",
    "validate_rsi_split_seed",
    "verify_distinct_paired_checkpoints_and_mcnemar",
    "verify_four_split_zero_overlap",
]
