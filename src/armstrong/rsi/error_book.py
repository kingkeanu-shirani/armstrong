"""
Project Armstrong — v0.7.0 Two-Ledger ErrorBook (Echo Gap & Vault Leakage Firewall).

Enforces an information-theoretic split between open diagnostic memory and blind
statistical audit telemetry (per WikiTrace, Mistake Notebook Learning, and Memory
Reward Inflation / Echo Gap `arXiv:2608.00017v1`):

  1. **Ledger A — ``OpenDiagnosticEntry`` (``open_diagnostic_ledger.jsonl``, ``SCREEN``/``SELECT`` ONLY):**
     - Strictly rejects ``ACCEPT`` and ``VAULT`` splits with ``PermissionError``.
     - Records evidence-linked failure clusters (``blake2b`` signature), lobe/track/rung
       metadata, and a generation-scoped tabu blacklist (default ``tabu_ttl=3``) to
       prevent re-proposing dead/regressive mutations.
     - Exposes ``prioritize_lobes_and_tracks(top_k=4)`` to guide ``MATRIX_PROPOSER``.
  2. **Ledger B — ``BlindAuditEntry`` (``blind_audit_ledger.jsonl``, ``ACCEPT``/``VAULT`` ONLY):**
     - Strictly scalar-only schema (contingency counts, ``mid_p``, ``delta_score``,
       ``reason_nullspace_kl``, ``mtp_kl_spike``, ``promoted``).
     - Hard anti-leakage guard rejects forbidden keys (``prompt``, ``task_id``, ``trace``,
       ``answer``, ``ground_truth``, ``diagnostics``, etc.), unknown extra keys, and any
       string exceeding ``128`` characters or containing newlines / ``<obs>`` / ``Traceback``.
  3. **Atomic Persistence:**
     - Writes JSONL files atomically via ``tempfile.mkstemp + flush + os.fsync + os.replace``
       with ``newline="\\n"`` and reloads cleanly via ``armstrong.probes.read_jsonl``.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

from armstrong.probes import read_jsonl
from armstrong.rsi.statistical_gate import AcceptPairedReport, RsiEvalSplit

# ---------------------------------------------------------------------------
# Constants & Validation Sets
# ---------------------------------------------------------------------------

OPEN_LEDGER_SPLITS: FrozenSet[str] = frozenset({RsiEvalSplit.SCREEN.value, RsiEvalSplit.SELECT.value})
BLIND_LEDGER_SPLITS: FrozenSet[str] = frozenset({RsiEvalSplit.ACCEPT.value, RsiEvalSplit.VAULT.value})
VALID_DIAGNOSTIC_OUTCOMES: FrozenSet[str] = frozenset({"GAIN", "NEUTRAL", "REGRESSION", "KILLED"})
TABU_TRIGGER_OUTCOMES: FrozenSet[str] = frozenset({"NEUTRAL", "REGRESSION", "KILLED"})

MAX_BLIND_STRING_LEN: int = 128

_FORBIDDEN_BLIND_KEYS: FrozenSet[str] = frozenset(
    {
        "prompt",
        "prompts",
        "task_id",
        "task_ids",
        "trace",
        "traces",
        "stack_trace",
        "answer",
        "answers",
        "ground_truth",
        "diagnostics",
        "diagnostic_summary",
        "failure_summary",
        "failure_signature",
        "payload",
        "raw_output",
    }
)

_ALLOWED_BLIND_KEYS: FrozenSet[str] = frozenset(
    {
        "timestamp_utc",
        "generation",
        "rung",
        "split",
        "candidate_id",
        "n00",
        "n01",
        "n10",
        "n11",
        "mid_p",
        "delta_score",
        "reason_nullspace_kl",
        "mtp_kl_spike",
        "promoted",
    }
)

_FORBIDDEN_BLIND_SUBSTRINGS: Tuple[str, ...] = (
    "<obs>",
    "traceback",
    "stack_trace",
    "ground_truth",
    'file "',
    "prompt:",
    "prompt=",
    "task_id",
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _normalize_split_name(split: RsiEvalSplit | str) -> str:
    if isinstance(split, RsiEvalSplit):
        return split.value
    return str(split).strip().upper()


def compute_failure_signature(
    *,
    track: str,
    lobe: str,
    rung: int,
    diagnostic_summary: str,
) -> str:
    """Computes a deterministic 128-bit ``blake2b`` hex digest for a diagnostic failure cluster."""
    canonical = json.dumps(
        {
            "track": str(track).strip().lower(),
            "lobe": str(lobe).strip().lower(),
            "rung": int(rung),
            "summary": " ".join(str(diagnostic_summary).strip().lower().split()),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.blake2b(canonical, digest_size=16).hexdigest()


def _validate_non_bool_int(value: Any, name: str, *, min_value: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer (not bool), got {value!r}.")
    if value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}.")
    return value


def _validate_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}.")
    fv = float(value)
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return fv


def _validate_blind_string(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"BlindAuditEntry.{name} must be a string, got {type(value).__name__}.")
    if len(value) > MAX_BLIND_STRING_LEN:
        raise ValueError(
            f"Anti-leakage violation: BlindAuditEntry.{name} length {len(value)} exceeds "
            f"max {MAX_BLIND_STRING_LEN} chars."
        )
    if any(ch in value for ch in ("\n", "\r", "\u2028", "\u2029", "\x85", "\x0b", "\x0c", "\x00")):
        raise ValueError(
            f"Anti-leakage violation: BlindAuditEntry.{name} must not contain newline/control characters."
        )
    lowered = value.lower()
    for forbidden in _FORBIDDEN_BLIND_SUBSTRINGS:
        if forbidden in lowered:
            raise ValueError(
                f"Anti-leakage violation: BlindAuditEntry.{name} contains forbidden token {forbidden!r}."
            )
    return value


def _atomic_write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    """Atomically writes JSONL records via mkstemp + flush + os.fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent),
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            for row in rows:
                fh.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


# ---------------------------------------------------------------------------
# Ledger A & Ledger B Entry Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OpenDiagnosticEntry:
    """
    Ledger A entry (``SCREEN`` / ``SELECT`` splits ONLY).

    Captures diagnostic failure signatures and tabu state to guide ``MATRIX_PROPOSER``
    without ever ingesting sealed ``ACCEPT`` or ``VAULT`` traces.
    """

    timestamp_utc: str
    generation: int
    split: str
    track: str
    lobe: str
    rung: int
    failure_signature: str
    diagnostic_summary: str
    mutation_hash: str
    outcome: str
    tabu_ttl: int = 3

    def __post_init__(self) -> None:
        split_norm = _normalize_split_name(self.split)
        if split_norm in BLIND_LEDGER_SPLITS:
            raise PermissionError(
                f"Firewall violation: split={split_norm!r} is strictly forbidden in Ledger A "
                f"(open_diagnostic_ledger). Only SCREEN/SELECT may write diagnostics."
            )
        if split_norm not in OPEN_LEDGER_SPLITS:
            raise ValueError(
                f"Invalid Ledger A split {self.split!r}; expected one of {sorted(OPEN_LEDGER_SPLITS)}."
            )
        object.__setattr__(self, "split", split_norm)

        outcome_norm = str(self.outcome).strip().upper()
        if outcome_norm not in VALID_DIAGNOSTIC_OUTCOMES:
            raise ValueError(
                f"Invalid diagnostic outcome {self.outcome!r}; "
                f"expected one of {sorted(VALID_DIAGNOSTIC_OUTCOMES)}."
            )
        object.__setattr__(self, "outcome", outcome_norm)

        _validate_non_bool_int(self.generation, "generation", min_value=0)
        _validate_non_bool_int(self.rung, "rung", min_value=0)
        _validate_non_bool_int(self.tabu_ttl, "tabu_ttl", min_value=0)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp_utc": self.timestamp_utc,
            "generation": self.generation,
            "split": self.split,
            "track": self.track,
            "lobe": self.lobe,
            "rung": self.rung,
            "failure_signature": self.failure_signature,
            "diagnostic_summary": self.diagnostic_summary,
            "mutation_hash": self.mutation_hash,
            "outcome": self.outcome,
            "tabu_ttl": self.tabu_ttl,
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "OpenDiagnosticEntry":
        if not isinstance(raw, dict):
            raise ValueError(f"OpenDiagnosticEntry row must be a JSON object, got {type(raw).__name__}.")
        required = (
            "timestamp_utc",
            "generation",
            "split",
            "track",
            "lobe",
            "rung",
            "failure_signature",
            "diagnostic_summary",
            "mutation_hash",
            "outcome",
        )
        missing = [k for k in required if k not in raw]
        if missing:
            raise ValueError(f"OpenDiagnosticEntry missing required field(s): {missing}.")
        gen = _validate_non_bool_int(raw["generation"], "generation", min_value=0)
        rung = _validate_non_bool_int(raw["rung"], "rung", min_value=0)
        ttl = _validate_non_bool_int(raw.get("tabu_ttl", 3), "tabu_ttl", min_value=0)
        return cls(
            timestamp_utc=str(raw["timestamp_utc"]),
            generation=gen,
            split=str(raw["split"]),
            track=str(raw["track"]),
            lobe=str(raw["lobe"]),
            rung=rung,
            failure_signature=str(raw["failure_signature"]),
            diagnostic_summary=str(raw["diagnostic_summary"]),
            mutation_hash=str(raw["mutation_hash"]),
            outcome=str(raw["outcome"]),
            tabu_ttl=ttl,
        )


@dataclass(frozen=True)
class BlindAuditEntry:
    """
    Ledger B entry (``ACCEPT`` / ``VAULT`` splits ONLY, strictly scalar-only).

    Zero prompts, zero task IDs, zero traces — enforces an information-theoretic
    firewall against Vault leakage and Echo Gap feedback.
    """

    timestamp_utc: str
    generation: int
    rung: int
    split: str
    candidate_id: str
    n00: int
    n01: int
    n10: int
    n11: int
    mid_p: float
    delta_score: float
    reason_nullspace_kl: float
    mtp_kl_spike: float
    promoted: bool

    def __post_init__(self) -> None:
        split_norm = _normalize_split_name(self.split)
        if split_norm not in BLIND_LEDGER_SPLITS:
            raise ValueError(
                f"Invalid Ledger B split {self.split!r}; expected one of {sorted(BLIND_LEDGER_SPLITS)}."
            )
        object.__setattr__(self, "split", split_norm)

        _validate_blind_string(self.timestamp_utc, "timestamp_utc")
        _validate_blind_string(self.split, "split")
        _validate_blind_string(self.candidate_id, "candidate_id")

        _validate_non_bool_int(self.generation, "generation", min_value=0)
        _validate_non_bool_int(self.rung, "rung", min_value=0)
        _validate_non_bool_int(self.n00, "n00", min_value=0)
        _validate_non_bool_int(self.n01, "n01", min_value=0)
        _validate_non_bool_int(self.n10, "n10", min_value=0)
        _validate_non_bool_int(self.n11, "n11", min_value=0)

        mid_p = _validate_finite_float(self.mid_p, "mid_p")
        if not (0.0 < mid_p <= 1.0):
            raise ValueError(f"BlindAuditEntry.mid_p must lie in (0, 1], got {mid_p!r}.")
        _validate_finite_float(self.delta_score, "delta_score")
        ns_kl = _validate_finite_float(self.reason_nullspace_kl, "reason_nullspace_kl")
        if ns_kl < 0.0:
            raise ValueError(f"BlindAuditEntry.reason_nullspace_kl must be >= 0, got {ns_kl!r}.")
        mtp_kl = _validate_finite_float(self.mtp_kl_spike, "mtp_kl_spike")
        if mtp_kl < 0.0:
            raise ValueError(f"BlindAuditEntry.mtp_kl_spike must be >= 0, got {mtp_kl!r}.")

        if not isinstance(self.promoted, bool):
            raise ValueError(f"BlindAuditEntry.promoted must be bool, got {self.promoted!r}.")

        object.__setattr__(self, "mid_p", mid_p)
        object.__setattr__(self, "delta_score", float(self.delta_score))
        object.__setattr__(self, "reason_nullspace_kl", ns_kl)
        object.__setattr__(self, "mtp_kl_spike", mtp_kl)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp_utc": self.timestamp_utc,
            "generation": self.generation,
            "rung": self.rung,
            "split": self.split,
            "candidate_id": self.candidate_id,
            "n00": self.n00,
            "n01": self.n01,
            "n10": self.n10,
            "n11": self.n11,
            "mid_p": self.mid_p,
            "delta_score": self.delta_score,
            "reason_nullspace_kl": self.reason_nullspace_kl,
            "mtp_kl_spike": self.mtp_kl_spike,
            "promoted": self.promoted,
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "BlindAuditEntry":
        if not isinstance(raw, dict):
            raise ValueError(f"BlindAuditEntry row must be a JSON object, got {type(raw).__name__}.")
        _assert_clean_blind_kwargs(raw)
        missing = sorted(_ALLOWED_BLIND_KEYS - set(raw.keys()))
        if missing:
            raise ValueError(f"BlindAuditEntry missing required field(s): {missing}.")
        return cls(
            timestamp_utc=raw["timestamp_utc"],
            generation=raw["generation"],
            rung=raw["rung"],
            split=raw["split"],
            candidate_id=raw["candidate_id"],
            n00=raw["n00"],
            n01=raw["n01"],
            n10=raw["n10"],
            n11=raw["n11"],
            mid_p=raw["mid_p"],
            delta_score=raw["delta_score"],
            reason_nullspace_kl=raw["reason_nullspace_kl"],
            mtp_kl_spike=raw["mtp_kl_spike"],
            promoted=raw["promoted"],
        )


def _assert_clean_blind_kwargs(kwargs: Dict[str, Any]) -> None:
    """Rejects any forbidden anti-leakage key or unknown field on Ledger B."""
    keys = set(kwargs.keys())
    forbidden_present = sorted(keys & _FORBIDDEN_BLIND_KEYS)
    if forbidden_present:
        raise ValueError(
            f"Anti-leakage violation: forbidden key(s) in Ledger B blind audit: {forbidden_present}."
        )
    unknown = sorted(keys - _ALLOWED_BLIND_KEYS)
    if unknown:
        raise ValueError(
            f"Anti-leakage violation: non-whitelisted key(s) in Ledger B blind audit: {unknown}."
        )


# ---------------------------------------------------------------------------
# Two-Ledger ErrorBook
# ---------------------------------------------------------------------------


class ErrorBook:
    """
    Two-ledger RSI memory preventing Echo Gap and Accept/Vault leakage:
      - Ledger A (``open_diagnostic_ledger.jsonl``): ``SCREEN`` / ``SELECT`` diagnostics + tabu.
      - Ledger B (``blind_audit_ledger.jsonl``): ``ACCEPT`` / ``VAULT`` scalar-only audit trail.
    """

    def __init__(
        self,
        ledger_dir: Path | str,
        *,
        open_ledger_filename: str = "open_diagnostic_ledger.jsonl",
        blind_ledger_filename: str = "blind_audit_ledger.jsonl",
        auto_load: bool = True,
    ) -> None:
        self.ledger_dir = Path(ledger_dir)
        self.open_ledger_path = self.ledger_dir / open_ledger_filename
        self.blind_ledger_path = self.ledger_dir / blind_ledger_filename
        self._open_entries: List[OpenDiagnosticEntry] = []
        self._blind_entries: List[BlindAuditEntry] = []
        if auto_load:
            self.reload()

    @property
    def open_entries(self) -> Tuple[OpenDiagnosticEntry, ...]:
        return tuple(self._open_entries)

    @property
    def blind_entries(self) -> Tuple[BlindAuditEntry, ...]:
        return tuple(self._blind_entries)

    def reload(self) -> None:
        """Reloads both ledgers from disk via ``armstrong.probes.read_jsonl`` with full validation."""
        loaded_open: List[OpenDiagnosticEntry] = []
        if self.open_ledger_path.is_file():
            for row in read_jsonl(self.open_ledger_path):
                loaded_open.append(OpenDiagnosticEntry.from_dict(row))

        loaded_blind: List[BlindAuditEntry] = []
        if self.blind_ledger_path.is_file():
            for row in read_jsonl(self.blind_ledger_path):
                loaded_blind.append(BlindAuditEntry.from_dict(row))

        self._open_entries = loaded_open
        self._blind_entries = loaded_blind
        self._open_n00_by_pair: Dict[Tuple[str, str], int] = getattr(self, "_open_n00_by_pair", {})

    def update_open_n00_counts(
        self,
        *,
        split: RsiEvalSplit | str,
        counts_by_lobe_track: Sequence[Tuple[str, str, int]],
    ) -> Dict[Tuple[str, str], int]:
        """
        Records remaining open-split (`SCREEN`/`SELECT` ONLY) ``n00`` failure counts per
        ``(lobe, track)`` so ``MATRIX_PROPOSER`` rotates away from saturated tracks toward
        tracks with remaining ``n00 > 0`` headroom. Rejects ``ACCEPT``/``VAULT`` with
        ``PermissionError``.
        """
        split_norm = _normalize_split_name(split)
        if split_norm in BLIND_LEDGER_SPLITS:
            raise PermissionError(
                f"Firewall violation: split={split_norm!r} cannot update open n00 counts in ErrorBook."
            )
        if split_norm not in OPEN_LEDGER_SPLITS:
            raise ValueError(f"Invalid open split {split!r}; expected SCREEN or SELECT.")
        if not hasattr(self, "_open_n00_by_pair"):
            self._open_n00_by_pair = {}
        for lobe, track, n00_val in counts_by_lobe_track:
            self._open_n00_by_pair[(str(lobe), str(track))] = max(0, int(n00_val))
        return dict(self._open_n00_by_pair)

    def get_open_n00_counts(self) -> Dict[Tuple[str, str], int]:
        return dict(getattr(self, "_open_n00_by_pair", {}))

    def prioritize_lobes_with_open_n00(
        self,
        *,
        last_promoted_lobe: Optional[str] = None,
        top_k: int = 4,
    ) -> List[Dict[str, Any]]:
        """
        Ranks ``(lobe, track)`` pairs with remaining open-split ``n00 > 0`` failures,
        combining live ``n00`` headroom with unresolved Ledger A diagnostic counts and
        rotating away from ``last_promoted_lobe`` when other lobes still have ``n00 > 0``.
        """
        n00_map = getattr(self, "_open_n00_by_pair", {})
        if not n00_map:
            return self.prioritize_lobes_and_tracks(top_k=top_k)

        diag_scores: Dict[Tuple[str, str], float] = {
            (str(item["lobe"]), str(item["track"])): float(item["priority_score"])
            for item in self.prioritize_lobes_and_tracks(top_k=max(top_k * 4, 16))
        }
        positive_pairs = [(k, v) for k, v in n00_map.items() if v > 0]
        if not positive_pairs:
            return []

        other_lobe_has_n00 = any(
            lobe != last_promoted_lobe for (lobe, _track), cnt in positive_pairs if cnt > 0
        )
        ranked: List[Dict[str, Any]] = []
        for (lobe, track), n00_cnt in positive_pairs:
            rot_penalty = 1 if (other_lobe_has_n00 and last_promoted_lobe is not None and lobe == last_promoted_lobe) else 0
            ranked.append(
                {
                    "lobe": lobe,
                    "track": track,
                    "open_n00": int(n00_cnt),
                    "priority_score": round(float(n00_cnt) * 10.0 + diag_scores.get((lobe, track), 0.0), 4),
                    "rotation_penalty": rot_penalty,
                }
            )
        ranked.sort(
            key=lambda item: (
                item["rotation_penalty"],
                -item["open_n00"],
                -item["priority_score"],
                item["lobe"],
                item["track"],
            )
        )
        return ranked[: max(0, int(top_k))]

    def _flush_open_ledger(self) -> None:
        _atomic_write_jsonl(self.open_ledger_path, [e.to_dict() for e in self._open_entries])

    def _flush_blind_ledger(self) -> None:
        _atomic_write_jsonl(self.blind_ledger_path, [e.to_dict() for e in self._blind_entries])

    # ---- Ledger A: Open Diagnostics + Tabu (SCREEN / SELECT ONLY) ----

    def record_diagnostic(
        self,
        *,
        generation: int,
        split: RsiEvalSplit | str,
        track: str,
        lobe: str,
        rung: int,
        diagnostic_summary: str,
        mutation_hash: str,
        outcome: str,
        tabu_ttl: int = 3,
        failure_signature: Optional[str] = None,
        timestamp_utc: Optional[str] = None,
        persist: bool = True,
    ) -> OpenDiagnosticEntry:
        """
        Records a ``SCREEN`` or ``SELECT`` diagnostic entry into Ledger A.
        Raises ``PermissionError`` if ``split`` is ``ACCEPT`` or ``VAULT``.
        """
        split_norm = _normalize_split_name(split)
        if split_norm in BLIND_LEDGER_SPLITS:
            raise PermissionError(
                f"Cannot write split={split_norm!r} diagnostic traces into Ledger A "
                f"(open_diagnostic_ledger). Use record_blind_audit() for scalar-only Ledger B."
            )

        sig = (
            str(failure_signature)
            if failure_signature is not None and str(failure_signature).strip()
            else compute_failure_signature(
                track=track,
                lobe=lobe,
                rung=rung,
                diagnostic_summary=diagnostic_summary,
            )
        )
        entry = OpenDiagnosticEntry(
            timestamp_utc=timestamp_utc or _utc_now_iso(),
            generation=generation,
            split=split_norm,
            track=str(track),
            lobe=str(lobe),
            rung=rung,
            failure_signature=sig,
            diagnostic_summary=str(diagnostic_summary),
            mutation_hash=str(mutation_hash),
            outcome=str(outcome),
            tabu_ttl=tabu_ttl,
        )
        self._open_entries.append(entry)
        if persist:
            self._flush_open_ledger()
        return entry

    def active_tabu_hashes(self, current_generation: int) -> Set[str]:
        """
        Returns the set of ``mutation_hash`` values currently tabu at ``current_generation``.

        A mutation whose latest recorded outcome is in ``{NEUTRAL, REGRESSION, KILLED}``
        with ``tabu_ttl > 0`` remains tabu while
        ``entry.generation <= current_generation < entry.generation + entry.tabu_ttl``.
        A subsequent ``GAIN`` outcome clears tabu status for that mutation hash.
        """
        cur_gen = _validate_non_bool_int(current_generation, "current_generation", min_value=0)
        latest_by_hash: Dict[str, Tuple[int, int, OpenDiagnosticEntry]] = {}
        for idx, entry in enumerate(self._open_entries):
            mh = entry.mutation_hash.strip()
            if not mh:
                continue
            if entry.generation > cur_gen:
                continue
            prev = latest_by_hash.get(mh)
            key = (entry.generation, idx)
            if prev is None or key > (prev[0], prev[1]):
                latest_by_hash[mh] = (entry.generation, idx, entry)

        active: Set[str] = set()
        for mh, (_, _, entry) in latest_by_hash.items():
            if entry.outcome in TABU_TRIGGER_OUTCOMES and entry.tabu_ttl > 0:
                if entry.generation <= cur_gen < (entry.generation + entry.tabu_ttl):
                    active.add(mh)
        return active

    def is_tabu(self, mutation_hash: str, current_generation: int) -> bool:
        """Returns ``True`` iff ``mutation_hash`` is actively tabu at ``current_generation``."""
        mh = str(mutation_hash).strip()
        if not mh:
            return False
        return mh in self.active_tabu_hashes(current_generation)

    def prioritize_lobes_and_tracks(self, top_k: int = 4) -> List[Dict[str, Any]]:
        """
        Aggregates unresolved failure clusters from Ledger A to guide ``MATRIX_PROPOSER``.

        Failure signatures that subsequently achieved a ``GAIN`` on the same ``(lobe, track)``
        are treated as resolved and excluded from priority ranking.
        """
        k = _validate_non_bool_int(top_k, "top_k", min_value=0)
        if k == 0 or not self._open_entries:
            return []

        # Track the latest generation at which each (lobe, track, failure_signature) achieved GAIN
        resolved_gen: Dict[Tuple[str, str, str], int] = {}
        for entry in self._open_entries:
            if entry.outcome == "GAIN":
                sig_key = (entry.lobe, entry.track, entry.failure_signature)
                prev_g = resolved_gen.get(sig_key, -1)
                if entry.generation > prev_g:
                    resolved_gen[sig_key] = entry.generation

        clusters: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for entry in self._open_entries:
            if entry.outcome == "GAIN":
                continue
            sig_key = (entry.lobe, entry.track, entry.failure_signature)
            if resolved_gen.get(sig_key, -1) >= entry.generation:
                continue

            pair = (entry.lobe, entry.track)
            agg = clusters.get(pair)
            if agg is None:
                agg = {
                    "lobe": entry.lobe,
                    "track": entry.track,
                    "unresolved_count": 0,
                    "regression_count": 0,
                    "neutral_count": 0,
                    "signatures": set(),
                    "rungs": set(),
                    "latest_generation": entry.generation,
                }
                clusters[pair] = agg

            agg["unresolved_count"] += 1
            if entry.outcome in {"REGRESSION", "KILLED"}:
                agg["regression_count"] += 1
            else:
                agg["neutral_count"] += 1
            agg["signatures"].add(entry.failure_signature)
            agg["rungs"].add(entry.rung)
            if entry.generation > agg["latest_generation"]:
                agg["latest_generation"] = entry.generation

        ranked: List[Dict[str, Any]] = []
        for agg in clusters.values():
            distinct_sigs = len(agg["signatures"])
            priority_score = (
                2.0 * agg["regression_count"]
                + 1.0 * agg["neutral_count"]
                + 0.5 * distinct_sigs
            )
            ranked.append(
                {
                    "lobe": agg["lobe"],
                    "track": agg["track"],
                    "priority_score": round(priority_score, 4),
                    "unresolved_count": agg["unresolved_count"],
                    "regression_count": agg["regression_count"],
                    "distinct_signatures": distinct_sigs,
                    "latest_generation": agg["latest_generation"],
                    "rungs": sorted(agg["rungs"]),
                    "sample_signatures": sorted(agg["signatures"])[:5],
                }
            )

        ranked.sort(
            key=lambda item: (
                -item["priority_score"],
                -item["regression_count"],
                -item["unresolved_count"],
                -item["latest_generation"],
                item["lobe"],
                item["track"],
            )
        )
        return ranked[:k]

    # ---- Ledger B: Air-Gapped Scalar-Only Audit (ACCEPT / VAULT ONLY) ----

    def record_blind_audit(self, *, persist: bool = True, **kwargs: Any) -> BlindAuditEntry:
        """
        Records a strictly scalar-only ``ACCEPT`` or ``VAULT`` audit entry into Ledger B.

        Raises ``ValueError`` if ANY forbidden key (``prompt``, ``prompts``, ``task_id``,
        ``task_ids``, ``trace``, ``stack_trace``, ``answer``, ``ground_truth``,
        ``diagnostics``, ``failure_summary``, etc.) or non-whitelisted key is passed,
        or if any string field exceeds ``128`` characters or contains newlines / ``<obs>`` / ``Traceback``.
        """
        _assert_clean_blind_kwargs(kwargs)
        payload = dict(kwargs)
        payload.setdefault("timestamp_utc", _utc_now_iso())

        missing = sorted(_ALLOWED_BLIND_KEYS - set(payload.keys()))
        if missing:
            raise ValueError(f"Missing required Ledger B blind audit field(s): {missing}.")

        entry = BlindAuditEntry(
            timestamp_utc=payload["timestamp_utc"],
            generation=payload["generation"],
            rung=payload["rung"],
            split=payload["split"],
            candidate_id=payload["candidate_id"],
            n00=payload["n00"],
            n01=payload["n01"],
            n10=payload["n10"],
            n11=payload["n11"],
            mid_p=payload["mid_p"],
            delta_score=payload["delta_score"],
            reason_nullspace_kl=payload["reason_nullspace_kl"],
            mtp_kl_spike=payload["mtp_kl_spike"],
            promoted=payload["promoted"],
        )
        self._blind_entries.append(entry)
        if persist:
            self._flush_blind_ledger()
        return entry

    def record_accept_report(
        self,
        *,
        generation: int,
        rung: int,
        candidate_id: str,
        report: AcceptPairedReport,
        persist: bool = True,
    ) -> BlindAuditEntry:
        """Convenience helper converting a redacted ``AcceptPairedReport`` into a Ledger B entry."""
        return self.record_blind_audit(
            persist=persist,
            generation=generation,
            rung=rung,
            split=RsiEvalSplit.ACCEPT.value,
            candidate_id=candidate_id,
            n00=report.n00,
            n01=report.n01,
            n10=report.n10,
            n11=report.n11,
            mid_p=report.mid_p,
            delta_score=report.delta_score,
            reason_nullspace_kl=report.decision.reason_nullspace_kl,
            mtp_kl_spike=report.decision.mtp_kl_spike,
            promoted=report.promoted,
        )

    def summary(self, current_generation: Optional[int] = None) -> Dict[str, Any]:
        """Returns a scalar-only telemetry summary across both ledgers."""
        tabu_count = (
            len(self.active_tabu_hashes(current_generation))
            if current_generation is not None
            else 0
        )
        return {
            "open_entries": len(self._open_entries),
            "blind_entries": len(self._blind_entries),
            "blind_promoted": sum(1 for e in self._blind_entries if e.promoted),
            "active_tabu_count": tabu_count,
        }


__all__ = [
    "BLIND_LEDGER_SPLITS",
    "BlindAuditEntry",
    "ErrorBook",
    "MAX_BLIND_STRING_LEN",
    "OPEN_LEDGER_SPLITS",
    "OpenDiagnosticEntry",
    "TABU_TRIGGER_OUTCOMES",
    "VALID_DIAGNOSTIC_OUTCOMES",
    "compute_failure_signature",
]
