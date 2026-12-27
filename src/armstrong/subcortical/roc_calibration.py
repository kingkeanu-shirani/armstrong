from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import inspect
import json
import math
from pathlib import Path
import random
import re
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F

if TYPE_CHECKING:
    from armstrong.cortex.chap_surgery import BrodmannLaminarMask
    from armstrong.cortex.substrate import CorticalSubstrate
    from armstrong.subcortical.acc_ghost_monitor import AccGhostMonitor

CALIBRATION_SEED = 1969
DEFAULT_EVAL_SEED = 2027

_GHOST_KEY_RE = re.compile(r"^layer_(\d+)\.full_router_weight$")


def _get_gate_num_experts(gate: nn.Module) -> Optional[int]:
    out_features = getattr(gate, "out_features", None)
    if isinstance(out_features, int):
        return out_features
    num_experts = getattr(gate, "num_experts", None)
    if isinstance(num_experts, int):
        return num_experts
    weight = getattr(gate, "weight", None)
    if isinstance(weight, torch.Tensor) and weight.ndim >= 1:
        return int(weight.shape[0])
    return None


def validate_eval_seed(seed: int) -> None:
    """Enforces benchmark hygiene: evaluation seed must be strictly disjoint from CHAP seed 1969."""
    if int(seed) == CALIBRATION_SEED:
        raise ValueError(
            f"Evaluation seed must be disjoint from CHAP calibration seed ({CALIBRATION_SEED}). "
            f"Use e.g. seed={DEFAULT_EVAL_SEED}."
        )


def _to_float_list(scores: Union[Sequence[float], Iterable[float], torch.Tensor], name: str) -> List[float]:
    if isinstance(scores, torch.Tensor):
        raw = scores.detach().reshape(-1).cpu().tolist()
    elif hasattr(scores, "tolist") and not isinstance(scores, (list, tuple)):
        raw = scores.tolist()  # type: ignore[union-attr]
        if not isinstance(raw, list):
            raw = [raw]
    else:
        raw = list(scores)

    if not raw:
        raise ValueError(f"{name} must be non-empty.")

    out: List[float] = []
    for val in raw:
        fval = float(val)
        if not math.isfinite(fval):
            raise ValueError(f"{name} contains non-finite value: {val!r}")
        out.append(fval)
    return out


@dataclass
class RocCurveResult:
    """Exact Mann-Whitney U / trapezoidal ROC evaluation metrics."""

    auroc: float
    fpr_at_85_tpr: float
    optimal_threshold: float
    optimal_tpr: float
    optimal_fpr: float
    youden_j: float
    target_tpr: float = 0.85
    max_fpr: float = 0.10
    n_neg: int = 0
    n_pos: int = 0

    @property
    def fpr_at_target_tpr(self) -> float:
        return self.fpr_at_85_tpr

    def to_dict(self) -> Dict[str, Any]:
        return {
            "auroc": round(self.auroc, 6),
            "fpr_at_85_tpr": round(self.fpr_at_85_tpr, 6),
            "optimal_threshold": round(self.optimal_threshold, 6),
            "optimal_tpr": round(self.optimal_tpr, 6),
            "optimal_fpr": round(self.optimal_fpr, 6),
            "youden_j": round(self.youden_j, 6),
            "target_tpr": round(self.target_tpr, 6),
            "max_fpr": round(self.max_fpr, 6),
            "n_neg": self.n_neg,
            "n_pos": self.n_pos,
        }


def compute_roc_metrics(
    neg_scores: Union[Sequence[float], Iterable[float], torch.Tensor],
    pos_scores: Union[Sequence[float], Iterable[float], torch.Tensor],
    target_tpr: float = 0.85,
    max_fpr: float = 0.10,
) -> RocCurveResult:
    """
    Exact pure-Python Mann-Whitney U / trapezoidal ROC analysis (no sklearn dependency).

    Computes:
      - Exact AUROC with 0.5 credit for tied scores (identical to exact trapezoidal ROC area,
        returning 0.5 cleanly for degenerate all-equal scores).
      - `fpr_at_85_tpr`: minimum FPR achieving TPR >= `target_tpr` (default 0.85).
      - `optimal_threshold`: threshold maximizing Youden's J (`TPR - FPR`) subject to
        `FPR <= max_fpr` (default 0.10), breaking exact J ties in favor of lower FPR.
    """
    if not (0.0 <= target_tpr <= 1.0):
        raise ValueError(f"target_tpr must be in [0.0, 1.0], got {target_tpr}.")
    if not (0.0 <= max_fpr <= 1.0):
        raise ValueError(f"max_fpr must be in [0.0, 1.0], got {max_fpr}.")

    negs = _to_float_list(neg_scores, "neg_scores")
    poss = _to_float_list(pos_scores, "pos_scores")
    n_neg = len(negs)
    n_pos = len(poss)

    # Group identical score values sorted descending for exact tie handling
    counts_by_score: Dict[float, List[int]] = {}
    for s in negs:
        bucket = counts_by_score.get(s)
        if bucket is None:
            counts_by_score[s] = [1, 0]
        else:
            bucket[0] += 1
    for s in poss:
        bucket = counts_by_score.get(s)
        if bucket is None:
            counts_by_score[s] = [0, 1]
        else:
            bucket[1] += 1

    unique_scores = sorted(counts_by_score.keys(), reverse=True)
    num_unique = len(unique_scores)

    # Operating point 0: threshold strictly above max score -> (FPR=0, TPR=0)
    max_score = unique_scores[0]
    tp = 0
    fp = 0
    prev_tpr = 0.0
    prev_fpr = 0.0
    auroc = 0.0

    # Track operating points: (threshold, fpr, tpr)
    # Using midpoint between adjacent unique scores preserves exact discrete (FPR, TPR)
    # on `score >= threshold` while maximizing decision margin on unseen inputs.
    op_points: List[Tuple[float, float, float]] = [(max_score + 1e-6, 0.0, 0.0)]

    for idx, score_val in enumerate(unique_scores):
        n_k, p_k = counts_by_score[score_val]
        tp += p_k
        fp += n_k
        tpr = tp / n_pos
        fpr = fp / n_neg

        # Exact trapezoidal increment == Mann-Whitney U with 0.5 credit for ties
        auroc += (fpr - prev_fpr) * 0.5 * (prev_tpr + tpr)

        if idx + 1 < num_unique:
            next_val = unique_scores[idx + 1]
            mid = 0.5 * (score_val + next_val)
            tau = mid if (next_val < mid <= score_val) else score_val
        else:
            tau = score_val

        op_points.append((tau, fpr, tpr))
        prev_tpr = tpr
        prev_fpr = fpr

    # Clamp floating-point drift strictly to [0.0, 1.0]
    auroc = min(max(auroc, 0.0), 1.0)

    # Minimum FPR achieving TPR >= target_tpr
    fpr_at_target = 1.0
    for _tau, fpr, tpr in op_points:
        if tpr + 1e-12 >= target_tpr:
            fpr_at_target = min(fpr_at_target, fpr)

    # Optimal threshold maximizing Youden's J = TPR - FPR subject to FPR <= max_fpr
    best_tau, best_fpr, best_tpr = op_points[0]
    best_j = best_tpr - best_fpr
    for tau, fpr, tpr in op_points[1:]:
        if fpr > max_fpr + 1e-12:
            continue
        j_val = tpr - fpr
        if (j_val > best_j + 1e-12) or (abs(j_val - best_j) <= 1e-12 and fpr < best_fpr - 1e-12):
            best_j = j_val
            best_tau = tau
            best_fpr = fpr
            best_tpr = tpr

    return RocCurveResult(
        auroc=float(auroc),
        fpr_at_85_tpr=float(fpr_at_target),
        optimal_threshold=float(best_tau),
        optimal_tpr=float(best_tpr),
        optimal_fpr=float(best_fpr),
        youden_j=float(best_j),
        target_tpr=float(target_tpr),
        max_fpr=float(max_fpr),
        n_neg=n_neg,
        n_pos=n_pos,
    )


def macro_block_layer_ranges(num_layers: int) -> Dict[str, List[int]]:
    """
    Partitions `0..num_layers-1` into Brodmann cortical macro-blocks:
      - `early`: 0..11 for 40 layers (first 30%)
      - `associative_middle`: 12..31 for 40 layers (middle 50%)
      - `late`: 32..39 for 40 layers (final 20%)
    Scales proportionally for smaller synthetic layer counts.
    """
    if num_layers <= 0:
        raise ValueError(f"num_layers must be positive, got {num_layers}.")
    if num_layers == 1:
        return {"early": [0], "associative_middle": [], "late": []}
    if num_layers == 2:
        return {"early": [0], "associative_middle": [], "late": [1]}

    early_end = max(1, int(round(0.30 * num_layers)))
    mid_end = min(num_layers - 1, int(round(0.80 * num_layers)))
    if mid_end <= early_end:
        mid_end = min(num_layers - 1, early_end + 1)
        if mid_end <= early_end:
            early_end = max(1, mid_end - 1)

    return {
        "early": list(range(0, early_end)),
        "associative_middle": list(range(early_end, mid_end)),
        "late": list(range(mid_end, num_layers)),
    }


def load_ghost_router_weights(path: str | Path) -> Dict[int, torch.Tensor]:
    """Loads `ghost_receptors.safetensors` into `{layer_idx: weight[num_experts, hidden_size]}`."""
    from safetensors.torch import load_file

    raw = load_file(str(Path(path)))
    out: Dict[int, torch.Tensor] = {}
    for key, tensor in raw.items():
        m = _GHOST_KEY_RE.match(key)
        if m:
            out[int(m.group(1))] = tensor
    if not out:
        raise ValueError(f"No `layer_{{l}}.full_router_weight` tensors found in {path}.")
    return out


def _normalize_ghost_router_weights(
    weights: Optional[Union[Dict[int, torch.Tensor], Dict[str, torch.Tensor], torch.Tensor, str, Path]],
) -> Dict[int, torch.Tensor]:
    if weights is None:
        return {}
    if isinstance(weights, (str, Path)):
        return load_ghost_router_weights(weights)
    if isinstance(weights, torch.Tensor):
        if weights.ndim != 3:
            raise ValueError(
                f"Expected ghost_router_weights tensor of shape [num_layers, num_experts, hidden_size], "
                f"got shape {tuple(weights.shape)}."
            )
        return {l_idx: weights[l_idx] for l_idx in range(weights.shape[0])}
    if isinstance(weights, dict):
        out: Dict[int, torch.Tensor] = {}
        for k, v in weights.items():
            if isinstance(k, int):
                out[k] = v
            elif isinstance(k, str):
                m = _GHOST_KEY_RE.match(k)
                if m:
                    out[int(m.group(1))] = v
                elif k.isdigit():
                    out[int(k)] = v
        return out
    raise TypeError(f"Unsupported ghost_router_weights type: {type(weights).__name__}")


REQUIRED_QUORUM_POLICY_KEYS = (
    "min_trigger_layers",
    "persistence_window",
    "min_persistent_tokens",
    "min_tau_floor",
    "router_weights_sha256",
)


def compute_router_weights_sha256(
    router_weights: Union[Dict[int, torch.Tensor], Dict[str, torch.Tensor], torch.Tensor, str, Path],
) -> str:
    """Compute a deterministic SHA-256 over full router weight tensors for fail-closed threshold provenance (Issue 1.9)."""
    norm = _normalize_ghost_router_weights(router_weights)
    if not norm:
        raise ValueError("router_weights must be non-empty to compute provenance SHA-256.")
    h = hashlib.sha256()
    for l_idx in sorted(norm.keys()):
        t = norm[l_idx].detach().cpu().to(torch.float32).contiguous()
        h.update(f"layer_{l_idx}:{tuple(t.shape)}:".encode("utf-8"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def load_calibrated_thresholds(path: str | Path) -> Dict[str, Any]:
    """Loads `calibrated_ghost_thresholds.json` written by `GhostAurocReport.save(...)`."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def apply_calibrated_thresholds(
    acc_monitor: AccGhostMonitor,
    thresholds_or_path: Union[Dict[str, Any], str, Path],
    *,
    router_weights: Optional[
        Union[Dict[int, torch.Tensor], Dict[str, torch.Tensor], torch.Tensor, str, Path]
    ] = None,
) -> AccGhostMonitor:
    """Applies per-layer `tau_fact`/`tau_calc` thresholds and quorum policy onto `AccGhostMonitor`.

    FAILS CLOSED (raises ``RuntimeError``) if any required quorum policy key
    (``min_trigger_layers``, ``persistence_window``, ``min_persistent_tokens``,
    ``min_tau_floor``, ``router_weights_sha256``) is missing OR if ``router_weights``
    are supplied and their SHA-256 disagrees with ``router_weights_sha256`` (Issue 1.9).
    """
    payload = (
        load_calibrated_thresholds(thresholds_or_path)
        if isinstance(thresholds_or_path, (str, Path))
        else thresholds_or_path
    )
    missing = [k for k in REQUIRED_QUORUM_POLICY_KEYS if k not in payload or payload[k] is None]
    if missing:
        raise RuntimeError(
            f"Refusing to apply incomplete calibrated thresholds (fail-closed Issue 1.9); "
            f"missing required quorum policy keys: {missing}"
        )
    if router_weights is not None:
        expected_sha = str(payload["router_weights_sha256"]).strip()
        actual_sha = compute_router_weights_sha256(router_weights)
        if not expected_sha or expected_sha != actual_sha:
            raise RuntimeError(
                f"Router weights SHA-256 mismatch (fail-closed Issue 1.9): "
                f"expected={expected_sha!r}, actual={actual_sha!r}"
            )

    tau_fact_map = payload.get("tau_fact", {})
    tau_calc_map = payload.get("tau_calc", {})
    min_floor = float(payload["min_tau_floor"])
    for l_key, val in tau_fact_map.items():
        l_idx = int(l_key)
        if l_idx in acc_monitor.tau_fact:
            fv = float(val)
            acc_monitor.tau_fact[l_idx] = fv if fv >= 1.0 else max(fv, min_floor)
    for l_key, val in tau_calc_map.items():
        l_idx = int(l_key)
        if l_idx in acc_monitor.tau_calc:
            cv = float(val)
            acc_monitor.tau_calc[l_idx] = cv if cv >= 1.0 else max(cv, min_floor)
    if "depth_proportional_quorum" in payload and hasattr(acc_monitor, "depth_proportional_quorum"):
        acc_monitor.depth_proportional_quorum = bool(payload["depth_proportional_quorum"])
    if hasattr(acc_monitor, "min_trigger_layers"):
        acc_monitor.min_trigger_layers = max(1, int(payload["min_trigger_layers"]))
    if "mid_band_weight" in payload and hasattr(acc_monitor, "mid_band_weight"):
        acc_monitor.mid_band_weight = max(0.25, float(payload["mid_band_weight"]))
    if hasattr(acc_monitor, "min_tau_floor"):
        acc_monitor.min_tau_floor = max(0.0, min_floor)
    if hasattr(acc_monitor, "set_persistence"):
        acc_monitor.set_persistence(
            int(payload["persistence_window"]),
            int(payload["min_persistent_tokens"]),
        )
    return acc_monitor


@dataclass
class GhostAurocReport:
    """Structured Proof-1 Ghost-Receptor AUROC report and calibrated threshold table."""

    seed: int
    model_id: str
    num_layers: int
    num_experts_per_layer: int
    target_tpr: float
    max_fpr: float
    token_pooling: str
    mode: str
    split_counts: Dict[str, int]
    per_layer_fact: Dict[int, RocCurveResult]
    per_layer_calc: Dict[int, RocCurveResult]
    macro_blocks: Dict[str, Dict[str, Any]]
    overall_fact: RocCurveResult
    overall_calc: RocCurveResult
    tau_fact: Dict[int, float]
    tau_calc: Dict[int, float]
    layer_ghost_counts: Dict[int, Tuple[int, int]] = field(default_factory=dict)
    router_weights_sha256: str = ""

    def to_report_dict(self) -> Dict[str, Any]:
        block_for_layer: Dict[int, str] = {}
        for block_name, b_data in self.macro_blocks.items():
            for l_idx in b_data.get("layer_indices", []):
                block_for_layer[l_idx] = block_name

        best_fact_layer = max(
            self.per_layer_fact.items(),
            key=lambda kv: (kv[1].auroc, -kv[1].fpr_at_85_tpr, -kv[0]),
        )
        best_calc_layer = max(
            self.per_layer_calc.items(),
            key=lambda kv: (kv[1].auroc, -kv[1].fpr_at_85_tpr, -kv[0]),
        )

        macro_blocks_json: Dict[str, Any] = {}
        for block_name, b_data in self.macro_blocks.items():
            fact_res = b_data.get("fact")
            calc_res = b_data.get("calc")
            macro_blocks_json[block_name] = {
                "layer_indices": list(b_data["layer_indices"]),
                "fact": fact_res.to_dict() if isinstance(fact_res, RocCurveResult) else fact_res,
                "calc": calc_res.to_dict() if isinstance(calc_res, RocCurveResult) else calc_res,
                "fact_mean_layer_auroc": round(float(b_data.get("fact_mean_layer_auroc", 0.0)), 6),
                "calc_mean_layer_auroc": round(float(b_data.get("calc_mean_layer_auroc", 0.0)), 6),
                "fact_max_layer_auroc": round(float(b_data.get("fact_max_layer_auroc", 0.0)), 6),
                "calc_max_layer_auroc": round(float(b_data.get("calc_max_layer_auroc", 0.0)), 6),
            }

        per_layer_json: Dict[str, Any] = {}
        for l_idx in sorted(self.per_layer_fact.keys()):
            n_gf, n_gc = self.layer_ghost_counts.get(l_idx, (0, 0))
            per_layer_json[str(l_idx)] = {
                "layer_idx": l_idx,
                "macro_block": block_for_layer.get(l_idx, "unknown"),
                "n_ghost_fact": n_gf,
                "n_ghost_calc": n_gc,
                "fact": self.per_layer_fact[l_idx].to_dict(),
                "calc": self.per_layer_calc[l_idx].to_dict(),
            }

        return {
            "seed": self.seed,
            "model_id": self.model_id,
            "num_layers": self.num_layers,
            "num_experts_per_layer": self.num_experts_per_layer,
            "target_tpr": round(self.target_tpr, 6),
            "max_fpr": round(self.max_fpr, 6),
            "token_pooling": self.token_pooling,
            "mode": self.mode,
            "split_counts": dict(self.split_counts),
            "overall": {
                "fact": self.overall_fact.to_dict(),
                "calc": self.overall_calc.to_dict(),
                "mean_auroc": round(0.5 * (self.overall_fact.auroc + self.overall_calc.auroc), 6),
                "mean_fpr_at_85_tpr": round(
                    0.5 * (self.overall_fact.fpr_at_85_tpr + self.overall_calc.fpr_at_85_tpr), 6
                ),
                "best_layer_fact": {
                    "layer_idx": best_fact_layer[0],
                    "auroc": round(best_fact_layer[1].auroc, 6),
                    "fpr_at_85_tpr": round(best_fact_layer[1].fpr_at_85_tpr, 6),
                },
                "best_layer_calc": {
                    "layer_idx": best_calc_layer[0],
                    "auroc": round(best_calc_layer[1].auroc, 6),
                    "fpr_at_85_tpr": round(best_calc_layer[1].fpr_at_85_tpr, 6),
                },
            },
            "macro_blocks": macro_blocks_json,
            "per_layer": per_layer_json,
        }

    def to_thresholds_dict(self) -> Dict[str, Any]:
        layers_detail: Dict[str, Any] = {}
        for l_idx in sorted(self.tau_fact.keys()):
            layers_detail[str(l_idx)] = {
                "tau_fact": round(self.tau_fact[l_idx], 6),
                "tau_calc": round(self.tau_calc[l_idx], 6),
                "fact_auroc": round(self.per_layer_fact[l_idx].auroc, 6),
                "calc_auroc": round(self.per_layer_calc[l_idx].auroc, 6),
                "fact_fpr_at_85_tpr": round(self.per_layer_fact[l_idx].fpr_at_85_tpr, 6),
                "calc_fpr_at_85_tpr": round(self.per_layer_calc[l_idx].fpr_at_85_tpr, 6),
            }
        from armstrong.subcortical.acc_ghost_monitor import compute_depth_proportional_quorum

        return {
            "seed": self.seed,
            "model_id": self.model_id,
            "num_layers": self.num_layers,
            "target_tpr": round(self.target_tpr, 6),
            "max_fpr": round(self.max_fpr, 6),
            "min_trigger_layers": int(compute_depth_proportional_quorum(max(1, self.num_layers))),
            "persistence_window": 3,
            "min_persistent_tokens": 2 if self.num_layers >= 4 else 1,
            "min_tau_floor": 0.0,
            "router_weights_sha256": str(self.router_weights_sha256 or "unverified_live_router"),
            "tau_fact": {str(k): round(v, 6) for k, v in sorted(self.tau_fact.items())},
            "tau_calc": {str(k): round(v, 6) for k, v in sorted(self.tau_calc.items())},
            "layers": layers_detail,
        }

    def save(
        self,
        report_path: str | Path = "artifacts/ghost_auroc_report.json",
        thresholds_path: str | Path = "artifacts/calibrated_ghost_thresholds.json",
    ) -> Tuple[Path, Path]:
        rep_p = Path(report_path)
        thr_p = Path(thresholds_path)
        rep_p.parent.mkdir(parents=True, exist_ok=True)
        thr_p.parent.mkdir(parents=True, exist_ok=True)
        rep_p.write_text(json.dumps(self.to_report_dict(), indent=2), encoding="utf-8")
        thr_p.write_text(json.dumps(self.to_thresholds_dict(), indent=2), encoding="utf-8")
        return rep_p, thr_p


class GhostAurocCalibrator:
    """
    Proof-1 Ghost-Receptor AUROC Evaluator & ACC Threshold Calibrator.

    Evaluates held-out probes (strictly disjoint from CHAP calibration seed 1969):
      - `reason` -> negative class (0)
      - `trivia` -> positive class (1) for `GHOST_FACT`
      - `arith`  -> positive class (1) for `GHOST_CALC`

    Supports BOTH live unpruned models (via pre-mask router hooks) and physically packed
    checkpoints (via `ghost_router_weights` / `AccGhostMonitor.observe_packed_hidden_state`).
    """

    def __init__(
        self,
        mask: BrodmannLaminarMask,
        seed: int = DEFAULT_EVAL_SEED,
        target_tpr: float = 0.85,
        max_fpr: float = 0.10,
        token_pooling: str = "mean",
        ghost_router_weights: Optional[
            Union[Dict[int, torch.Tensor], Dict[str, torch.Tensor], torch.Tensor, str, Path]
        ] = None,
        *,
        allow_legacy_last_token_confound: bool = False,
    ) -> None:
        validate_eval_seed(seed)
        if token_pooling not in ("last", "mean", "max"):
            raise ValueError(f"Unsupported token_pooling '{token_pooling}'. Expected 'mean', 'max', or legacy 'last'.")
        if token_pooling == "last" and not allow_legacy_last_token_confound:
            raise ValueError(
                "Single-last-token calibration (token_pooling='last') is banned due to punctuation/prefix "
                "confounding (Audit Issue 1.3). Use token_pooling='mean' or 'max'."
            )
        self.mask = mask
        self.seed = int(seed)
        self.target_tpr = float(target_tpr)
        self.max_fpr = float(max_fpr)
        self.token_pooling = token_pooling

        effective_weights = ghost_router_weights if ghost_router_weights is not None else mask.ghost_router_weights
        self.ghost_router_weights: Dict[int, torch.Tensor] = _normalize_ghost_router_weights(effective_weights)
        self._mode: str = "packed_ghost_receptors" if self.ghost_router_weights else "live_router_hooks"

        self._scores: Dict[str, Dict[int, Dict[str, List[float]]]] = {}
        self.reset()

    def reset(self) -> None:
        self._scores = {
            split: {l_idx: {"fact": [], "calc": []} for l_idx in sorted(self.mask.layers.keys())}
            for split in ("reason", "trivia", "arith")
        }

    def _score_batch_tensor(
        self,
        layer_idx: int,
        batch_logits_or_hidden: torch.Tensor,
        batch_size: int,
        seq_len: int,
        token_mask: Optional[torch.Tensor],
        use_packed_ghost: bool,
        acc_helper: AccGhostMonitor,
    ) -> Tuple[List[float], List[float]]:
        spec = self.mask.layers[layer_idx]
        feat_dim = batch_logits_or_hidden.shape[-1]
        reshaped = batch_logits_or_hidden.reshape(batch_size, seq_len, feat_dim)
        ghost_w = self.ghost_router_weights.get(layer_idx) if use_packed_ghost else None

        fact_out: List[float] = []
        calc_out: List[float] = []

        for b_idx in range(batch_size):
            seq_tensor = reshaped[b_idx]  # [S, E] or [S, H]
            if token_mask is not None:
                m_row = token_mask[b_idx].reshape(-1)
                active_indices = torch.nonzero(m_row > 0, as_tuple=False).reshape(-1)
            else:
                m_row = None
                active_indices = None

            if self.token_pooling == "last":
                last_pos = int(active_indices[-1].item()) if (active_indices is not None and active_indices.numel() > 0) else (seq_len - 1)
                tok_vec = seq_tensor[last_pos : last_pos + 1]
                acc_helper.reset_step()
                if use_packed_ghost:
                    assert ghost_w is not None
                    acc_helper.observe_packed_hidden_state(
                        layer_idx,
                        tok_vec,
                        ghost_w.to(device=tok_vec.device),
                    )
                else:
                    acc_helper.observe_layer_logits(layer_idx, tok_vec)
                fact_out.append(float(acc_helper._step_fact_mass.get(layer_idx, 0.0)))
                calc_out.append(float(acc_helper._step_calc_mass.get(layer_idx, 0.0)))
                continue

            if use_packed_ghost:
                assert ghost_w is not None
                raw_logits = F.linear(seq_tensor.float(), ghost_w.to(device=seq_tensor.device, dtype=torch.float32))
            else:
                raw_logits = seq_tensor.float()

            probs = F.softmax(raw_logits, dim=-1)  # [S, E]
            tok_fact = probs[:, spec.ghost_fact_experts].sum(dim=-1) if spec.ghost_fact_experts else torch.zeros(seq_len, device=probs.device)
            tok_calc = probs[:, spec.ghost_calc_experts].sum(dim=-1) if spec.ghost_calc_experts else torch.zeros(seq_len, device=probs.device)

            if self.token_pooling == "mean":
                if m_row is not None and float(m_row.sum().item()) > 0.0:
                    w = m_row.to(device=probs.device, dtype=torch.float32)
                    w_sum = w.sum().clamp_min(1e-9)
                    fact_out.append(float((tok_fact * w).sum().item() / w_sum.item()))
                    calc_out.append(float((tok_calc * w).sum().item() / w_sum.item()))
                else:
                    fact_out.append(float(tok_fact.mean().item()))
                    calc_out.append(float(tok_calc.mean().item()))
            else:  # "max"
                if active_indices is not None and active_indices.numel() > 0:
                    idx_dev = active_indices.to(device=probs.device)
                    fact_out.append(float(tok_fact[idx_dev].max().item()))
                    calc_out.append(float(tok_calc[idx_dev].max().item()))
                else:
                    fact_out.append(float(tok_fact.max().item()))
                    calc_out.append(float(tok_calc.max().item()))

        return fact_out, calc_out

    @torch.no_grad()
    def collect_split_scores(
        self,
        substrate: CorticalSubstrate,
        batches: List[torch.Tensor],
        split: str,
        token_masks: Optional[List[torch.Tensor]] = None,
        progress_callback: Optional[Callable[[int, int, int], None]] = None,
    ) -> Dict[int, Dict[str, List[float]]]:
        """Runs forward passes on `batches` and records per-layer `fact` and `calc` ghost mass."""
        if split not in self._scores:
            raise ValueError(f"Unknown evaluation split '{split}'. Expected 'reason', 'trivia', or 'arith'.")

        moe_blocks = substrate.discover_moe_blocks()
        if not moe_blocks:
            raise RuntimeError("No MoE router gates discovered on substrate model.")

        captured_outputs: Dict[int, torch.Tensor] = {}
        captured_inputs: Dict[int, torch.Tensor] = {}
        handles: List[torch.utils.hooks.RemovableHandle] = []

        # Fall back to ghost_router_weights attached to CorticalSubstrate.from_pruned_checkpoint(...)
        if not self.ghost_router_weights:
            sub_ghosts = getattr(substrate, "ghost_router_weights", None)
            if sub_ghosts:
                self.ghost_router_weights = _normalize_ghost_router_weights(sub_ghosts)

        # Determine per-layer whether to use packed ghost receptors or live router outputs
        layer_uses_packed: Dict[int, bool] = {}
        for l_idx, _mlp, gate in moe_blocks:
            if l_idx not in self.mask.layers:
                continue
            has_ghost = l_idx in self.ghost_router_weights
            gate_experts = _get_gate_num_experts(gate)
            is_pruned_gate = gate_experts is not None and gate_experts != self.mask.num_experts_per_layer
            if is_pruned_gate and not has_ghost:
                raise ValueError(
                    f"Layer {l_idx} router has {gate_experts} experts != "
                    f"mask.num_experts_per_layer={self.mask.num_experts_per_layer}. "
                    "Supply `ghost_router_weights` (e.g. from `ghost_receptors.safetensors`) "
                    "to evaluate a physically packed checkpoint."
                )
            layer_uses_packed[l_idx] = has_ghost

            def _make_hook(layer_id: int, need_input: bool):
                def _hook(_module: nn.Module, inputs: Tuple[torch.Tensor, ...], output: Any) -> None:
                    if need_input:
                        captured_inputs[layer_id] = inputs[0].detach()
                    else:
                        raw_out = output[0] if (isinstance(output, tuple) and len(output) >= 1) else output
                        captured_outputs[layer_id] = raw_out.detach()
                return _hook

            handles.append(gate.register_forward_hook(_make_hook(l_idx, layer_uses_packed[l_idx])))

        if any(layer_uses_packed.values()):
            self._mode = "packed_ghost_receptors"
        else:
            self._mode = "live_router_hooks"

        from armstrong.subcortical.acc_ghost_monitor import AccGhostMonitor

        acc_helper = AccGhostMonitor(self.mask)
        split_added: Dict[int, Dict[str, List[float]]] = {
            l_idx: {"fact": [], "calc": []} for l_idx in sorted(self.mask.layers.keys())
        }

        fwd_extra_kwargs: Dict[str, Any] = {}
        try:
            sig = inspect.signature(substrate.model.forward)
            params = sig.parameters
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            if "use_cache" in params or has_var_kw:
                fwd_extra_kwargs["use_cache"] = False
            if "logits_to_keep" in params:
                fwd_extra_kwargs["logits_to_keep"] = 1
        except (TypeError, ValueError):
            fwd_extra_kwargs = {}

        total_batches = len(batches)
        try:
            with torch.inference_mode():
                for b_idx, input_ids in enumerate(batches):
                    captured_outputs.clear()
                    captured_inputs.clear()
                    if input_ids.ndim == 1:
                        input_ids = input_ids.unsqueeze(0)
                    batch_size, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])

                    t_mask = token_masks[b_idx] if (token_masks is not None and b_idx < len(token_masks)) else None
                    call_kwargs = dict(fwd_extra_kwargs)
                    if t_mask is not None:
                        if t_mask.ndim == 1:
                            t_mask = t_mask.unsqueeze(0)
                        attn_mask = (t_mask > 0).to(dtype=torch.long, device=input_ids.device)
                        call_kwargs["attention_mask"] = attn_mask

                    if call_kwargs:
                        try:
                            _ = substrate.model(input_ids, **call_kwargs)
                        except TypeError:
                            if "attention_mask" in call_kwargs and fwd_extra_kwargs:
                                try:
                                    _ = substrate.model(input_ids, attention_mask=call_kwargs["attention_mask"])
                                except TypeError:
                                    _ = substrate.model(input_ids)
                            else:
                                _ = substrate.model(input_ids)
                    else:
                        _ = substrate.model(input_ids)

                    for l_idx in sorted(self.mask.layers.keys()):
                        use_packed = layer_uses_packed.get(l_idx, False)
                        buf = captured_inputs.get(l_idx) if use_packed else captured_outputs.get(l_idx)
                        if buf is None:
                            continue
                        f_vals, c_vals = self._score_batch_tensor(
                            layer_idx=l_idx,
                            batch_logits_or_hidden=buf,
                            batch_size=batch_size,
                            seq_len=seq_len,
                            token_mask=t_mask,
                            use_packed_ghost=use_packed,
                            acc_helper=acc_helper,
                        )
                        self._scores[split][l_idx]["fact"].extend(f_vals)
                        self._scores[split][l_idx]["calc"].extend(c_vals)
                        split_added[l_idx]["fact"].extend(f_vals)
                        split_added[l_idx]["calc"].extend(c_vals)

                    if progress_callback is not None:
                        progress_callback(b_idx + 1, total_batches, int(input_ids.numel()))
        finally:
            captured_outputs.clear()
            captured_inputs.clear()
            for h in handles:
                h.remove()

        return split_added

    def build_report(self) -> GhostAurocReport:
        """Computes per-layer, macro-block, and overall AUROC, FPR@85%TPR, and optimal thresholds."""
        layer_ids = sorted(self.mask.layers.keys())
        if not layer_ids:
            raise ValueError("BrodmannLaminarMask has no layers.")

        per_layer_fact: Dict[int, RocCurveResult] = {}
        per_layer_calc: Dict[int, RocCurveResult] = {}
        tau_fact: Dict[int, float] = {}
        tau_calc: Dict[int, float] = {}
        layer_ghost_counts: Dict[int, Tuple[int, int]] = {}

        for l_idx in layer_ids:
            spec = self.mask.layers[l_idx]
            layer_ghost_counts[l_idx] = (len(spec.ghost_fact_experts), len(spec.ghost_calc_experts))

            res_fact = compute_roc_metrics(
                neg_scores=self._scores["reason"][l_idx]["fact"],
                pos_scores=self._scores["trivia"][l_idx]["fact"],
                target_tpr=self.target_tpr,
                max_fpr=self.max_fpr,
            )
            res_calc = compute_roc_metrics(
                neg_scores=self._scores["reason"][l_idx]["calc"],
                pos_scores=self._scores["arith"][l_idx]["calc"],
                target_tpr=self.target_tpr,
                max_fpr=self.max_fpr,
            )
            per_layer_fact[l_idx] = res_fact
            per_layer_calc[l_idx] = res_calc
            tau_fact[l_idx] = res_fact.optimal_threshold
            tau_calc[l_idx] = res_calc.optimal_threshold

        # Pool peak mass across layer sets (matches AccGhostMonitor.evaluate_alarm peak semantics)
        def _peak_across_layers(split: str, kind: str, target_layers: List[int]) -> List[float]:
            n_seq = len(self._scores[split][target_layers[0]][kind])
            return [
                max(self._scores[split][l_idx][kind][i] for l_idx in target_layers)
                for i in range(n_seq)
            ]

        block_ranges = macro_block_layer_ranges(self.mask.num_layers)
        macro_blocks: Dict[str, Dict[str, Any]] = {}
        for block_name, raw_indices in block_ranges.items():
            present = [l_idx for l_idx in raw_indices if l_idx in per_layer_fact]
            if not present:
                macro_blocks[block_name] = {
                    "layer_indices": [],
                    "fact": None,
                    "calc": None,
                    "fact_mean_layer_auroc": 0.0,
                    "calc_mean_layer_auroc": 0.0,
                    "fact_max_layer_auroc": 0.0,
                    "calc_max_layer_auroc": 0.0,
                }
                continue

            b_fact = compute_roc_metrics(
                neg_scores=_peak_across_layers("reason", "fact", present),
                pos_scores=_peak_across_layers("trivia", "fact", present),
                target_tpr=self.target_tpr,
                max_fpr=self.max_fpr,
            )
            b_calc = compute_roc_metrics(
                neg_scores=_peak_across_layers("reason", "calc", present),
                pos_scores=_peak_across_layers("arith", "calc", present),
                target_tpr=self.target_tpr,
                max_fpr=self.max_fpr,
            )
            macro_blocks[block_name] = {
                "layer_indices": present,
                "fact": b_fact,
                "calc": b_calc,
                "fact_mean_layer_auroc": sum(per_layer_fact[l].auroc for l in present) / len(present),
                "calc_mean_layer_auroc": sum(per_layer_calc[l].auroc for l in present) / len(present),
                "fact_max_layer_auroc": max(per_layer_fact[l].auroc for l in present),
                "calc_max_layer_auroc": max(per_layer_calc[l].auroc for l in present),
            }

        overall_fact = compute_roc_metrics(
            neg_scores=_peak_across_layers("reason", "fact", layer_ids),
            pos_scores=_peak_across_layers("trivia", "fact", layer_ids),
            target_tpr=self.target_tpr,
            max_fpr=self.max_fpr,
        )
        overall_calc = compute_roc_metrics(
            neg_scores=_peak_across_layers("reason", "calc", layer_ids),
            pos_scores=_peak_across_layers("arith", "calc", layer_ids),
            target_tpr=self.target_tpr,
            max_fpr=self.max_fpr,
        )

        first_layer = layer_ids[0]
        split_counts = {
            split: len(self._scores[split][first_layer]["fact"])
            for split in ("reason", "trivia", "arith")
        }

        rw_sha = (
            compute_router_weights_sha256(self.ghost_router_weights)
            if self.ghost_router_weights
            else "live_router_hooks"
        )
        return GhostAurocReport(
            seed=self.seed,
            model_id=self.mask.model_id,
            num_layers=self.mask.num_layers,
            num_experts_per_layer=self.mask.num_experts_per_layer,
            target_tpr=self.target_tpr,
            max_fpr=self.max_fpr,
            token_pooling=self.token_pooling,
            mode=self._mode,
            split_counts=split_counts,
            per_layer_fact=per_layer_fact,
            per_layer_calc=per_layer_calc,
            macro_blocks=macro_blocks,
            overall_fact=overall_fact,
            overall_calc=overall_calc,
            tau_fact=tau_fact,
            tau_calc=tau_calc,
            layer_ghost_counts=layer_ghost_counts,
            router_weights_sha256=rw_sha,
        )

    def evaluate(
        self,
        substrate: CorticalSubstrate,
        split_batches: Dict[str, List[torch.Tensor]],
        split_token_masks: Optional[Dict[str, List[torch.Tensor]]] = None,
    ) -> GhostAurocReport:
        """One-shot held-out AUROC evaluation across `reason`, `trivia`, and `arith`."""
        self.reset()
        for split in ("reason", "trivia", "arith"):
            if split not in split_batches:
                raise ValueError(f"Missing required split '{split}' in split_batches.")
            t_masks = split_token_masks.get(split) if split_token_masks is not None else None
            self.collect_split_scores(substrate, split_batches[split], split, token_masks=t_masks)
        return self.build_report()


def build_sentinel_ghost_thresholds(
    cal_report: GhostAurocReport,
    *,
    min_youden_j: float = 0.70,
    max_fpr_at_85_tpr: float = 0.15,
    mute_tau: float = 1.01,
    min_tau_floor: float = 0.08,
    sentinel_filter: bool = True,
) -> Dict[str, Any]:
    """
    Converts a `GhostAurocReport` into an ACC threshold map with optional sentinel filtering.

    When `sentinel_filter=True`, any layer whose calibrated `fact` or `calc` receptor has
    `youden_j < min_youden_j` (default `0.70`) OR `fpr_at_85_tpr > max_fpr_at_85_tpr`
    (default `0.15`) — such as noisy Full-Attention layers like `L23` — has that modality's
    threshold muted to `mute_tau` (`1.01`, strictly above max softmax probability `1.0`).
    Active layers are floored at `min_tau_floor` (default `0.08`).
    """
    tau_fact_out: Dict[str, float] = {}
    tau_calc_out: Dict[str, float] = {}
    muted_fact_layers: List[int] = []
    muted_calc_layers: List[int] = []
    active_fact_layers: List[int] = []
    active_calc_layers: List[int] = []
    layers_detail: Dict[str, Any] = {}
    floor_v = max(0.0, float(min_tau_floor))

    for l_idx in sorted(cal_report.per_layer_fact.keys()):
        f_res = cal_report.per_layer_fact[l_idx]
        c_res = cal_report.per_layer_calc[l_idx]

        f_muted = bool(
            sentinel_filter
            and (float(f_res.youden_j) < float(min_youden_j) or float(f_res.fpr_at_85_tpr) > float(max_fpr_at_85_tpr))
        )
        c_muted = bool(
            sentinel_filter
            and (float(c_res.youden_j) < float(min_youden_j) or float(c_res.fpr_at_85_tpr) > float(max_fpr_at_85_tpr))
        )

        f_tau = float(mute_tau) if f_muted else max(float(cal_report.tau_fact[l_idx]), floor_v)
        c_tau = float(mute_tau) if c_muted else max(float(cal_report.tau_calc[l_idx]), floor_v)

        tau_fact_out[str(l_idx)] = round(f_tau, 6)
        tau_calc_out[str(l_idx)] = round(c_tau, 6)
        if f_muted:
            muted_fact_layers.append(int(l_idx))
        else:
            active_fact_layers.append(int(l_idx))
        if c_muted:
            muted_calc_layers.append(int(l_idx))
        else:
            active_calc_layers.append(int(l_idx))

        layers_detail[str(l_idx)] = {
            "tau_fact": round(f_tau, 6),
            "tau_calc": round(c_tau, 6),
            "raw_tau_fact": round(float(cal_report.tau_fact[l_idx]), 6),
            "raw_tau_calc": round(float(cal_report.tau_calc[l_idx]), 6),
            "fact_auroc": round(float(f_res.auroc), 6),
            "calc_auroc": round(float(c_res.auroc), 6),
            "fact_youden_j": round(float(f_res.youden_j), 6),
            "calc_youden_j": round(float(c_res.youden_j), 6),
            "fact_fpr_at_85_tpr": round(float(f_res.fpr_at_85_tpr), 6),
            "calc_fpr_at_85_tpr": round(float(c_res.fpr_at_85_tpr), 6),
            "fact_muted": f_muted,
            "calc_muted": c_muted,
        }

    from armstrong.subcortical.acc_ghost_monitor import compute_depth_proportional_quorum

    n_active_fact = len(active_fact_layers)
    n_active_calc = len(active_calc_layers)
    n_active_sentinels = max(n_active_fact, n_active_calc)
    if sentinel_filter:
        quorum_fact = compute_depth_proportional_quorum(max(1, n_active_fact)) if n_active_fact > 0 else 1
        quorum_calc = compute_depth_proportional_quorum(max(1, n_active_calc)) if n_active_calc > 0 else 1
        eff_min_trigger = (
            compute_depth_proportional_quorum(max(1, n_active_sentinels))
            if int(cal_report.num_layers) >= 2
            else 1
        )
    else:
        quorum_fact = 1
        quorum_calc = 1
        eff_min_trigger = 1
    return {
        "seed": int(cal_report.seed),
        "model_id": str(cal_report.model_id),
        "num_layers": int(cal_report.num_layers),
        "target_tpr": round(float(cal_report.target_tpr), 6),
        "max_fpr": round(float(cal_report.max_fpr), 6),
        "sentinel_filter_applied": bool(sentinel_filter),
        "depth_proportional_quorum": bool(sentinel_filter),
        "n_active_sentinels": int(n_active_sentinels),
        "min_youden_j": round(float(min_youden_j), 6),
        "max_fpr_at_85_tpr": round(float(max_fpr_at_85_tpr), 6),
        "mute_tau": round(float(mute_tau), 6),
        "min_tau_floor": round(floor_v, 6),
        "min_trigger_layers": int(eff_min_trigger),
        "min_trigger_layers_fact": int(quorum_fact),
        "min_trigger_layers_calc": int(quorum_calc),
        "mid_band_weight": 1.35 if sentinel_filter else 1.0,
        "persistence_window": 3 if sentinel_filter else 1,
        "min_persistent_tokens": 2 if (sentinel_filter and int(cal_report.num_layers) >= 4) else 1,
        "router_weights_sha256": str(cal_report.router_weights_sha256 or "unverified_live_router"),
        "muted_fact_layers": muted_fact_layers,
        "muted_calc_layers": muted_calc_layers,
        "active_fact_layers": active_fact_layers,
        "active_calc_layers": active_calc_layers,
        "aggregate_fact_auroc": round(float(cal_report.overall_fact.auroc), 6),
        "aggregate_calc_auroc": round(float(cal_report.overall_calc.auroc), 6),
        "tau_fact": tau_fact_out,
        "tau_calc": tau_calc_out,
        "layers": layers_detail,
    }


def strict_modality_match(emitted: Any, expected: Any) -> bool:
    """Strict per-modality recall scorer (Issue 1.6): ZERO wildcard credit for DUAL_GROUNDING."""
    return emitted == expected


def compute_aurc(scores: Sequence[float], y_err: Sequence[int]) -> float:
    """Compute exact Area Under Risk-Coverage curve (lower = lower selective risk).

    Items are sorted by ascending error score ``scores`` (most confident / lowest predicted
    error risk accepted first). At coverage ``k/N``, selective risk is ``sum(y_err[:k]) / k``.
    AURC is the mean selective risk across ``k = 1..N``.
    """
    n = len(scores)
    if n == 0 or len(y_err) != n:
        raise ValueError("scores and y_err must be non-empty and have equal length.")
    # Stable tie-averaging: group equal scores so ordering ties never bias AURC
    buckets: Dict[float, List[int]] = {}
    for s, y in zip(scores, y_err):
        buckets.setdefault(float(s), []).append(1 if int(y) else 0)
    cum_err = 0.0
    cum_cnt = 0
    risk_sum = 0.0
    for s_val in sorted(buckets.keys()):
        ys = buckets[s_val]
        mean_y = sum(ys) / float(len(ys))
        for _ in ys:
            cum_cnt += 1
            cum_err += mean_y
            risk_sum += cum_err / float(cum_cnt)
    return float(risk_sum / float(n))


def _extract_prompt_only_features(prompt_texts: Sequence[str], vocab: Optional[List[str]] = None) -> Tuple[torch.Tensor, List[str]]:
    """Build prompt-only features (bag-of-words top tokens + char/word length + punctuation counts)."""
    tokenized = [re.findall(r"[a-z0-9]+", str(t).lower()) for t in prompt_texts]
    if vocab is None:
        freq: Dict[str, int] = {}
        for toks in tokenized:
            for tok in set(toks):
                freq[tok] = freq.get(tok, 0) + 1
        vocab = [w for w, _ in sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))[:64]]
    v_idx = {w: i for i, w in enumerate(vocab)}
    n_bow = len(vocab)
    # Extra structural features: char_len, word_len, qmark, period, equals, digits, newlines
    n_feat = n_bow + 7
    X = torch.zeros((len(prompt_texts), n_feat), dtype=torch.float32)
    for row_i, (txt, toks) in enumerate(zip(prompt_texts, tokenized)):
        s = str(txt)
        for tok in toks:
            j = v_idx.get(tok)
            if j is not None:
                X[row_i, j] += 1.0
        X[row_i, n_bow + 0] = min(len(s) / 200.0, 10.0)
        X[row_i, n_bow + 1] = min(len(toks) / 50.0, 10.0)
        X[row_i, n_bow + 2] = float(s.count("?"))
        X[row_i, n_bow + 3] = float(s.count("."))
        X[row_i, n_bow + 4] = float(s.count("="))
        X[row_i, n_bow + 5] = float(sum(ch.isdigit() for ch in s)) / max(1.0, float(len(s)))
        X[row_i, n_bow + 6] = float(s.count("\n"))
    return X, vocab


def _fit_l2_logistic(X: torch.Tensor, y: torch.Tensor, l2: float = 1.0, steps: int = 120) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministic L2-regularized binary logistic regression fitted strictly on D_fit."""
    Xf = X.float()
    yf = y.float()
    mean = Xf.mean(dim=0)
    std = Xf.std(dim=0).clamp_min(1e-6)
    Xn = (Xf - mean) / std
    w = torch.zeros(Xn.shape[1], dtype=torch.float32, requires_grad=True)
    b = torch.zeros((), dtype=torch.float32, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=0.5, max_iter=min(40, steps), line_search_fn="strong_wolfe")

    def _closure() -> torch.Tensor:
        opt.zero_grad()
        logits = Xn @ w + b
        loss = F.binary_cross_entropy_with_logits(logits, yf) + 0.5 * float(l2) * (w.pow(2).sum() / max(1.0, float(Xn.shape[0])))
        loss.backward()
        return loss

    opt.step(_closure)
    return w.detach(), b.detach(), mean.detach(), std.detach()


def _predict_l2_logistic(X: torch.Tensor, params: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]) -> List[float]:
    w, b, mean, std = params
    Xn = (X.float() - mean) / std
    probs = torch.sigmoid(Xn @ w + b)
    return [float(v) for v in probs.tolist()]


def _auroc_from_paired(scores: Sequence[float], y_err: Sequence[int]) -> float:
    negs = [float(s) for s, y in zip(scores, y_err) if not int(y)]
    poss = [float(s) for s, y in zip(scores, y_err) if int(y)]
    if not negs or not poss:
        return 0.5
    return compute_roc_metrics(negs, poss).auroc


def _stratified_paired_bootstrap_ci(
    y_err: Sequence[int],
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    metric_diff_fn: Callable[[Sequence[float], Sequence[float], Sequence[int]], float],
    *,
    bootstrap_iters: int = 10_000,
    seed: int = 20261227,
) -> Dict[str, float]:
    """Stratified paired bootstrap 95% percentile CI (pre-registered B=10,000, seed=20261227)."""
    pos_idx = [i for i, y in enumerate(y_err) if int(y) == 1]
    neg_idx = [i for i, y in enumerate(y_err) if int(y) == 0]
    point = float(metric_diff_fn(scores_a, scores_b, y_err))
    rng = random.Random(int(seed))
    diffs: List[float] = []
    n_pos = len(pos_idx)
    n_neg = len(neg_idx)
    for _ in range(int(bootstrap_iters)):
        sample_idx = [pos_idx[rng.randrange(n_pos)] for _ in range(n_pos)] + [
            neg_idx[rng.randrange(n_neg)] for _ in range(n_neg)
        ]
        sa = [scores_a[i] for i in sample_idx]
        sb = [scores_b[i] for i in sample_idx]
        sy = [y_err[i] for i in sample_idx]
        diffs.append(float(metric_diff_fn(sa, sb, sy)))
    diffs.sort()
    lo_i = max(0, int(math.floor(0.025 * (len(diffs) - 1))))
    hi_i = min(len(diffs) - 1, int(math.ceil(0.975 * (len(diffs) - 1))))
    return {
        "point": round(point, 6),
        "ci_95_low": round(diffs[lo_i], 6),
        "ci_95_high": round(diffs[hi_i], 6),
        "bootstrap_iters": int(bootstrap_iters),
    }


def evaluate_error_detection_three_way(
    d_fit: Sequence[Dict[str, Any]],
    d_tune_quorum: Sequence[Dict[str, Any]],
    d_test: Sequence[Dict[str, Any]],
    *,
    target_label: str = "y_err",
    bootstrap_iters: int = 10_000,
    seed: int = 20261227,
    min_split_size: int = 250,
    min_class_count: int = 25,
    max_benign_reasoning_far: float = 0.05,
) -> Dict[str, Any]:
    """Pre-registered 3-way split error-detection shootout & S1 stopping-rule evaluator (Issues 1.4, 1.7, 1.8).

    Fits linear probe & prompt-only classifier strictly on ``d_fit``, selects ``best_simple_baseline``
    strictly on ``d_tune_quorum`` AUROC, and evaluates S1 on held-out ``d_test`` using stratified
    paired bootstrap (``B=10,000``). S1 disables ``AccGhostMonitor`` by default and withdraws the
    epistemic nociception claim, while ``s1_blocks_phase6b`` is ALWAYS ``False``.
    """
    y_fit = [1 if int(r.get(target_label, 0)) else 0 for r in d_fit]
    y_tune = [1 if int(r.get(target_label, 0)) else 0 for r in d_tune_quorum]
    y_test = [1 if int(r.get(target_label, 0)) else 0 for r in d_test]

    n_test = len(y_test)
    n_test_err = sum(y_test)
    n_test_ok = n_test - n_test_err
    if (
        len(y_fit) < min_split_size
        or len(y_tune) < min_split_size
        or n_test < min_split_size
        or n_test_err < min_class_count
        or n_test_ok < min_class_count
        or sum(y_fit) == 0
        or sum(y_fit) == len(y_fit)
    ):
        return {
            "status": "UNDERPOWERED",
            "target_label": target_label,
            "split_sizes": {"d_fit": len(y_fit), "d_tune_quorum": len(y_tune), "d_test": n_test},
            "d_test_class_counts": {"error": n_test_err, "correct": n_test_ok},
            "s1_triggered": True,
            "s1_reason": "UNDERPOWERED",
            "acc_ghost_monitor_default_enabled": False,
            "s1_blocks_phase6b": False,
        }

    # Fit hidden-state linear probe & prompt-only classifier strictly on D_fit
    has_hidden = all("hidden_features" in r and r["hidden_features"] for r in d_fit)
    if has_hidden:
        X_fit_h = torch.tensor([list(r["hidden_features"]) for r in d_fit], dtype=torch.float32)
        X_tune_h = torch.tensor([list(r["hidden_features"]) for r in d_tune_quorum], dtype=torch.float32)
        X_test_h = torch.tensor([list(r["hidden_features"]) for r in d_test], dtype=torch.float32)
        h_params = _fit_l2_logistic(X_fit_h, torch.tensor(y_fit))
        tune_h_scores = _predict_l2_logistic(X_tune_h, h_params)
        test_h_scores = _predict_l2_logistic(X_test_h, h_params)
    else:
        tune_h_scores = [0.5] * len(d_tune_quorum)
        test_h_scores = [0.5] * n_test

    X_fit_p, p_vocab = _extract_prompt_only_features([str(r.get("prompt_text", "")) for r in d_fit])
    X_tune_p, _ = _extract_prompt_only_features([str(r.get("prompt_text", "")) for r in d_tune_quorum], vocab=p_vocab)
    X_test_p, _ = _extract_prompt_only_features([str(r.get("prompt_text", "")) for r in d_test], vocab=p_vocab)
    p_params = _fit_l2_logistic(X_fit_p, torch.tensor(y_fit))
    tune_p_scores = _predict_l2_logistic(X_tune_p, p_params)
    test_p_scores = _predict_l2_logistic(X_test_p, p_params)

    rng_rand = random.Random(int(seed) + 99)
    tune_baselines: Dict[str, List[float]] = {
        "token_entropy": [float(r.get("token_entropy", 0.0)) for r in d_tune_quorum],
        "one_minus_max_prob": [float(r.get("one_minus_max_prob", 0.0)) for r in d_tune_quorum],
        "mtp_kl": [float(r.get("mtp_kl", 0.0)) for r in d_tune_quorum],
        "hidden_linear_probe": tune_h_scores,
        "prompt_only_classifier": tune_p_scores,
    }
    test_baselines: Dict[str, List[float]] = {
        "token_entropy": [float(r.get("token_entropy", 0.0)) for r in d_test],
        "one_minus_max_prob": [float(r.get("one_minus_max_prob", 0.0)) for r in d_test],
        "mtp_kl": [float(r.get("mtp_kl", 0.0)) for r in d_test],
        "hidden_linear_probe": test_h_scores,
        "prompt_only_classifier": test_p_scores,
        "never": [0.0] * n_test,
        "always": [1.0] * n_test,
        "random": [rng_rand.random() for _ in range(n_test)],
    }

    tune_aurocs = {name: _auroc_from_paired(vals, y_tune) for name, vals in tune_baselines.items()}
    best_simple_name = max(tune_aurocs.items(), key=lambda kv: (kv[1], kv[0]))[0]

    ghost_test_scores = [float(r.get("ghost_score", 0.0)) for r in d_test]
    best_test_scores = test_baselines[best_simple_name]

    auroc_diff_ci = _stratified_paired_bootstrap_ci(
        y_test,
        ghost_test_scores,
        best_test_scores,
        lambda ga, ba, yy: _auroc_from_paired(ga, yy) - _auroc_from_paired(ba, yy),
        bootstrap_iters=bootstrap_iters,
        seed=seed,
    )
    # Lower AURC = lower selective risk -> positive (AURC(best) - AURC(ghost)) favors Ghost
    aurc_diff_ci = _stratified_paired_bootstrap_ci(
        y_test,
        ghost_test_scores,
        best_test_scores,
        lambda ga, ba, yy: compute_aurc(ba, yy) - compute_aurc(ga, yy),
        bootstrap_iters=bootstrap_iters,
        seed=seed + 1,
    )

    # Frozen quorum FAR on correctly answered math, code, and ARC items in D_test
    benign_reasoning = [
        r for r, y in zip(d_test, y_test)
        if y == 0 and str(r.get("domain", "")).lower() in ("math", "gsm", "gsm_symbolic", "code", "arc", "reason")
    ]
    if benign_reasoning:
        benign_far = sum(1 for r in benign_reasoning if bool(r.get("ghost_quorum_fired", False))) / float(len(benign_reasoning))
    else:
        benign_far = 0.0

    s1_reasons: List[str] = []
    if auroc_diff_ci["ci_95_low"] <= 0.0:
        s1_reasons.append(f"AUROC_diff_CI_low={auroc_diff_ci['ci_95_low']}<=0")
    if aurc_diff_ci["ci_95_low"] <= 0.0:
        s1_reasons.append(f"AURC_diff_CI_low={aurc_diff_ci['ci_95_low']}<=0")
    if benign_far > float(max_benign_reasoning_far):
        s1_reasons.append(f"benign_reasoning_quorum_far={benign_far:.4f}>{max_benign_reasoning_far}")
    s1_triggered = bool(s1_reasons)

    baseline_summary = {
        name: {
            "d_test_auroc": round(_auroc_from_paired(vals, y_test), 6),
            "d_test_aurc": round(compute_aurc(vals, y_test), 6),
            "d_tune_quorum_auroc": round(tune_aurocs[name], 6) if name in tune_aurocs else None,
        }
        for name, vals in test_baselines.items()
    }

    return {
        "status": "EVALUATED",
        "target_label": target_label,
        "split_sizes": {"d_fit": len(y_fit), "d_tune_quorum": len(y_tune), "d_test": n_test},
        "d_test_class_counts": {"error": n_test_err, "correct": n_test_ok},
        "ghost_d_test_auroc": round(_auroc_from_paired(ghost_test_scores, y_test), 6),
        "ghost_d_test_aurc": round(compute_aurc(ghost_test_scores, y_test), 6),
        "best_simple_baseline": best_simple_name,
        "auroc_diff_ghost_minus_best": auroc_diff_ci,
        "aurc_diff_best_minus_ghost": aurc_diff_ci,
        "benign_reasoning_quorum_far": round(benign_far, 6),
        "benign_reasoning_correct_count": len(benign_reasoning),
        "baselines": baseline_summary,
        "s1_triggered": s1_triggered,
        "s1_reasons": s1_reasons,
        "acc_ghost_monitor_default_enabled": not s1_triggered,
        "s1_blocks_phase6b": False,
    }
