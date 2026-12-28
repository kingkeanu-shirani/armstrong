from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import re
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from armstrong.subcortical.acc_ghost_monitor import AccGhostMonitor

CALIBRATION_SEED = 1969
DEFAULT_EVAL_SEED = 2027

_GHOST_KEY_RE = re.compile(r"^layer_(\d+)\.full_router_weight$")

REQUIRED_QUORUM_POLICY_KEYS = (
    "min_trigger_layers",
    "persistence_window",
    "min_persistent_tokens",
    "min_tau_floor",
    "router_weights_sha256",
    "tau_fact",
    "tau_calc",
)

REQUIRED_ERROR_DETECTION_ROW_KEYS = (
    "item_id",
    "prompt_text",
    "domain",
    "ghost_score",
    "ghost_quorum_fired",
    "token_entropy",
    "one_minus_max_prob",
    "mtp_kl",
)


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
    """Exact pure-Python Mann-Whitney U / trapezoidal ROC analysis (no sklearn dependency)."""
    if not (0.0 <= target_tpr <= 1.0):
        raise ValueError(f"target_tpr must be in [0.0, 1.0], got {target_tpr}.")
    if not (0.0 <= max_fpr <= 1.0):
        raise ValueError(f"max_fpr must be in [0.0, 1.0], got {max_fpr}.")

    negs = _to_float_list(neg_scores, "neg_scores")
    poss = _to_float_list(pos_scores, "pos_scores")
    n_neg = len(negs)
    n_pos = len(poss)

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

    max_score = unique_scores[0]
    tp = 0
    fp = 0
    prev_tpr = 0.0
    prev_fpr = 0.0
    auroc = 0.0

    op_points: List[Tuple[float, float, float]] = [(max_score + 1e-6, 0.0, 0.0)]
    for idx, score_val in enumerate(unique_scores):
        n_k, p_k = counts_by_score[score_val]
        tp += p_k
        fp += n_k
        tpr = tp / n_pos
        fpr = fp / n_neg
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

    auroc = min(max(auroc, 0.0), 1.0)

    fpr_at_target = 1.0
    for _tau, fpr, tpr in op_points:
        if tpr + 1e-12 >= target_tpr:
            fpr_at_target = min(fpr_at_target, fpr)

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
    """Partitions `0..num_layers-1` into early / associative_middle / late cortical blocks."""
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


def compute_router_weights_sha256(
    router_weights: Union[Dict[int, torch.Tensor], Dict[str, torch.Tensor], torch.Tensor, str, Path],
) -> str:
    """Compute deterministic SHA-256 over full router weight tensors for fail-closed threshold provenance."""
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
    """Loads calibrated error-threshold JSON from disk."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def apply_calibrated_thresholds(
    acc_monitor: AccGhostMonitor,
    thresholds_or_path: Union[Dict[str, Any], str, Path],
    *,
    router_weights: Optional[
        Union[Dict[int, torch.Tensor], Dict[str, torch.Tensor], torch.Tensor, str, Path]
    ] = None,
) -> AccGhostMonitor:
    """Applies validated error-calibrated per-layer thresholds and quorum policy onto `AccGhostMonitor`.

    FAILS CLOSED (raises ``RuntimeError`` / ``ValueError``) unless:
      - `min_trigger_layers >= 2`,
      - both `tau_fact` and `tau_calc` are non-empty finite maps,
      - `router_weights_sha256` is a valid 64-hex SHA-256 (no placeholders) and matches
        `router_weights` when provided.
    """
    from armstrong.subcortical.acc_ghost_monitor import load_validated_ghost_thresholds
    import tempfile

    if isinstance(thresholds_or_path, (str, Path)):
        raw_payload = load_calibrated_thresholds(thresholds_or_path)
        src_path = Path(thresholds_or_path)
        cleanup_tmp = False
    else:
        raw_payload = dict(thresholds_or_path)
        tmp_f = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8")
        json.dump(raw_payload, tmp_f)
        tmp_f.close()
        src_path = Path(tmp_f.name)
        cleanup_tmp = True

    try:
        expected_sha = (
            compute_router_weights_sha256(router_weights)
            if router_weights is not None
            else str(raw_payload.get("router_weights_sha256", "")).strip().lower()
        )
        try:
            validated = load_validated_ghost_thresholds(
                src_path,
                expected_router_weights_sha256=expected_sha,
            )
        except (ValueError, FileNotFoundError) as exc:
            raise RuntimeError(str(exc)) from exc
    finally:
        if cleanup_tmp:
            src_path.unlink(missing_ok=True)

    min_floor = float(validated["min_tau_floor"])
    for l_idx, fv in validated["tau_fact"].items():
        if l_idx in acc_monitor.tau_fact:
            acc_monitor.tau_fact[l_idx] = fv if fv >= 1.0 else max(fv, min_floor)
    for l_idx, cv in validated["tau_calc"].items():
        if l_idx in acc_monitor.tau_calc:
            acc_monitor.tau_calc[l_idx] = cv if cv >= 1.0 else max(cv, min_floor)

    acc_monitor.min_trigger_layers = max(2, int(validated["min_trigger_layers"]))
    if hasattr(acc_monitor, "depth_proportional_quorum"):
        acc_monitor.depth_proportional_quorum = bool(validated.get("depth_proportional_quorum", False))
    if hasattr(acc_monitor, "mid_band_weight"):
        acc_monitor.mid_band_weight = max(0.25, float(validated.get("mid_band_weight", 1.0)))
    if hasattr(acc_monitor, "min_tau_floor"):
        acc_monitor.min_tau_floor = max(0.0, min_floor)
    if hasattr(acc_monitor, "set_persistence"):
        acc_monitor.set_persistence(
            int(validated["persistence_window"]),
            int(validated["min_persistent_tokens"]),
        )
    return acc_monitor


def fit_error_thresholds_and_quorum(
    d_fit: Sequence[Mapping[str, Any]],
    d_tune_quorum: Sequence[Mapping[str, Any]],
    *,
    router_weights_sha256: str,
    target_label: str = "y_err",
    max_fpr: float = 0.05,
    min_quorum: int = 2,
    persistence_window: int = 3,
    min_persistent_tokens: int = 2,
    out_path: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Fits per-layer `(tau_fact, tau_calc)` strictly to empirical errors `target_label` on `d_fit`
    and tunes quorum `min_trigger_layers >= 2` strictly on `d_tune_quorum` (Step 3.4 & 3.6).

    Each row must supply `per_layer_fact_mass: {layer_idx: float}` and `per_layer_calc_mass: {layer_idx: float}`
    (or per-step arrays `step_layer_fact_mass` / `step_layer_calc_mass` whose peak per layer is used).
    """
    _validate_disjoint_splits({"d_fit": d_fit, "d_tune_quorum": d_tune_quorum})
    if not re.fullmatch(r"[0-9a-f]{64}", str(router_weights_sha256).strip().lower()):
        raise ValueError(f"router_weights_sha256 must be a 64-hex SHA-256, got {router_weights_sha256!r}.")
    if int(min_quorum) < 2:
        raise ValueError(f"min_quorum must be >= 2, got {min_quorum}.")

    def _layer_map(row: Mapping[str, Any], kind: str) -> Dict[int, float]:
        direct = row.get(f"per_layer_{kind}_mass")
        if isinstance(direct, Mapping) and direct:
            return {int(k): float(v) for k, v in direct.items()}
        raise KeyError(f"Row missing required 'per_layer_{kind}_mass' mapping.")

    layer_ids = sorted(_layer_map(d_fit[0], "fact").keys())
    if len(layer_ids) < int(min_quorum):
        raise ValueError(f"Need at least {min_quorum} observed layers to fit quorum thresholds; got {len(layer_ids)}.")

    y_fit = [1 if int(r[target_label]) else 0 for r in d_fit]
    if sum(y_fit) == 0 or sum(y_fit) == len(y_fit):
        raise ValueError(f"d_fit requires both error=1 and error=0 examples for {target_label!r}.")

    tau_fact: Dict[str, float] = {}
    tau_calc: Dict[str, float] = {}
    for l_idx in layer_ids:
        f_negs = [_layer_map(r, "fact")[l_idx] for r, y in zip(d_fit, y_fit) if y == 0]
        f_poss = [_layer_map(r, "fact")[l_idx] for r, y in zip(d_fit, y_fit) if y == 1]
        c_negs = [_layer_map(r, "calc")[l_idx] for r, y in zip(d_fit, y_fit) if y == 0]
        c_poss = [_layer_map(r, "calc")[l_idx] for r, y in zip(d_fit, y_fit) if y == 1]
        tau_fact[str(l_idx)] = round(float(compute_roc_metrics(f_negs, f_poss, max_fpr=max_fpr).optimal_threshold), 6)
        tau_calc[str(l_idx)] = round(float(compute_roc_metrics(c_negs, c_poss, max_fpr=max_fpr).optimal_threshold), 6)

    # Tune quorum >= min_quorum on d_tune_quorum maximizing Youden's J subject to benign FAR <= max_fpr
    y_tune = [1 if int(r[target_label]) else 0 for r in d_tune_quorum]
    best_q = int(min_quorum)
    best_score = -2.0
    best_far = 1.0
    for q in range(int(min_quorum), len(layer_ids) + 1):
        tp = fp = fn = tn = 0
        for row, y in zip(d_tune_quorum, y_tune):
            fm = _layer_map(row, "fact")
            cm = _layer_map(row, "calc")
            n_fact_hit = sum(1 for l in layer_ids if fm.get(l, 0.0) >= tau_fact[str(l)])
            n_calc_hit = sum(1 for l in layer_ids if cm.get(l, 0.0) >= tau_calc[str(l)])
            fired = (n_fact_hit >= q) or (n_calc_hit >= q)
            if y == 1 and fired:
                tp += 1
            elif y == 1 and not fired:
                fn += 1
            elif y == 0 and fired:
                fp += 1
            else:
                tn += 1
        tpr = tp / max(tp + fn, 1)
        fpr = fp / max(fp + tn, 1)
        j = tpr - fpr
        if fpr <= max_fpr + 1e-12:
            if j > best_score + 1e-12 or (abs(j - best_score) <= 1e-12 and fpr < best_far):
                best_score = j
                best_far = fpr
                best_q = q
        elif best_score < -1.5 and fpr < best_far:
            best_far = fpr
            best_q = q

    payload = {
        "schema": "armstrong_error_calibrated_ghost_thresholds_v2",
        "calibrated_target": target_label,
        "num_layers": len(layer_ids),
        "min_trigger_layers": int(max(min_quorum, best_q)),
        "depth_proportional_quorum": False,
        "persistence_window": int(max(1, persistence_window)),
        "min_persistent_tokens": int(max(1, min(min_persistent_tokens, persistence_window))),
        "min_tau_floor": 0.0,
        "mid_band_weight": 1.0,
        "router_weights_sha256": str(router_weights_sha256).strip().lower(),
        "d_fit_n": len(d_fit),
        "d_tune_quorum_n": len(d_tune_quorum),
        "tuned_quorum_far": round(best_far, 6),
        "tau_fact": tau_fact,
        "tau_calc": tau_calc,
    }
    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def strict_modality_match(emitted: Any, expected: Any) -> bool:
    """Strict per-modality recall scorer (Issue 1.6): ZERO wildcard credit for DUAL_GROUNDING."""
    return emitted == expected


def compute_aurc(scores: Sequence[float], y_err: Sequence[int]) -> float:
    """Compute exact Area Under Risk-Coverage curve (lower = lower selective risk)."""
    n = len(scores)
    if n == 0 or len(y_err) != n:
        raise ValueError("scores and y_err must be non-empty and have equal length.")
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


def _norm_prompt(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower())


def _validate_disjoint_splits(splits: Mapping[str, Sequence[Mapping[str, Any]]]) -> None:
    """Raises ValueError if ANY two splits share an `item_id` or normalized `prompt_text`/`prompt`."""
    ids_by_split: Dict[str, Set[str]] = {}
    prompts_by_split: Dict[str, Set[str]] = {}
    for sname, rows in splits.items():
        ids: Set[str] = set()
        prompts: Set[str] = set()
        for idx, r in enumerate(rows):
            if not isinstance(r, Mapping):
                raise TypeError(f"Split {sname!r} row {idx} is not a mapping.")
            iid = str(r.get("item_id", "")).strip()
            if iid:
                ids.add(iid)
            ptxt = _norm_prompt(str(r.get("prompt_text") or r.get("prompt") or ""))
            if ptxt:
                prompts.add(ptxt)
        ids_by_split[sname] = ids
        prompts_by_split[sname] = prompts

    names = sorted(splits.keys())
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            id_ov = ids_by_split[a] & ids_by_split[b]
            if id_ov:
                raise ValueError(
                    f"Split leakage detected between {a!r} and {b!r}: {len(id_ov)} shared item_id(s) "
                    f"(e.g. {sorted(id_ov)[:3]})."
                )
            p_ov = prompts_by_split[a] & prompts_by_split[b]
            if p_ov:
                raise ValueError(
                    f"Split leakage detected between {a!r} and {b!r}: {len(p_ov)} shared prompt(s)."
                )


def _require_row_keys(
    rows: Sequence[Mapping[str, Any]],
    split_name: str,
    target_label: str,
) -> None:
    req = (*REQUIRED_ERROR_DETECTION_ROW_KEYS, target_label)
    for idx, row in enumerate(rows):
        missing = [k for k in req if k not in row or row[k] is None]
        if missing:
            raise KeyError(
                f"Split {split_name!r} row {idx} missing required detector shootout key(s): {missing}. "
                "Silent fallback defaults (e.g. missing 'ghost_quorum_fired' -> False) are forbidden."
            )
        for num_k in ("ghost_score", "token_entropy", "one_minus_max_prob", "mtp_kl"):
            fv = float(row[num_k])
            if not math.isfinite(fv):
                raise ValueError(f"Split {split_name!r} row {idx} has non-finite {num_k}={row[num_k]!r}.")


def _extract_prompt_only_features(prompt_texts: Sequence[str], vocab: Optional[List[str]] = None) -> Tuple[torch.Tensor, List[str]]:
    tokenized = [re.findall(r"[a-z0-9]+", str(t).lower()) for t in prompt_texts]
    if vocab is None:
        freq: Dict[str, int] = {}
        for toks in tokenized:
            for tok in set(toks):
                freq[tok] = freq.get(tok, 0) + 1
        vocab = [w for w, _ in sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))[:64]]
    v_idx = {w: i for i, w in enumerate(vocab)}
    n_bow = len(vocab)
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
    d_fit: Sequence[Mapping[str, Any]],
    d_tune_quorum: Sequence[Mapping[str, Any]],
    d_test: Sequence[Mapping[str, Any]],
    *,
    target_label: str = "y_err",
    bootstrap_iters: int = 10_000,
    seed: int = 20261227,
    min_split_size: int = 250,
    min_class_count: int = 25,
    max_benign_reasoning_far: float = 0.05,
) -> Dict[str, Any]:
    """Pre-registered 3-way split error-detection shootout & S1 stopping-rule evaluator (Issues 1.4, 1.7, 1.8).

    Strictly enforces:
      - Zero overlap (`item_id` or normalized `prompt_text`) across `d_fit`, `d_tune_quorum`, `d_test` (raises `ValueError`).
      - Mandatory presence of every required key (`ghost_quorum_fired`, `ghost_score`, `token_entropy`,
        `one_minus_max_prob`, `mtp_kl`, `domain`, `item_id`, `prompt_text`, `target_label`) — raises `KeyError`
        instead of silently treating a missing key as "no alarm".
      - Benign FAR check on `ghost_quorum_fired` so a detector rigged to always fire ALWAYS fails S1.
    """
    _validate_disjoint_splits({"d_fit": d_fit, "d_tune_quorum": d_tune_quorum, "d_test": d_test})
    _require_row_keys(d_fit, "d_fit", target_label)
    _require_row_keys(d_tune_quorum, "d_tune_quorum", target_label)
    _require_row_keys(d_test, "d_test", target_label)

    y_fit = [1 if int(r[target_label]) else 0 for r in d_fit]
    y_tune = [1 if int(r[target_label]) else 0 for r in d_tune_quorum]
    y_test = [1 if int(r[target_label]) else 0 for r in d_test]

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
            "s1_passed": False,
            "s1_reason": "UNDERPOWERED",
            "acc_ghost_monitor_default_enabled": False,
            "s1_blocks_phase6b": False,
        }

    has_hidden = all("hidden_features" in r and r["hidden_features"] for r in d_fit) and all(
        "hidden_features" in r and r["hidden_features"] for r in d_tune_quorum
    ) and all("hidden_features" in r and r["hidden_features"] for r in d_test)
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

    X_fit_p, p_vocab = _extract_prompt_only_features([str(r["prompt_text"]) for r in d_fit])
    X_tune_p, _ = _extract_prompt_only_features([str(r["prompt_text"]) for r in d_tune_quorum], vocab=p_vocab)
    X_test_p, _ = _extract_prompt_only_features([str(r["prompt_text"]) for r in d_test], vocab=p_vocab)
    p_params = _fit_l2_logistic(X_fit_p, torch.tensor(y_fit))
    tune_p_scores = _predict_l2_logistic(X_tune_p, p_params)
    test_p_scores = _predict_l2_logistic(X_test_p, p_params)

    rng_rand = random.Random(int(seed) + 99)
    tune_baselines: Dict[str, List[float]] = {
        "token_entropy": [float(r["token_entropy"]) for r in d_tune_quorum],
        "one_minus_max_prob": [float(r["one_minus_max_prob"]) for r in d_tune_quorum],
        "mtp_kl": [float(r["mtp_kl"]) for r in d_tune_quorum],
        "hidden_linear_probe": tune_h_scores,
        "prompt_only_classifier": tune_p_scores,
    }
    test_baselines: Dict[str, List[float]] = {
        "token_entropy": [float(r["token_entropy"]) for r in d_test],
        "one_minus_max_prob": [float(r["one_minus_max_prob"]) for r in d_test],
        "mtp_kl": [float(r["mtp_kl"]) for r in d_test],
        "hidden_linear_probe": test_h_scores,
        "prompt_only_classifier": test_p_scores,
        "never": [0.0] * n_test,
        "always": [1.0] * n_test,
        "random": [rng_rand.random() for _ in range(n_test)],
    }

    tune_aurocs = {name: _auroc_from_paired(vals, y_tune) for name, vals in tune_baselines.items()}
    best_simple_name = max(tune_aurocs.items(), key=lambda kv: (kv[1], kv[0]))[0]

    ghost_test_scores = [float(r["ghost_score"]) for r in d_test]
    best_test_scores = test_baselines[best_simple_name]

    auroc_diff_ci = _stratified_paired_bootstrap_ci(
        y_test,
        ghost_test_scores,
        best_test_scores,
        lambda ga, ba, yy: _auroc_from_paired(ga, yy) - _auroc_from_paired(ba, yy),
        bootstrap_iters=bootstrap_iters,
        seed=seed,
    )
    aurc_diff_ci = _stratified_paired_bootstrap_ci(
        y_test,
        ghost_test_scores,
        best_test_scores,
        lambda ga, ba, yy: compute_aurc(ba, yy) - compute_aurc(ga, yy),
        bootstrap_iters=bootstrap_iters,
        seed=seed + 1,
    )

    benign_reasoning = [
        r for r, y in zip(d_test, y_test)
        if y == 0 and str(r["domain"]).lower() in ("math", "gsm", "gsm_symbolic", "code", "arc", "reason")
    ]
    all_correct = [r for r, y in zip(d_test, y_test) if y == 0]
    far_cohort = benign_reasoning if benign_reasoning else all_correct
    benign_far = sum(1 for r in far_cohort if bool(r["ghost_quorum_fired"])) / float(max(len(far_cohort), 1))
    quorum_tpr = sum(1 for r, y in zip(d_test, y_test) if y == 1 and bool(r["ghost_quorum_fired"])) / float(max(n_test_err, 1))
    quorum_overall_far = sum(1 for r in all_correct if bool(r["ghost_quorum_fired"])) / float(max(len(all_correct), 1))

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
        "ghost_quorum_d_test_tpr": round(quorum_tpr, 6),
        "ghost_quorum_d_test_overall_far": round(quorum_overall_far, 6),
        "best_simple_baseline": best_simple_name,
        "auroc_diff_ghost_minus_best": auroc_diff_ci,
        "aurc_diff_best_minus_ghost": aurc_diff_ci,
        "benign_reasoning_quorum_far": round(benign_far, 6),
        "benign_reasoning_correct_count": len(benign_reasoning),
        "baselines": baseline_summary,
        "s1_triggered": s1_triggered,
        "s1_passed": not s1_triggered,
        "s1_reasons": s1_reasons,
        "acc_ghost_monitor_default_enabled": not s1_triggered,
        "s1_blocks_phase6b": False,
    }
