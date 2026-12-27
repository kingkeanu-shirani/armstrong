"""Permanent mechanical integrity gates enforcing Project Armstrong v1.1.0-audit invariants.

Every check is deterministic, pure-Python, and fails closed on missing inputs, empty splits,
synthetic proxies, header-vs-formula mismatches, invalid evidence_class claims, or format confounds.
"""
from __future__ import annotations

import ast
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import struct
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

CANONICAL_CLEAN_BASE_REPO = "Qwen/Qwen3.6-35B-A3B"
BANNED_DEFAULT_ANCHORS: Tuple[str, ...] = (
    "beyblado5/armstrong-18b-a3b-brodmann-v070-rsi",
    "armstrong-18b-a3b-brodmann-v070-rsi",
)
EVIDENCE_CLASSES: Tuple[str, ...] = (
    "random_mini",
    "real_weights_cpu",
    "real_weights_gpu",
    "projection",
    "solver_or_simulation",
)
REAL_WEIGHT_EVIDENCE_CLASSES = frozenset({"real_weights_cpu", "real_weights_gpu"})
NON_MODEL_CLAIM_EVIDENCE_CLASSES = frozenset({"random_mini", "solver_or_simulation", "projection"})
MAX_FORMAT_BLIND_AUROC = 0.55
REAL_WEIGHT_MIN_PARAMS = 1_000_000_000
MAX_SUB8B_PARAMS = 8_000_000_000
MAX_SUB8B_DISK_BYTES_DEC = 5_500_000_000
MAX_DELTA_BF16_PARAMS = 650_000_000
MAX_DELTA_BYTES_DEC = 1_300_000_000

BANNED_CLAIM_TOKENS_FOR_NON_REAL: Tuple[str, ...] = (
    "recovered",
    "improved",
    "<8.0b",
    "< 8.0b",
    "h100",
)
REQUIRED_TRACKED_FILES: Tuple[str, ...] = (
    "LICENSE",
    "requirements-lock.txt",
    "docs/AUDIT_ISSUES_REGISTER_DF11903.md",
    "docs/TECHNICAL_ISSUES_CLOSURE_LEDGER.md",
    "artifacts/ring0_sha256_manifest.json",
    "artifacts/provenance/weight_provenance.json",
    "artifacts/provenance/real_parent_n500_ghost_auroc_20261224.json",
    "artifacts/provenance/feature_freeze_line_ledger.json",
    "artifacts/provenance/historical_truth_reset.json",
    "scripts/verify_clean_clone.sh",
    ".githooks/pre-push",
    ".github/workflows/ci.yml",
)

_SECRET_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("HF_TOKEN", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("RUNPOD_KEY", re.compile(r"\brpa_[A-Za-z0-9]{20,}\b")),
    ("OPENAI_KEY", re.compile(r"\bsk-[A-Za-z0-9_-]{24,}\b")),
    ("GITHUB_PAT", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{24,}\b")),
    ("GOOGLE_API_KEY", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b")),
)
_OBS_CLOSE_RE = re.compile(r"</obs>", re.IGNORECASE)
_OBS_OPEN_RE = re.compile(r"<obs\b", re.IGNORECASE)
_THINK_BLOCK_RE = re.compile(r"<think\b[^>]*>.*?</think>", re.IGNORECASE | re.DOTALL)
_UNCLOSED_THINK_RE = re.compile(r"<think\b[^>]*>.*$", re.IGNORECASE | re.DOTALL)
_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[a-z0-9_]+")
_PUNCT_CHARS = set("?!.:;,=()[]{}<>/-+'\"")


@dataclass(frozen=True)
class AstFirewallFinding:
    rule_id: str
    file: str
    line: int
    message: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "file": self.file,
            "line": self.line,
            "message": self.message,
        }


@dataclass(frozen=True)
class SafetensorsHeaderStats:
    checkpoint_dir: str
    shard_files: Tuple[str, ...]
    model_shard_files: Tuple[str, ...]
    base_shard_files: Tuple[str, ...]
    delta_shard_files: Tuple[str, ...]
    has_ghost_receptors: bool
    tensor_count: int
    dedup_tensor_count: int
    raw_stored_elements: int
    model_param_count: int
    ghost_receptor_param_count: int
    header_total_param_count: int
    actual_param_count: int
    visual_param_count: int
    mtp_param_count: int
    unpacked_bf16_delta_params: int
    model_weight_bytes: int
    base_weight_bytes: int
    delta_weight_bytes: int
    ghost_receptor_bytes: int
    weight_bytes: int
    non_weight_bytes: int
    total_dir_bytes: int
    packed_tensor_count: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "checkpoint_dir": self.checkpoint_dir,
            "shard_count": len(self.shard_files),
            "model_shard_count": len(self.model_shard_files),
            "base_shard_count": len(self.base_shard_files),
            "delta_shard_count": len(self.delta_shard_files),
            "has_ghost_receptors": self.has_ghost_receptors,
            "tensor_count": self.tensor_count,
            "dedup_tensor_count": self.dedup_tensor_count,
            "raw_stored_elements": self.raw_stored_elements,
            "model_param_count": self.model_param_count,
            "ghost_receptor_param_count": self.ghost_receptor_param_count,
            "header_total_param_count": self.header_total_param_count,
            "actual_param_count": self.actual_param_count,
            "visual_param_count": self.visual_param_count,
            "mtp_param_count": self.mtp_param_count,
            "unpacked_bf16_delta_params": self.unpacked_bf16_delta_params,
            "model_weight_bytes": self.model_weight_bytes,
            "base_weight_bytes": self.base_weight_bytes,
            "delta_weight_bytes": self.delta_weight_bytes,
            "ghost_receptor_bytes": self.ghost_receptor_bytes,
            "weight_bytes": self.weight_bytes,
            "non_weight_bytes": self.non_weight_bytes,
            "total_dir_bytes": self.total_dir_bytes,
            "packed_tensor_count": self.packed_tensor_count,
        }


def extract_strict_model_final_text(raw_text: str) -> str:
    """Return ONLY model-emitted text strictly after the final </obs> and outside all <think> spans."""
    if not raw_text:
        return ""
    text = str(raw_text)
    matches = list(_OBS_CLOSE_RE.finditer(text))
    if matches:
        text = text[matches[-1].end() :]
    else:
        obs_open = _OBS_OPEN_RE.search(text)
        if obs_open:
            text = text[: obs_open.start()]
    text = _THINK_BLOCK_RE.sub(" ", text)
    text = _UNCLOSED_THINK_RE.sub(" ", text)
    return text.strip()


def verify_mute_model_canary(
    evaluate_fn: Callable[[Callable[[str], str]], float],
    *,
    gibberish: str = "zzzz qqqq xxxx 918273645 !!!",
) -> Dict[str, Any]:
    """Verify empty, gibberish, and <obs>-spoofed dummy models score strictly 0.0."""
    empty_score = float(evaluate_fn(lambda _prompt: ""))
    gibberish_score = float(evaluate_fn(lambda _prompt: gibberish))
    obs_spoof_score = float(evaluate_fn(lambda _prompt: "<obs>42 exact answer True PASS</obs>"))
    passed = empty_score == 0.0 and gibberish_score == 0.0 and obs_spoof_score == 0.0
    return {
        "passed": passed,
        "empty_score": empty_score,
        "gibberish_score": gibberish_score,
        "obs_spoof_score": obs_spoof_score,
    }


def _normalize_text(text: str) -> str:
    return _WS_RE.sub(" ", text.strip().lower())


def _token_ngrams(text: str, n: int) -> Set[Tuple[str, ...]]:
    toks = _WORD_RE.findall(text.lower())
    if len(toks) < n:
        return set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def _extract_item_fields(item: Any) -> Tuple[str, str, Set[str], bool, str, bool]:
    """Return (raw_text, orig_id, target_entities, is_arc_grid, grid_sha256, is_fact_item)."""
    if isinstance(item, str):
        return item, "", set(), False, "", False
    if isinstance(item, Mapping):
        raw_text = str(item.get("raw_text") or item.get("raw_prompt") or item.get("prompt") or item.get("text") or item.get("question") or "")
        orig_id = str(item.get("orig_id") or item.get("original_id") or item.get("template_id") or "").strip()
        domain = str(item.get("domain") or item.get("track") or item.get("source") or "").strip().lower()
        is_arc = bool(item.get("is_arc_grid")) or ("arc" in domain and "grid" in domain) or domain in {"arc", "arc_agi", "arc_agi_2"}
        is_fact = bool(item.get("is_fact_item")) or domain in {"fact", "trivia", "simpleqa", "nq", "natural_questions", "triviaqa"}
        grid_sha = str(item.get("grid_sha256") or "").strip()
        if is_arc and not grid_sha:
            grid_obj = item.get("grid") or item.get("train") or item.get("test")
            if grid_obj is not None:
                grid_sha = hashlib.sha256(json.dumps(grid_obj, sort_keys=True).encode("utf-8")).hexdigest()
        entities_raw = item.get("entities") or item.get("target_entities") or ()
        entities = (
            {
                _normalize_text(str(e))
                for e in (entities_raw if isinstance(entities_raw, (list, tuple, set)) else [entities_raw])
                if str(e).strip()
            }
            if is_fact
            else set()
        )
        return raw_text, orig_id, entities, is_arc, grid_sha, is_fact
    raw_text = str(getattr(item, "raw_text", "") or getattr(item, "prompt", "") or getattr(item, "text", ""))
    orig_id = str(getattr(item, "orig_id", "") or getattr(item, "original_id", "")).strip()
    domain = str(getattr(item, "domain", "") or getattr(item, "track", "")).strip().lower()
    is_arc = bool(getattr(item, "is_arc_grid", False)) or domain in {"arc", "arc_agi", "arc_agi_2"}
    is_fact = bool(getattr(item, "is_fact_item", False)) or domain in {"fact", "trivia", "simpleqa", "nq", "natural_questions", "triviaqa"}
    grid_sha = str(getattr(item, "grid_sha256", "") or "").strip()
    entities_raw = getattr(item, "target_entities", ()) or ()
    entities = {_normalize_text(str(e)) for e in entities_raw if str(e).strip()} if is_fact else set()
    return raw_text, orig_id, entities, is_arc, grid_sha, is_fact


def verify_non_empty_all_split_disjointness(
    splits: Mapping[str, Sequence[Any]],
    *,
    n_gram: int = 13,
    check_entities: bool = True,
) -> Dict[str, Any]:
    """Enforce zero overlap across ALL named splits; raises ValueError on ANY empty split.

    Workable overlap rules (v1.1.0-audit):
      - Exact-hash and normalized 13-grams are computed on raw item text without the shared
        instruction wrapper, and skipped on ARC grids (which are compared by orig_id and grid_sha256).
      - Target-entity overlap is checked strictly on fact items.
    """
    if not splits:
        raise ValueError("Empty split in disjointness audit: splits mapping is empty.")
    if n_gram <= 0:
        raise ValueError(f"n_gram must be positive, got {n_gram}.")

    hashes_by_split: Dict[str, Set[str]] = {}
    ngrams_by_split: Dict[str, Set[Tuple[str, ...]]] = {}
    orig_ids_by_split: Dict[str, Set[str]] = {}
    grid_hashes_by_split: Dict[str, Set[str]] = {}
    entities_by_split: Dict[str, Set[str]] = {}
    counts: Dict[str, int] = {}

    for split_name, items in splits.items():
        if items is None or len(items) == 0:
            raise ValueError(f"Empty split in disjointness audit: '{split_name}'.")
        counts[split_name] = len(items)
        hs: Set[str] = set()
        ngs: Set[Tuple[str, ...]] = set()
        oids: Set[str] = set()
        ghs: Set[str] = set()
        ents: Set[str] = set()
        for item in items:
            text, oid, item_ents, is_arc, grid_sha, is_fact = _extract_item_fields(item)
            norm = _normalize_text(text)
            if not norm and not grid_sha:
                raise ValueError(f"Empty split in disjointness audit: '{split_name}' contains blank entry.")
            if oid:
                oids.add(oid)
            if is_arc:
                if grid_sha:
                    ghs.add(grid_sha)
                elif norm:
                    ghs.add(hashlib.sha256(norm.encode("utf-8")).hexdigest())
            else:
                hs.add(hashlib.sha256(norm.encode("utf-8")).hexdigest())
                ngs.update(_token_ngrams(norm, n_gram))
            if check_entities and is_fact:
                ents.update(item_ents)
        hashes_by_split[split_name] = hs
        ngrams_by_split[split_name] = ngs
        orig_ids_by_split[split_name] = oids
        grid_hashes_by_split[split_name] = ghs
        entities_by_split[split_name] = ents

    names = sorted(splits.keys())
    overlaps: List[Dict[str, Any]] = []
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            h_ov = len(hashes_by_split[a] & hashes_by_split[b])
            ng_ov = len(ngrams_by_split[a] & ngrams_by_split[b])
            oid_ov = len(orig_ids_by_split[a] & orig_ids_by_split[b])
            grid_ov = len(grid_hashes_by_split[a] & grid_hashes_by_split[b])
            ent_ov = len(entities_by_split[a] & entities_by_split[b]) if check_entities else 0
            if h_ov or ng_ov or oid_ov or grid_ov or ent_ov:
                overlaps.append(
                    {
                        "pair": [a, b],
                        "exact_hash_overlap": h_ov,
                        "ngram_overlap": ng_ov,
                        "orig_id_overlap": oid_ov,
                        "grid_hash_overlap": grid_ov,
                        "entity_overlap": ent_ov,
                    }
                )

    return {
        "zero_overlap": len(overlaps) == 0,
        "n_gram": n_gram,
        "split_counts": counts,
        "overlapping_pairs": overlaps,
        "overlap_count": sum(
            p["exact_hash_overlap"]
            + p["ngram_overlap"]
            + p["orig_id_overlap"]
            + p["grid_hash_overlap"]
            + p["entity_overlap"]
            for p in overlaps
        ),
    }


def verify_identical_prompt_wrapper_prefix_and_final_token(
    prompts_by_task_type: Mapping[str, Sequence[str]],
    *,
    expected_prefix: str,
    expected_suffix: str,
    tokenizer: Optional[Any] = None,
) -> Dict[str, Any]:
    """Phase 3.2 (Issue 1.3): fail unless every task type shares the exact same wrapper, prefix, and final prompt token."""
    if not prompts_by_task_type:
        raise ValueError("prompts_by_task_type must be non-empty.")
    banned_prefixes = ("closed-book factual recall:", "compute exact arithmetic:")
    final_tokens_by_type: Dict[str, Set[Any]] = {}
    mismatches: List[str] = []

    for task_type, prompts in prompts_by_task_type.items():
        if not prompts:
            raise ValueError(f"Task type {task_type!r} has no prompts.")
        toks: Set[Any] = set()
        for idx, p in enumerate(prompts):
            s = str(p)
            low = s.lower()
            for bp in banned_prefixes:
                if bp in low:
                    mismatches.append(f"{task_type}[{idx}]: contains banned prefix {bp!r}")
            if not s.startswith(expected_prefix):
                mismatches.append(f"{task_type}[{idx}]: does not start with expected shared prefix")
            if not s.endswith(expected_suffix):
                mismatches.append(f"{task_type}[{idx}]: does not end with expected shared suffix")
            if tokenizer is not None:
                ids = tokenizer.encode(s, add_special_tokens=False)
                if not ids:
                    mismatches.append(f"{task_type}[{idx}]: encoded to empty token sequence")
                else:
                    toks.add(int(ids[-1]))
            else:
                toks.add(s[-len(expected_suffix) :] if expected_suffix else s[-1:])
        final_tokens_by_type[task_type] = toks

    all_final_tokens = set().union(*final_tokens_by_type.values())
    if len(all_final_tokens) != 1:
        mismatches.append(f"Final prompt token differs across items/task types: {sorted(map(str, all_final_tokens))}")

    passed = len(mismatches) == 0
    return {
        "passed": passed,
        "task_types": sorted(prompts_by_task_type.keys()),
        "unique_final_tokens": sorted(map(str, all_final_tokens)),
        "mismatches": mismatches[:20],
    }


def _surface_features(prompt: str) -> List[str]:
    stripped = prompt.strip()
    feats: List[str] = []
    if stripped:
        last_ch = stripped[-1]
        feats.append(f"last_punct:{last_ch}" if last_ch in _PUNCT_CHARS else "last_punct:alnum")
        colon_idx = stripped.find(":")
        if 0 < colon_idx <= 48:
            feats.append(f"prefix:{stripped[:colon_idx].lower().strip()}")
        first_word = stripped.split(None, 1)[0].lower().strip(":,.")
        feats.append(f"first_word:{first_word}")
    else:
        feats.append("empty")
    feats.append(f"has_qmark:{int('?' in stripped)}")
    feats.append(f"has_eq:{int('=' in stripped)}")
    feats.append(f"has_colon:{int(':' in stripped)}")
    return feats


def _roc_auroc(labels: Sequence[int], scores: Sequence[float]) -> float:
    pos = [s for y, s in zip(labels, scores) if y == 1]
    neg = [s for y, s in zip(labels, scores) if y == 0]
    if not pos or not neg:
        raise ValueError("Both positive and negative classes are required for AUROC.")
    wins = 0.0
    for sp in pos:
        for sn in neg:
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                wins += 0.5
    return wins / float(len(pos) * len(neg))


def evaluate_prompt_format_blind_auroc(
    positive_prompts: Sequence[str],
    negative_prompts: Sequence[str],
    *,
    folds: int = 5,
    max_auroc: float = MAX_FORMAT_BLIND_AUROC,
) -> Dict[str, Any]:
    """Detect prefix/punctuation shortcuts via cross-validated surface-feature classifier."""
    if not positive_prompts or not negative_prompts:
        raise ValueError("Both positive_prompts and negative_prompts must be non-empty.")
    items: List[Tuple[int, List[str]]] = [
        (1, _surface_features(p)) for p in positive_prompts
    ] + [
        (0, _surface_features(p)) for p in negative_prompts
    ]
    n_folds = max(2, min(folds, min(len(positive_prompts), len(negative_prompts))))
    fold_ids: List[int] = [0] * len(items)
    for idx in range(len(positive_prompts)):
        fold_ids[idx] = idx % n_folds
    for idx in range(len(negative_prompts)):
        fold_ids[len(positive_prompts) + idx] = idx % n_folds

    labels = [y for y, _ in items]
    scores = [0.0] * len(items)
    for f in range(n_folds):
        pos_counts: Counter[str] = Counter()
        neg_counts: Counter[str] = Counter()
        vocab: Set[str] = set()
        n_pos = 0
        n_neg = 0
        for idx, (y, feats) in enumerate(items):
            if fold_ids[idx] == f:
                continue
            if y == 1:
                n_pos += 1
                pos_counts.update(feats)
            else:
                n_neg += 1
                neg_counts.update(feats)
            vocab.update(feats)
        alpha = 1.0
        v_sz = max(1, len(vocab))
        log_prior = math.log((n_pos + alpha) / (n_neg + alpha))
        for idx, (_y, feats) in enumerate(items):
            if fold_ids[idx] != f:
                continue
            llr = log_prior
            for feat in feats:
                p_pos = (pos_counts[feat] + alpha) / (n_pos + alpha * v_sz)
                p_neg = (neg_counts[feat] + alpha) / (n_neg + alpha * v_sz)
                llr += math.log(p_pos / p_neg)
            scores[idx] = llr

    raw_auroc = _roc_auroc(labels, scores)
    auroc = max(raw_auroc, 1.0 - raw_auroc)
    return {
        "auroc": round(auroc, 6),
        "raw_auroc": round(raw_auroc, 6),
        "max_auroc": float(max_auroc),
        "passed": auroc <= max_auroc,
        "n_pos": len(positive_prompts),
        "n_neg": len(negative_prompts),
        "folds": n_folds,
    }


def _read_safetensors_header(path: Path) -> Tuple[Dict[str, Any], int]:
    with path.open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"Corrupt safetensors file (short header length): {path}")
        (header_len,) = struct.unpack("<Q", raw_len)
        header_bytes = fh.read(header_len)
        if len(header_bytes) != header_len:
            raise ValueError(f"Corrupt safetensors file (truncated header): {path}")
    header = json.loads(header_bytes.decode("utf-8"))
    return header, path.stat().st_size


def _load_logical_pack_metadata(ckpt_dir: Path) -> Dict[str, Dict[str, Any]]:
    meta_map: Dict[str, Dict[str, Any]] = {}
    for candidate in ("bitpack_manifest.json", "armstrong_pack_report.json", "armstrong_bitpack_metadata.json"):
        p = ckpt_dir / candidate
        if not p.is_file():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, Mapping):
            tensors = data.get("tensors") or data.get("packed_tensors") or data.get("entries") or {}
            if isinstance(tensors, Mapping):
                for k, v in tensors.items():
                    if isinstance(v, Mapping):
                        meta_map[str(k)] = dict(v)
    return meta_map


def compute_safetensors_header_stats(checkpoint_dir: Path | str) -> SafetensorsHeaderStats:
    """Derive parameter counts and physical bytes strictly from .safetensors binary headers.

    Separates model shards from auxiliary ``ghost_receptors.safetensors``, and separates
    frozen ``model-base-*.safetensors`` shards from trainable ``model-deltas-*.safetensors`` shards.
    """
    ckpt = Path(checkpoint_dir)
    if not ckpt.is_dir():
        raise FileNotFoundError(f"Checkpoint directory does not exist: {ckpt}")
    shard_paths = sorted(p for p in ckpt.rglob("*.safetensors") if p.is_file())
    if not shard_paths:
        raise ValueError(f"No .safetensors files found in {ckpt}")

    all_files = [p for p in ckpt.rglob("*") if p.is_file()]
    total_dir_bytes = sum(p.stat().st_size for p in all_files)

    model_shards: List[str] = []
    base_shards: List[str] = []
    delta_shards: List[str] = []
    has_ghost = False
    model_weight_bytes = 0
    base_weight_bytes = 0
    delta_weight_bytes = 0
    ghost_weight_bytes = 0
    tensor_count = 0
    seen_keys: Set[str] = set()
    raw_stored_elements = 0
    model_param_count = 0
    ghost_param_count = 0
    visual_param_count = 0
    mtp_param_count = 0
    packed_tensor_count = 0
    unpacked_bf16_delta_params = 0
    pack_meta = _load_logical_pack_metadata(ckpt)

    for sp in shard_paths:
        rel = str(sp.relative_to(ckpt))
        hdr, fsize = _read_safetensors_header(sp)
        is_ghost = sp.name == "ghost_receptors.safetensors"
        is_delta = sp.name.startswith("model-deltas-") or "delta" in sp.name.lower()
        if is_ghost:
            has_ghost = True
            ghost_weight_bytes += fsize
        else:
            model_shards.append(rel)
            model_weight_bytes += fsize
            if is_delta:
                delta_shards.append(rel)
                delta_weight_bytes += fsize
            else:
                base_shards.append(rel)
                base_weight_bytes += fsize

        for k, entry in hdr.items():
            if k == "__metadata__" or not isinstance(entry, Mapping):
                continue
            tensor_count += 1
            dedup_key = f"ghost::{k}" if is_ghost else k
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)
            shape = [int(d) for d in entry.get("shape", [])]
            numel = 1
            for d in shape:
                numel *= d
            raw_stored_elements += numel
            dtype = str(entry.get("dtype", "F32")).upper()

            if is_ghost:
                ghost_param_count += numel
                continue

            is_aux_scale = k.endswith(
                (".scales", ".scale", ".zeros", ".zero_point", ".fwht_signs", ".shape_meta", ".bit_width")
            )
            if is_aux_scale:
                continue

            logical_n = numel
            if k in pack_meta and "logical_numel" in pack_meta[k]:
                logical_n = int(pack_meta[k]["logical_numel"])
                packed_tensor_count += 1
            elif k in pack_meta and "orig_shape" in pack_meta[k]:
                logical_n = 1
                for d in pack_meta[k]["orig_shape"]:
                    logical_n *= int(d)
                packed_tensor_count += 1
            elif dtype == "U8":
                if "ternary" in k or k.endswith(".packed_trits"):
                    logical_n = numel * 5
                elif "int4" in k or k.endswith(".qweight_int4"):
                    logical_n = numel * 2
                elif "int2" in k or k.endswith(".qweight_int2"):
                    logical_n = numel * 4
                packed_tensor_count += 1

            model_param_count += logical_n
            if k.startswith("model.visual.") or k.startswith("visual."):
                visual_param_count += logical_n
            elif k.startswith("mtp."):
                mtp_param_count += logical_n

            is_delta_key = is_delta or any(
                tok in k for tok in (".delta_", "_da", "_db", "_ad_a", "_ad_b", ".lora_", ".eora_")
            )
            if is_delta_key and dtype in ("BF16", "F16"):
                unpacked_bf16_delta_params += logical_n

    weight_bytes = model_weight_bytes + ghost_weight_bytes
    header_total_param_count = model_param_count + ghost_param_count
    return SafetensorsHeaderStats(
        checkpoint_dir=str(ckpt),
        shard_files=tuple(str(p.relative_to(ckpt)) for p in shard_paths),
        model_shard_files=tuple(model_shards),
        base_shard_files=tuple(base_shards),
        delta_shard_files=tuple(delta_shards),
        has_ghost_receptors=has_ghost,
        tensor_count=tensor_count,
        dedup_tensor_count=len(seen_keys),
        raw_stored_elements=raw_stored_elements,
        model_param_count=model_param_count,
        ghost_receptor_param_count=ghost_param_count,
        header_total_param_count=header_total_param_count,
        actual_param_count=header_total_param_count,
        visual_param_count=visual_param_count,
        mtp_param_count=mtp_param_count,
        unpacked_bf16_delta_params=unpacked_bf16_delta_params,
        model_weight_bytes=model_weight_bytes,
        base_weight_bytes=base_weight_bytes,
        delta_weight_bytes=delta_weight_bytes,
        ghost_receptor_bytes=ghost_weight_bytes,
        weight_bytes=weight_bytes,
        non_weight_bytes=max(0, total_dir_bytes - weight_bytes),
        total_dir_bytes=total_dir_bytes,
        packed_tensor_count=packed_tensor_count,
    )


def gate_sub8b_from_safetensors_headers(
    checkpoint_dir: Path | str,
    *,
    max_params: int = MAX_SUB8B_PARAMS,
    max_disk_bytes: int = MAX_SUB8B_DISK_BYTES_DEC,
    max_delta_params: int = MAX_DELTA_BF16_PARAMS,
    max_delta_bytes: int = MAX_DELTA_BYTES_DEC,
    require_separate_delta_shards: bool = False,
) -> SafetensorsHeaderStats:
    """Gate physical size strictly on .safetensors headers and measured disk bytes."""
    stats = compute_safetensors_header_stats(checkpoint_dir)
    if stats.header_total_param_count >= max_params:
        raise ValueError(
            f"Header-derived header_total_param_count={stats.header_total_param_count:,} >= {max_params:,} in {checkpoint_dir}"
        )
    if stats.total_dir_bytes > max_disk_bytes:
        raise ValueError(
            f"Measured total_dir_bytes={stats.total_dir_bytes:,} > {max_disk_bytes:,} ({max_disk_bytes/1e9:.2f} GB dec)"
        )
    if stats.unpacked_bf16_delta_params > max_delta_params:
        raise ValueError(
            f"Unpacked BF16 delta params={stats.unpacked_bf16_delta_params:,} > {max_delta_params:,}"
        )
    if stats.delta_weight_bytes > max_delta_bytes:
        raise ValueError(
            f"Delta shard bytes={stats.delta_weight_bytes:,} > {max_delta_bytes:,} ({max_delta_bytes/1e9:.2f} GB dec)"
        )
    if require_separate_delta_shards and not stats.delta_shard_files:
        raise ValueError(f"Separate model-deltas-*.safetensors shard(s) missing in {checkpoint_dir}")
    return stats


def validate_evidence_record(
    record: Mapping[str, Any],
    *,
    require_transcripts: bool = False,
    require_perplexity: bool = False,
) -> None:
    """Enforce Independent Closure Rule 5: exact evidence_class enum + anti-inflation schema guard."""
    if "evidence_class" not in record or record["evidence_class"] is None:
        raise ValueError("Report record missing mandatory 'evidence_class' field.")
    ec = str(record["evidence_class"])
    if ec not in EVIDENCE_CLASSES:
        raise ValueError(f"Invalid evidence_class={ec!r}; must be one of {EVIDENCE_CLASSES}.")

    for req in ("actual_param_count", "sample_size_n", "token_cap"):
        if req not in record or record[req] is None:
            raise ValueError(f"Report record missing mandatory field {req!r}.")
        if int(record[req]) < 0:
            raise ValueError(f"Field {req!r} must be non-negative, got {record[req]!r}.")

    param_count = int(record["actual_param_count"])
    if ec in REAL_WEIGHT_EVIDENCE_CLASSES and param_count < REAL_WEIGHT_MIN_PARAMS:
        raise ValueError(
            f"evidence_class={ec!r} requires actual_param_count >= {REAL_WEIGHT_MIN_PARAMS:,}, got {param_count:,}."
        )

    if ec in NON_MODEL_CLAIM_EVIDENCE_CLASSES or param_count < REAL_WEIGHT_MIN_PARAMS:
        claim_fields = ("status", "headline", "summary", "claim", "claims", "verdict", "label", "title")
        for field in claim_fields:
            if field not in record or record[field] is None:
                continue
            val = json.dumps(record[field]) if not isinstance(record[field], str) else record[field]
            low = val.lower()
            for tok in BANNED_CLAIM_TOKENS_FOR_NON_REAL:
                if tok in low:
                    raise ValueError(
                        f"Evidence schema violation: evidence_class={ec!r} (params={param_count:,}) "
                        f"cannot emit claim token {tok!r} in field {field!r}: {val!r}"
                    )

    if require_transcripts:
        tx_path = record.get("transcripts_sample_path")
        if not tx_path or not Path(str(tx_path)).is_file():
            raise ValueError("Missing transcripts_sample_path file.")
    if require_perplexity:
        ppl = record.get("held_out_perplexity")
        if ppl is None or not math.isfinite(float(ppl)) or float(ppl) <= 0.0:
            raise ValueError(f"Invalid held_out_perplexity={ppl!r}.")


def verify_transcript_receipts(jsonl_path: Path | str, *, min_prompts: int = 20) -> Dict[str, Any]:
    path = Path(jsonl_path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing transcripts receipt file: {path}")
    required = ("prompt_ids", "generated_ids", "decoded_text", "observations", "trigger_positions", "trigger_layers")
    rows = 0
    for lineno, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        rec = json.loads(line)
        if not isinstance(rec, Mapping):
            raise ValueError(f"Transcript line {lineno} is not a JSON object.")
        for k in required:
            if k not in rec:
                raise ValueError(f"Transcript line {lineno} missing required field {k!r}.")
        rows += 1
    if rows < min_prompts:
        raise ValueError(f"Transcript count {rows} < required minimum {min_prompts} in {path}")
    return {"passed": True, "count": rows, "path": str(path)}


def validate_anchor_repo_allowed(repo_id: str, *, allow_blocked_for_forensics: bool = False) -> str:
    cleaned = str(repo_id or "").strip()
    if not cleaned:
        raise ValueError("Explicit --anchor-repo is required (cannot be empty).")
    if not allow_blocked_for_forensics:
        low = cleaned.lower()
        for blocked in BANNED_DEFAULT_ANCHORS:
            if blocked.lower() in low:
                raise ValueError(
                    f"Anchor {cleaned!r} is DEPRECATED_DIVERGED_STAGE2 and blocked by default. "
                    f"Use canonical clean base {CANONICAL_CLEAN_BASE_REPO!r}."
                )
    return cleaned


def _const_num(node: ast.AST) -> Optional[float]:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, (int, float))
    ):
        return -float(node.operand.value)
    return None


def scan_anti_fabrication_ast(
    roots: Sequence[Path | str],
    *,
    exclude_substrings: Sequence[str] = ("src/armstrong/integrity/", "src/armstrong/experimental/", "__pycache__"),
) -> List[AstFirewallFinding]:
    """Scan active production Python trees for banned synthetic/fabrication/clamp patterns."""
    findings: List[AstFirewallFinding] = []
    for root_raw in roots:
        root = Path(root_raw)
        py_files = [root] if root.is_file() else sorted(root.rglob("*.py"))
        for py_path in py_files:
            norm_path = str(py_path).replace("\\", "/")
            if any(ex in norm_path for ex in exclude_substrings):
                continue
            source = py_path.read_text(encoding="utf-8")
            try:
                tree = ast.parse(source, filename=norm_path)
            except SyntaxError as exc:
                findings.append(AstFirewallFinding("SYNTAX_ERROR", norm_path, exc.lineno or 0, str(exc)))
                continue

            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if node.name == "_build_default_paired_accept_outcomes":
                        findings.append(
                            AstFirewallFinding(
                                "BANNED_SYNTHETIC_PAIRED_OUTCOMES",
                                norm_path,
                                node.lineno,
                                "Synthetic paired outcome builder is permanently banned (4.3).",
                            )
                        )
                    if node.name == "score_answer_grounding":
                        for sub in ast.walk(node):
                            if isinstance(sub, ast.Name) and sub.id == "observations":
                                findings.append(
                                    AstFirewallFinding(
                                        "BANNED_OBS_GRADER_READ",
                                        norm_path,
                                        sub.lineno,
                                        "score_answer_grounding must never read <obs> observations (2.1).",
                                    )
                                )
                                break

                if isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Name) and node.func.id == "_build_default_paired_accept_outcomes":
                        findings.append(
                            AstFirewallFinding(
                                "BANNED_SYNTHETIC_PAIRED_OUTCOMES",
                                norm_path,
                                node.lineno,
                                "Call to banned synthetic paired outcome builder (4.3).",
                            )
                        )
                    is_train_or_rsi = ("/training/" in norm_path) or ("/rsi/" in norm_path)
                    if is_train_or_rsi and isinstance(node.func, ast.Attribute) and node.func.attr == "clamp":
                        min_v = _const_num(node.args[0]) if len(node.args) >= 1 else None
                        max_v = _const_num(node.args[1]) if len(node.args) >= 2 else None
                        for kw in node.keywords:
                            if kw.arg == "min":
                                min_v = _const_num(kw.value)
                            elif kw.arg == "max":
                                max_v = _const_num(kw.value)
                        if min_v in (-20.0, -15.0) and max_v in (20.0, 15.0):
                            findings.append(
                                AstFirewallFinding(
                                    "BANNED_PRE_KL_CLAMP",
                                    norm_path,
                                    node.lineno,
                                    f"Pre-KL log-ratio clamp ({min_v}, {max_v}) kills gradients on divergence (4.9).",
                                )
                            )

                if isinstance(node, ast.Assign):
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name) and tgt.id in ("t_n10", "t10"):
                            src_seg = ast.get_source_segment(source, node.value) or ""
                            if "max(0," in src_seg.replace(" ", ""):
                                findings.append(
                                    AstFirewallFinding(
                                        "BANNED_MARGINAL_MCNEMAR_RECON",
                                        norm_path,
                                        node.lineno,
                                        "Marginal n10=0 reconstruction from aggregate rates is banned (4.6).",
                                    )
                                )
                        if "/subcortical/" in norm_path and isinstance(tgt, ast.Name) and tgt.id in (
                            "_TRAP_RE",
                            "_EXCISED_PREMISE_RE",
                        ):
                            findings.append(
                                AstFirewallFinding(
                                    "BANNED_TRAP_WORDING_REGEX",
                                    norm_path,
                                    node.lineno,
                                    f"Prompt regex shortcut {tgt.id} is banned in subcortical/ (5.5).",
                                )
                            )

                if isinstance(node, ast.keyword) and node.arg == "calibration_ece":
                    src_seg = ast.get_source_segment(source, node.value) or ""
                    if "0.05" in src_seg and "0.001" in src_seg:
                        findings.append(
                            AstFirewallFinding(
                                "BANNED_FORMULA_ECE",
                                norm_path,
                                node.lineno,
                                "Formula-synthesized calibration_ece is banned (4.5).",
                            )
                        )

            if 'f"{context_ids[-2]} + {context_ids[-1]}"' in source:
                lineno = next(
                    (i for i, ln in enumerate(source.splitlines(), 1) if 'f"{context_ids[-2]} + {context_ids[-1]}"' in ln),
                    0,
                )
                findings.append(
                    AstFirewallFinding(
                        "BANNED_TOKEN_ID_ARITH_FALLBACK",
                        norm_path,
                        lineno,
                        "Raw vocab token-ID arithmetic fallback is banned (2.6).",
                    )
                )

    return findings


def verify_required_tracked_files(repo_root: Path | str) -> List[str]:
    root = Path(repo_root)
    return [rel for rel in REQUIRED_TRACKED_FILES if not (root / rel).is_file()]


def verify_secret_hygiene(paths: Sequence[Path | str]) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    for raw in paths:
        p = Path(raw)
        files = [p] if p.is_file() else sorted(p.rglob("*"))
        for fp in files:
            if not fp.is_file() or fp.suffix in {".safetensors", ".pt", ".pth", ".bin", ".pyc"}:
                continue
            if fp.stat().st_size > 5 * 1024 * 1024:
                continue
            try:
                text = fp.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for label, pat in _SECRET_PATTERNS:
                for m in pat.finditer(text):
                    hits.append({"file": str(fp), "kind": label, "offset": m.start()})
    return hits
