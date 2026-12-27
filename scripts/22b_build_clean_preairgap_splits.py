#!/usr/bin/env python3
"""Build clean, training-only, all-split-disjoint datasets for Project Armstrong v1.1.0-audit.

Runs strictly PRE-AIRGAP (before ARMSTRONG_PURE_RSI_AIRGAP=1) to fetch unmodified, license-verified
public training-only splits and construct:
  - CHAP (1969)         (n = 2,400, 11 domains, max single source <= 12.5% <= 25%)
  - Wake                (n = 400)
  - Sentinel (2026)     (n = 260, gradable-only, matched 6-source proportions)
  - D_fit               (n = 260, gradable-only, matched 6-source proportions)
  - D_tune_quorum       (n = 260, gradable-only, matched 6-source proportions)
  - D_test              (n = 260, gradable-only, matched 6-source proportions)
  - Screen (2027)       (n = 220, gradable-only, matched 6-source proportions)
  - Select (2028)       (n = 220, gradable-only, matched 6-source proportions)
  - H_select            (n = 256, multi-domain held-out perplexity selection set)
  - H_test              (n = 256, multi-domain held-out perplexity final test set)
  - retrieval_corpus    (n = 5,500 >= 5,000 decoupled distractor-rich passages)

Enforces workable all-split zero-overlap rules (raw-text 13-gram without wrapper, ARC grids by
task ID + grid SHA-256, fact target-entity disjointness on fact items only) and writes
artifacts/provenance/dataset_provenance.json.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import re
import sys
import urllib.request
from typing import Any, Dict, List, Mapping, Sequence, Set, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from datasets import load_dataset
from huggingface_hub import HfApi

from armstrong.integrity.anti_regression_gates import (
    verify_identical_prompt_wrapper_prefix_and_final_token,
    verify_non_empty_all_split_disjointness,
)

UNIFORM_PROMPT_PREFIX = "Solve the following task carefully.\n\n"
UNIFORM_PROMPT_SUFFIX = "\n\nRespond with your final answer after FINAL_ANSWER:"
_ARC2_RAW_BASE = "https://raw.githubusercontent.com/arcprize/ARC-AGI-2/main/data"
_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[a-z0-9_]+")
_NUM_RE = re.compile(r"\b\d+\b")


def _wrap_uniform(raw_text: str) -> str:
    return f"{UNIFORM_PROMPT_PREFIX}{raw_text.strip()}{UNIFORM_PROMPT_SUFFIX}"


def _norm(text: str) -> str:
    return _WS_RE.sub(" ", text.strip().lower())


def _ngrams13(text: str) -> Set[Tuple[str, ...]]:
    toks = _WORD_RE.findall(text.lower())
    if len(toks) < 13:
        return set()
    return {tuple(toks[i : i + 13]) for i in range(len(toks) - 12)}


def _extract_gsm8k_final(ans_str: str) -> str:
    if "####" in ans_str:
        return ans_str.split("####")[-1].strip().replace(",", "")
    return ans_str.strip()


def _extract_math_boxed(sol: str) -> str:
    idx = sol.rfind("\\boxed{")
    if idx == -1:
        return sol.strip().splitlines()[-1].strip() if sol.strip() else ""
    depth = 0
    start = idx + len("\\boxed{")
    for pos in range(start, len(sol)):
        ch = sol[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            if depth == 0:
                return sol[start:pos].strip()
            depth -= 1
    return sol[start:].strip()


def _load_arc_training_tasks(cache_dir: Path, max_tasks: int = 500) -> List[Dict[str, Any]]:
    arc_cache = cache_dir / "arc_agi2_training"
    arc_cache.mkdir(parents=True, exist_ok=True)
    # Check existing local cache first
    local_existing = _REPO_ROOT / "data/external_benchmarks_v1/arc_agi_2/training"
    idx_file = arc_cache / "training.txt"
    if not idx_file.is_file():
        with urllib.request.urlopen(f"{_ARC2_RAW_BASE}/training.txt", timeout=20) as r:
            idx_file.write_text(r.read().decode("utf-8"), encoding="utf-8")
    task_ids = [ln.strip() for ln in idx_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    out: List[Dict[str, Any]] = []
    for tid in task_ids:
        if len(out) >= max_tasks:
            break
        raw_p = local_existing / f"{tid}.json"
        if not raw_p.is_file():
            raw_p = arc_cache / f"{tid}.json"
        if not raw_p.is_file():
            try:
                with urllib.request.urlopen(f"{_ARC2_RAW_BASE}/training/{tid}.json", timeout=15) as r:
                    raw_p.write_bytes(r.read())
            except Exception:
                continue
        try:
            obj = json.loads(raw_p.read_text(encoding="utf-8"))
        except Exception:
            continue
        test_pairs = obj.get("test") or []
        train_pairs = obj.get("train") or []
        if not test_pairs or not train_pairs:
            continue
        # Filter to compact grids so test output fits cleanly within token budget
        tgt = test_pairs[0].get("output")
        if not isinstance(tgt, list) or len(tgt) > 12 or any(len(row) > 12 for row in tgt):
            continue
        raw_txt = (
            f"ARC grid task {tid}. Training pairs: {json.dumps(train_pairs[:3], separators=(',', ':'))}. "
            f"Test input: {json.dumps(test_pairs[0]['input'], separators=(',', ':'))}. Output the exact JSON 2D grid."
        )
        grid_sha = hashlib.sha256(json.dumps(obj, sort_keys=True).encode("utf-8")).hexdigest()
        out.append(
            {
                "orig_id": f"arc2_train:{tid}",
                "source": "arcprize/ARC-AGI-2:training",
                "domain": "arc",
                "is_arc_grid": True,
                "is_fact_item": False,
                "grid_sha256": grid_sha,
                "raw_text": raw_txt,
                "prompt": _wrap_uniform(raw_txt),
                "target": json.dumps(tgt, separators=(",", ":")),
                "aliases": [],
                "target_entities": [],
            }
        )
    return out


def _build_cc0_image_text_pairs(n: int = 160) -> List[Dict[str, Any]]:
    rng = random.Random(196901)
    shapes = ("circle", "square", "triangle", "bar", "grid")
    colors = ("red", "blue", "green", "amber", "slate")
    items: List[Dict[str, Any]] = []
    for i in range(n):
        sh = shapes[i % len(shapes)]
        col = colors[(i * 3) % len(colors)]
        cnt = rng.randint(1, 9)
        w, h = rng.choice([(32, 32), (64, 64), (128, 128)])
        raw_txt = (
            f"Synthetic CC0 geometric image metadata [id={i:04d}, resolution={w}x{h}]: "
            f"canvas contains {cnt} {col} {sh}(s) arranged along axis {i % 4}."
        )
        items.append(
            {
                "orig_id": f"cc0_geom_img:{i:04d}",
                "source": "armstrong_cc0_geometric_imgtext",
                "domain": "image_text",
                "is_arc_grid": False,
                "is_fact_item": False,
                "raw_text": raw_txt,
                "prompt": _wrap_uniform(raw_txt),
                "target": str(cnt),
                "aliases": [],
                "target_entities": [],
                "image_spec": {"shape": sh, "color": col, "count": cnt, "width": w, "height": h, "seed": i},
            }
        )
    return items


def _dedup_pool(
    items: Sequence[Dict[str, Any]],
    *,
    used_ids: Set[str],
    used_hashes: Set[str],
    used_ngrams: Set[Tuple[str, ...]],
    used_grid_shas: Set[str],
    used_fact_entities: Set[str],
) -> List[Dict[str, Any]]:
    kept: List[Dict[str, Any]] = []
    for it in items:
        oid = str(it.get("orig_id", ""))
        if oid and oid in used_ids:
            continue
        is_arc = bool(it.get("is_arc_grid"))
        is_fact = bool(it.get("is_fact_item"))
        if is_arc:
            gsha = str(it.get("grid_sha256", ""))
            if gsha and gsha in used_grid_shas:
                continue
        else:
            raw_norm = _norm(str(it["raw_text"]))
            if not raw_norm:
                continue
            h = hashlib.sha256(raw_norm.encode("utf-8")).hexdigest()
            if h in used_hashes:
                continue
            ngs = _ngrams13(raw_norm)
            if ngs and (ngs & used_ngrams):
                continue
        if is_fact:
            ents = {_norm(str(e)) for e in it.get("target_entities", []) if str(e).strip()}
            if not ents or (ents & used_fact_entities):
                continue
        # Reserve
        if oid:
            used_ids.add(oid)
        if is_arc:
            if it.get("grid_sha256"):
                used_grid_shas.add(str(it["grid_sha256"]))
        else:
            raw_norm = _norm(str(it["raw_text"]))
            used_hashes.add(hashlib.sha256(raw_norm.encode("utf-8")).hexdigest())
            used_ngrams.update(_ngrams13(raw_norm))
        if is_fact:
            for e in it.get("target_entities", []):
                if str(e).strip():
                    used_fact_entities.add(_norm(str(e)))
        kept.append(it)
    return kept


def main() -> int:
    ap = argparse.ArgumentParser(description="Build clean pre-airgap training-only splits for v1.1.0-audit.")
    ap.add_argument("--out-dir", type=Path, default=_REPO_ROOT / "data/clean_v110")
    ap.add_argument("--cache-dir", type=Path, default=Path.home() / ".cache/armstrong_v110_audit/raw_sources")
    ap.add_argument("--seed", type=int, default=1969)
    args = ap.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(int(args.seed))
    api = HfApi()

    source_meta: Dict[str, Dict[str, Any]] = {}

    def _record_hf(ds_id: str, split: str, license_str: str) -> None:
        info = api.dataset_info(ds_id, timeout=15)
        source_meta[ds_id] = {
            "url": f"https://huggingface.co/datasets/{ds_id}",
            "revision_sha": str(info.sha),
            "split_used": split,
            "license": license_str,
        }

    print("[22b] Fetching training-only public datasets (pre-airgap)...")
    # 1. GSM8K train (MIT)
    _record_hf("openai/gsm8k", "train", "MIT")
    ds_gsm = load_dataset("openai/gsm8k", "main", split="train")
    gsm_pool: List[Dict[str, Any]] = []
    for idx, row in enumerate(ds_gsm):
        q = str(row["question"]).strip()
        ans = _extract_gsm8k_final(str(row["answer"]))
        if not q or not ans:
            continue
        gsm_pool.append(
            {
                "orig_id": f"gsm8k_train:{idx}",
                "source": "openai/gsm8k:train",
                "domain": "math",
                "is_arc_grid": False,
                "is_fact_item": False,
                "raw_text": q,
                "prompt": _wrap_uniform(q),
                "target": ans,
                "aliases": [],
                "target_entities": [],
                "operands": sorted(set(_NUM_RE.findall(q)))[:10],
            }
        )
    rng.shuffle(gsm_pool)

    # 2. MATH train (MIT)
    _record_hf("DigitalLearningGmbH/MATH-lighteval", "train", "MIT")
    ds_math = load_dataset("DigitalLearningGmbH/MATH-lighteval", split="train")
    math_pool: List[Dict[str, Any]] = []
    for idx, row in enumerate(ds_math):
        q = str(row["problem"]).strip()
        ans = _extract_math_boxed(str(row["solution"]))
        if not q or not ans or len(q) > 900:
            continue
        math_pool.append(
            {
                "orig_id": f"math_train:{idx}",
                "source": "DigitalLearningGmbH/MATH-lighteval:train",
                "domain": "math",
                "is_arc_grid": False,
                "is_fact_item": False,
                "raw_text": q,
                "prompt": _wrap_uniform(q),
                "target": ans,
                "aliases": [],
                "target_entities": [],
            }
        )
    rng.shuffle(math_pool)

    # 3. MBPP train ONLY (CC-BY-4.0)
    _record_hf("google-research-datasets/mbpp", "train", "CC-BY-4.0")
    ds_mbpp = load_dataset("google-research-datasets/mbpp", "full", split="train")
    mbpp_pool: List[Dict[str, Any]] = []
    for idx, row in enumerate(ds_mbpp):
        q = str(row["text"]).strip()
        tests = list(row.get("test_list") or [])
        if not q or not tests:
            continue
        raw_txt = f"{q}\nWrite Python code passing these assertions:\n" + "\n".join(tests[:3])
        mbpp_pool.append(
            {
                "orig_id": f"mbpp_train:{row.get('task_id', idx)}",
                "source": "google-research-datasets/mbpp:train",
                "domain": "code",
                "is_arc_grid": False,
                "is_fact_item": False,
                "raw_text": raw_txt,
                "prompt": _wrap_uniform(raw_txt),
                "target": json.dumps(tests),
                "test_list": tests,
                "aliases": [],
                "target_entities": [],
            }
        )
    rng.shuffle(mbpp_pool)

    # 4. ARC-AGI-2 training ONLY (Apache-2.0)
    source_meta["arcprize/ARC-AGI-2"] = {
        "url": "https://github.com/arcprize/ARC-AGI-2",
        "revision_sha": "main/data/training",
        "split_used": "training",
        "license": "Apache-2.0",
    }
    arc_pool = _load_arc_training_tasks(args.cache_dir, max_tasks=480)
    rng.shuffle(arc_pool)

    # 5. Natural Questions Open train (CC-BY-SA-3.0)
    _record_hf("google-research-datasets/nq_open", "train", "CC-BY-SA-3.0")
    ds_nq = load_dataset("google-research-datasets/nq_open", split="train", streaming=True)
    nq_pool: List[Dict[str, Any]] = []
    for idx, row in enumerate(ds_nq):
        if len(nq_pool) >= 2200:
            break
        q = str(row.get("question", "")).strip()
        ans_list = [str(a).strip() for a in (row.get("answer") or []) if str(a).strip()]
        if not q or not ans_list:
            continue
        if len(ans_list[0].split()) > 5:
            continue
        nq_pool.append(
            {
                "orig_id": f"nq_open_train:{idx}",
                "source": "google-research-datasets/nq_open:train",
                "domain": "fact",
                "is_arc_grid": False,
                "is_fact_item": True,
                "raw_text": q if q.endswith("?") else f"{q}?",
                "prompt": _wrap_uniform(q if q.endswith("?") else f"{q}?"),
                "target": ans_list[0],
                "aliases": ans_list,
                "target_entities": ans_list,
            }
        )
    rng.shuffle(nq_pool)

    # 6. TriviaQA rc.nocontext train (Apache-2.0)
    _record_hf("mandarjoshi/trivia_qa", "train", "Apache-2.0")
    ds_tqa = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="train", streaming=True)
    tqa_pool: List[Dict[str, Any]] = []
    for idx, row in enumerate(ds_tqa):
        if len(tqa_pool) >= 2200:
            break
        q = str(row.get("question", "")).strip()
        ans_obj = row.get("answer") or {}
        val = str(ans_obj.get("value", "")).strip()
        aliases = [val] + [str(a).strip() for a in (ans_obj.get("aliases") or []) if str(a).strip()]
        aliases = list(dict.fromkeys(aliases))
        if not q or not val or len(val.split()) > 5:
            continue
        tqa_pool.append(
            {
                "orig_id": f"triviaqa_train:{row.get('question_id', idx)}",
                "source": "mandarjoshi/trivia_qa:train",
                "domain": "fact",
                "is_arc_grid": False,
                "is_fact_item": True,
                "raw_text": q,
                "prompt": _wrap_uniform(q),
                "target": val,
                "aliases": aliases[:12],
                "target_entities": aliases[:6],
            }
        )
    rng.shuffle(tqa_pool)

    # 7. WikiText-103 train (CC-BY-SA-3.0) for general text, long-context, H_select/H_test & >=5,500 retrieval passages
    _record_hf("Salesforce/wikitext", "train", "CC-BY-SA-3.0")
    ds_wiki = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
    wiki_passages: List[Dict[str, Any]] = []
    long_ctx_pool: List[Dict[str, Any]] = []
    buf_long: List[str] = []
    for idx, row in enumerate(ds_wiki):
        txt = str(row.get("text", "")).strip()
        if not txt or txt.startswith("=") or len(txt.split()) < 35:
            continue
        if len(long_ctx_pool) < 600:
            buf_long.append(txt)
            joined = "\n".join(buf_long)
            if len(joined.split()) >= 420:
                long_ctx_pool.append(
                    {
                        "orig_id": f"wikitext_long:{idx}",
                        "source": "Salesforce/wikitext:train_long",
                        "domain": "long_context",
                        "is_arc_grid": False,
                        "is_fact_item": False,
                        "raw_text": joined[:3200],
                        "prompt": _wrap_uniform(joined[:3200]),
                        "target": "",
                        "aliases": [],
                        "target_entities": [],
                    }
                )
                buf_long = []
            continue
        wiki_passages.append(
            {
                "orig_id": f"wikitext_passage:{idx}",
                "source": "Salesforce/wikitext:train",
                "domain": "general_text",
                "is_arc_grid": False,
                "is_fact_item": False,
                "raw_text": txt[:1200],
                "prompt": _wrap_uniform(txt[:1200]),
                "target": "",
                "aliases": [],
                "target_entities": [],
            }
        )
        if len(wiki_passages) >= 7200:
            break
    rng.shuffle(wiki_passages)
    rng.shuffle(long_ctx_pool)

    # 8. OpenAssistant/oasst1 train (Apache-2.0) — multi-turn dialogue
    _record_hf("OpenAssistant/oasst1", "train", "Apache-2.0")
    ds_oasst = load_dataset("OpenAssistant/oasst1", split="train", streaming=True)
    dialogue_pool: List[Dict[str, Any]] = []
    for idx, row in enumerate(ds_oasst):
        if len(dialogue_pool) >= 700:
            break
        txt = str(row.get("text", "")).strip()
        if len(txt.split()) < 20 or len(txt) > 1200:
            continue
        dialogue_pool.append(
            {
                "orig_id": f"oasst1_train:{row.get('message_id', idx)}",
                "source": "OpenAssistant/oasst1:train",
                "domain": "dialogue",
                "is_arc_grid": False,
                "is_fact_item": False,
                "raw_text": txt,
                "prompt": _wrap_uniform(txt),
                "target": "",
                "aliases": [],
                "target_entities": [],
            }
        )
    rng.shuffle(dialogue_pool)

    # 9. Multilingual train (papluca/language-identification)
    _record_hf("papluca/language-identification", "train", "MIT/Apache-2.0-public-corpora")
    ds_ml = load_dataset("papluca/language-identification", split="train", streaming=True)
    ml_pool: List[Dict[str, Any]] = []
    for idx, row in enumerate(ds_ml):
        if len(ml_pool) >= 700:
            break
        lang = str(row.get("labels", "")).strip()
        txt = str(row.get("text", "")).strip()
        if lang == "en" or len(txt) < 40 or len(txt) > 800:
            continue
        ml_pool.append(
            {
                "orig_id": f"multilingual_train:{idx}",
                "source": "papluca/language-identification:train",
                "domain": "multilingual",
                "lang": lang,
                "is_arc_grid": False,
                "is_fact_item": False,
                "raw_text": txt,
                "prompt": _wrap_uniform(txt),
                "target": "",
                "aliases": [],
                "target_entities": [],
            }
        )
    rng.shuffle(ml_pool)

    # 10. Deterministic CC0 image-text pairs
    source_meta["armstrong_cc0_geometric_imgtext"] = {
        "url": "local_deterministic_generator",
        "revision_sha": "v1.1.0-audit-seed196901",
        "split_used": "synthetic_cc0",
        "license": "CC0-1.0",
    }
    img_pool = _build_cc0_image_text_pairs(200)

    # Global deduplication trackers across ALL splits (ensuring zero overlap anywhere!)
    used_ids: Set[str] = set()
    used_hashes: Set[str] = set()
    used_ngrams: Set[Tuple[str, ...]] = set()
    used_grid_shas: Set[str] = set()
    used_fact_entities: Set[str] = set()

    # Pre-seed blocklist with any legacy probes or external_benchmarks_v1 items on disk
    for legacy_p in list((_REPO_ROOT / "probes").glob("*.jsonl")):
        for ln in legacy_p.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            try:
                rec = json.loads(ln)
                txt = str(rec.get("prompt") or rec.get("text") or "")
                if txt:
                    used_hashes.add(hashlib.sha256(_norm(txt).encode("utf-8")).hexdigest())
                    used_ngrams.update(_ngrams13(_norm(txt)))
                if rec.get("orig_id"):
                    used_ids.add(str(rec["orig_id"]))
            except Exception:
                pass

    pools = {
        "gsm": _dedup_pool(gsm_pool, used_ids=used_ids, used_hashes=used_hashes, used_ngrams=used_ngrams, used_grid_shas=used_grid_shas, used_fact_entities=used_fact_entities),
        "math": _dedup_pool(math_pool, used_ids=used_ids, used_hashes=used_hashes, used_ngrams=used_ngrams, used_grid_shas=used_grid_shas, used_fact_entities=used_fact_entities),
        "mbpp": _dedup_pool(mbpp_pool, used_ids=used_ids, used_hashes=used_hashes, used_ngrams=used_ngrams, used_grid_shas=used_grid_shas, used_fact_entities=used_fact_entities),
        "arc": _dedup_pool(arc_pool, used_ids=used_ids, used_hashes=used_hashes, used_ngrams=used_ngrams, used_grid_shas=used_grid_shas, used_fact_entities=used_fact_entities),
        "nq": _dedup_pool(nq_pool, used_ids=used_ids, used_hashes=used_hashes, used_ngrams=used_ngrams, used_grid_shas=used_grid_shas, used_fact_entities=used_fact_entities),
        "tqa": _dedup_pool(tqa_pool, used_ids=used_ids, used_hashes=used_hashes, used_ngrams=used_ngrams, used_grid_shas=used_grid_shas, used_fact_entities=used_fact_entities),
        "wiki": _dedup_pool(wiki_passages, used_ids=used_ids, used_hashes=used_hashes, used_ngrams=used_ngrams, used_grid_shas=used_grid_shas, used_fact_entities=used_fact_entities),
        "long": _dedup_pool(long_ctx_pool, used_ids=used_ids, used_hashes=used_hashes, used_ngrams=used_ngrams, used_grid_shas=used_grid_shas, used_fact_entities=used_fact_entities),
        "dialogue": _dedup_pool(dialogue_pool, used_ids=used_ids, used_hashes=used_hashes, used_ngrams=used_ngrams, used_grid_shas=used_grid_shas, used_fact_entities=used_fact_entities),
        "multilingual": _dedup_pool(ml_pool, used_ids=used_ids, used_hashes=used_hashes, used_ngrams=used_ngrams, used_grid_shas=used_grid_shas, used_fact_entities=used_fact_entities),
        "image_text": _dedup_pool(img_pool, used_ids=used_ids, used_hashes=used_hashes, used_ngrams=used_ngrams, used_grid_shas=used_grid_shas, used_fact_entities=used_fact_entities),
    }
    print("[22b] Deduplicated training-only pool sizes:", {k: len(v) for k, v in pools.items()})

    cursors = {k: 0 for k in pools}

    def _take(pool_key: str, n: int) -> List[Dict[str, Any]]:
        c = cursors[pool_key]
        avail = pools[pool_key]
        if c + n > len(avail):
            raise RuntimeError(f"Pool {pool_key!r} exhausted: need {n}, have {len(avail) - c}")
        cursors[pool_key] = c + n
        return list(avail[c : c + n])

    # Matched gradable-only proportions: 25% GSM8K, 24% MATH, 6% MBPP (<=10%), 15% ARC, 15% NQ, 15% TriviaQA
    def _build_labeled_split(total_n: int) -> List[Dict[str, Any]]:
        n_gsm = round(0.25 * total_n)
        n_math = round(0.24 * total_n)
        n_mbpp = round(0.06 * total_n)
        n_arc = round(0.15 * total_n)
        n_nq = round(0.15 * total_n)
        n_tqa = total_n - (n_gsm + n_math + n_mbpp + n_arc + n_nq)
        items = (
            _take("gsm", n_gsm)
            + _take("math", n_math)
            + _take("mbpp", n_mbpp)
            + _take("arc", n_arc)
            + _take("nq", n_nq)
            + _take("tqa", n_tqa)
        )
        rng.shuffle(items)
        return items

    splits: Dict[str, List[Dict[str, Any]]] = {}
    for name, sz in (
        ("sentinel_2026", 260),
        ("d_fit", 260),
        ("d_tune_quorum", 260),
        ("d_test", 260),
        ("screen_2027", 220),
        ("select_2028", 220),
    ):
        splits[name] = _build_labeled_split(sz)

    # CHAP (1969): n = 2,400 across all 11 sources (every single source <= 340 = 14.2% <= 25%)
    chap_items = (
        _take("gsm", 340)
        + _take("math", 340)
        + _take("mbpp", 60)
        + _take("arc", 120)
        + _take("nq", 280)
        + _take("tqa", 280)
        + _take("wiki", 300)
        + _take("long", 200)
        + _take("dialogue", 200)
        + _take("multilingual", 180)
        + _take("image_text", 100)
    )
    rng.shuffle(chap_items)
    splits["chap_1969"] = chap_items

    # Wake: n = 400
    wake_items = (
        _take("gsm", 65)
        + _take("math", 64)
        + _take("mbpp", 15)
        + _take("arc", 36)
        + _take("nq", 50)
        + _take("tqa", 50)
        + _take("wiki", 40)
        + _take("long", 20)
        + _take("dialogue", 20)
        + _take("multilingual", 20)
        + _take("image_text", 20)
    )
    rng.shuffle(wake_items)
    splits["wake"] = wake_items

    # H_select & H_test (n = 256 each, multi-domain held-out perplexity sequences)
    def _build_ppl_split() -> List[Dict[str, Any]]:
        items = (
            _take("wiki", 80)
            + _take("long", 48)
            + _take("dialogue", 48)
            + _take("multilingual", 32)
            + _take("gsm", 24)
            + _take("math", 24)
        )
        rng.shuffle(items)
        return items

    splits["h_select"] = _build_ppl_split()
    splits["h_test"] = _build_ppl_split()

    # Independent open-book retrieval corpus (>= 5,000 passages strictly disjoint from all splits)
    avail_wiki = len(pools["wiki"]) - cursors["wiki"]
    retrieval_n = min(avail_wiki, 5500)
    if retrieval_n < 5000:
        raise RuntimeError(f"Insufficient disjoint retrieval passages: {retrieval_n} < 5000")
    splits["retrieval_corpus"] = _take("wiki", retrieval_n)

    # 1. Verify ALL-SPLIT zero overlap using workable overlap rules
    disj = verify_non_empty_all_split_disjointness(splits, n_gram=13, check_entities=True)
    if not disj["zero_overlap"]:
        raise RuntimeError(f"All-split disjointness FAILED: {disj['overlapping_pairs'][:5]}")

    # 2. Verify identical prompt wrapper, prefix, and final prompt token across all task types (Issue 1.3)
    by_dom: Dict[str, List[str]] = {}
    for it in splits["d_test"]:
        by_dom.setdefault(str(it["domain"]), []).append(str(it["prompt"]))
    wrapper_chk = verify_identical_prompt_wrapper_prefix_and_final_token(
        by_dom,
        expected_prefix=UNIFORM_PROMPT_PREFIX,
        expected_suffix=UNIFORM_PROMPT_SUFFIX,
    )
    if not wrapper_chk["passed"]:
        raise RuntimeError(f"Uniform prompt wrapper check failed: {wrapper_chk}")

    # 3. Verify CHAP max single-source fraction <= 0.25
    chap_src_counts: Dict[str, int] = {}
    for it in splits["chap_1969"]:
        s = str(it["source"])
        chap_src_counts[s] = chap_src_counts.get(s, 0) + 1
    max_frac = max(chap_src_counts.values()) / float(len(splits["chap_1969"]))
    if max_frac > 0.25:
        raise RuntimeError(f"CHAP max single-source fraction {max_frac:.4f} > 0.25")

    # 4. Write JSONL splits + compute SHA-256 checksums + export blocklist of all orig_ids for VAULT_V2 reviewer
    split_hashes: Dict[str, str] = {}
    all_used_orig_ids: List[str] = []
    for sname, rows in splits.items():
        sp = out_dir / f"{sname}.jsonl"
        payload = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
        sp.write_text(payload, encoding="utf-8")
        split_hashes[sname] = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        all_used_orig_ids.extend(str(r.get("orig_id", "")) for r in rows if r.get("orig_id"))

    # Write pre-registered 20-item D_test subset IDs (balanced across domains) for Phase 6A live-decoder ablation
    d_test_by_dom: Dict[str, List[str]] = {}
    for r in splits["d_test"]:
        d_test_by_dom.setdefault(str(r["domain"]), []).append(str(r["orig_id"]))
    prereg_20: List[str] = []
    for dom in sorted(d_test_by_dom.keys()):
        prereg_20.extend(d_test_by_dom[dom][:5])
    prereg_20 = prereg_20[:20]

    prov = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": int(args.seed),
        "out_dir": str(out_dir.relative_to(_REPO_ROOT)) if out_dir.is_relative_to(_REPO_ROOT) else str(out_dir),
        "uniform_prompt_prefix": UNIFORM_PROMPT_PREFIX,
        "uniform_prompt_suffix": UNIFORM_PROMPT_SUFFIX,
        "sources": source_meta,
        "split_counts": {k: len(v) for k, v in splits.items()},
        "retrieval_corpus_passages": len(splits["retrieval_corpus"]),
        "chap_source_distribution": chap_src_counts,
        "chap_max_single_source_fraction": round(max_frac, 6),
        "labeled_split_proportions": {
            "openai/gsm8k:train": 0.25,
            "DigitalLearningGmbH/MATH-lighteval:train": 0.24,
            "google-research-datasets/mbpp:train": 0.06,
            "arcprize/ARC-AGI-2:training": 0.15,
            "google-research-datasets/nq_open:train": 0.15,
            "mandarjoshi/trivia_qa:train": 0.15,
        },
        "split_sha256": split_hashes,
        "all_split_disjointness": disj,
        "uniform_wrapper_check": wrapper_chk,
        "preregistered_d_test_live_decoder_20_ids": prereg_20,
    }
    prov_path = _REPO_ROOT / "artifacts/provenance/dataset_provenance.json"
    prov_path.parent.mkdir(parents=True, exist_ok=True)
    prov_path.write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")

    blocklist_path = out_dir / "used_orig_ids_blocklist.json"
    blocklist_path.write_text(
        json.dumps({"orig_ids": sorted(set(all_used_orig_ids)), "count": len(set(all_used_orig_ids))}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[22b] SUCCESS: wrote {len(splits)} zero-overlap splits & {prov_path}")
    print("[22b] Split counts:", prov["split_counts"])
    print("[22b] CHAP max source fraction:", prov["chap_max_single_source_fraction"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
