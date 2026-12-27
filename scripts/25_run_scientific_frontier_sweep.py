#!/usr/bin/env python3
"""
Project Armstrong — v1.0.0-alpha Two-Way Scientific Frontier Sweep & Discovery Lab.

Prong A (Pre-Airgap Open Scientific Index Sweep):
  Queries the open arXiv API (<= 1 req / 3s) across cs.AI, cs.LG, cs.NE, cs.CL, cs.RO,
  cs.AR, and q-bio.NC plus the 12 core anchor preprints and local repository receipts,
  scoring each breakthrough on Zero-SGD feasibility, Intelligence-per-Byte, FLOP savings,
  and Blackwell RTX 5090 (32 GB GDDR7, 1,792 GB/s, sm_120 NVFP4) leverage. Writes:
    - <output-dir>/inbound_science_matrix.json
    - <output-dir>/SCIENTIFIC_FRONTIER_SWEEP_2026.md

Prong B (Strictly Air-Gapped Experimental Discovery Lab):
  Engages ``AirGappedExecutionGuard`` (``ARMSTRONG_PURE_RSI_AIRGAP=1``) and executes
  all 4 falsifiable experimental discovery protocols from
  ``armstrong.experimental.experimental_discovery_lab``, verifies Ring-0 SHA-256 (5/5),
  Ring-1 AST anti-cheat firewall (0 violations), and secret scan hygiene. Writes:
    - <output-dir>/experimental_discovery_report.json
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from armstrong.rsi.airgap_guard import AirGappedExecutionGuard
from armstrong.rsi.ring0_evaluator import RING0_PROTECTED_FILES, audit_ring1_tree, verify_integrity
from armstrong.experimental.experimental_discovery_lab import run_all_discovery_experiments

ARXIV_API_URL = "https://export.arxiv.org/api/query"
ARXIV_CATEGORIES: Tuple[str, ...] = (
    "cs.AI",
    "cs.LG",
    "cs.NE",
    "cs.CL",
    "cs.RO",
    "cs.AR",
    "q-bio.NC",
)
ANCHOR_ARXIV_IDS: Tuple[str, ...] = (
    "2609.16217",
    "2601.00426",
    "2609.32253",
    "2612.21007",
    "2611.09825",
    "2611.18972",
    "2611.26857",
    "2610.33046",
    "2609.26457",
    "2607.07316",
    "2602.10576",
    "2605.29184",
)

# Pillar scoring specs (1-10 scale) for verified inbound breakthroughs
PILLAR_SPECS: Dict[str, Dict[str, Any]] = {
    "2609.16217": {
        "pillar": "A_glial_dendritic_neuroscience",
        "short_name": "Neural-Astrocyte Hybrid Automata",
        "zero_sgd": 9.5,
        "intel_per_byte": 9.0,
        "flop_savings": 8.5,
        "rtx5090_leverage": 7.5,
        "armstrong_target": "src/armstrong/subcortical/astrocyte_switchboard.py",
        "caveat": "Tuned calcium decay must clear on real progress to avoid aborting valid deep reasoning chains.",
    },
    "2601.00426": {
        "pillar": "A_glial_dendritic_neuroscience",
        "short_name": "RMAAT Astromorphic Hebbian Compression",
        "zero_sgd": 8.5,
        "intel_per_byte": 9.0,
        "flop_savings": 8.0,
        "rtx5090_leverage": 8.0,
        "armstrong_target": "src/armstrong/subcortical/astrocyte_switchboard.py + SWR buffer",
        "caveat": "Full AMRB training requires backprop; Armstrong adopts zero-SGD calcium-gated replay compression.",
    },
    "2609.32253": {
        "pillar": "A_glial_dendritic_neuroscience",
        "short_name": "DS-VLA Two-Branch Dendritic Spiking",
        "zero_sgd": 8.0,
        "intel_per_byte": 8.5,
        "flop_savings": 8.0,
        "rtx5090_leverage": 8.5,
        "armstrong_target": "src/armstrong/subcortical/astrocyte_switchboard.py (HOUSE-Bench bridge)",
        "caveat": "Neuron-wise shared inhibition translates directly; full VLA weights need robotics sim calibration.",
    },
    "2612.21007": {
        "pillar": "B_closed_gate_swiglu_bitmasks",
        "short_name": "CATS+MaskedFold (1-Bit Closed-Gate SwiGLU)",
        "zero_sgd": 10.0,
        "intel_per_byte": 9.5,
        "flop_savings": 9.5,
        "rtx5090_leverage": 9.5,
        "armstrong_target": "shared_expert + 640 KB nested SwiGLU bitmask cartridge",
        "caveat": "Paper explicitly notes routed MoE experts remix biases via router probs; apply static bias folding primarily to always-active shared_expert & closed-gate bands.",
    },
    "2611.09825": {
        "pillar": "C_blackwell_fp4_kv_carrier_nvme",
        "short_name": "BitDecoding-FP4 (Native E2M1 KV + Transposed Softmax)",
        "zero_sgd": 9.0,
        "intel_per_byte": 9.5,
        "flop_savings": 9.0,
        "rtx5090_leverage": 10.0,
        "armstrong_target": "10 Full-Attn layers of Qwen3.5 hybrid KV cache (sm_120 NVFP4)",
        "caveat": "E4M3 probability scaling & Dual-Residual Q require fused Triton/CUDA kernel on RTX 5090 sm_120.",
    },
    "2611.18972": {
        "pillar": "C_blackwell_fp4_kv_carrier_nvme",
        "short_name": "NVFP4-MLA (10% Selective Outlier Residuals)",
        "zero_sgd": 9.0,
        "intel_per_byte": 9.0,
        "flop_savings": 8.5,
        "rtx5090_leverage": 9.5,
        "armstrong_target": "Selective RoPE-channel FP16/NVFP4 residuals on 10 Full-Attn layers",
        "caveat": "2D quantization blocks designed for MLA; adapt to GQA 2-KV-head geometry in Qwen3.6.",
    },
    "2611.26857": {
        "pillar": "C_blackwell_fp4_kv_carrier_nvme",
        "short_name": "CarrierKV (Pre-RoPE Positional Carrier Decomposition)",
        "zero_sgd": 9.5,
        "intel_per_byte": 10.0,
        "flop_savings": 9.5,
        "rtx5090_leverage": 10.0,
        "armstrong_target": "Pre-RoPE key path + NEXTN speculative O_DIRECT cold-page prefetch",
        "caveat": "Crucial paper finding: naive Hadamard rotation on un-decomposed RoPE keys worsens 32K RULER (79.4 -> 57.7); remove carrier BEFORE Hadamard rotation.",
    },
    "2610.33046": {
        "pillar": "D_state_preserving_rsi",
        "short_name": "Organon (Spatiotemporal RSI Discovery Agent)",
        "zero_sgd": 9.0,
        "intel_per_byte": 8.5,
        "flop_savings": 8.0,
        "rtx5090_leverage": 8.5,
        "armstrong_target": "Rung-5 meta-policy + HyperArchive self-revision loop",
        "caveat": "Self-revising search procedures must stay strictly inside Ring-0 SHA-256 + AST anti-cheat firewall.",
    },
    "2609.26457": {
        "pillar": "D_state_preserving_rsi",
        "short_name": "AIDE^2 (RSI of AI Research Agents)",
        "zero_sgd": 8.5,
        "intel_per_byte": 8.5,
        "flop_savings": 7.5,
        "rtx5090_leverage": 8.0,
        "armstrong_target": "Cross-domain discovery heuristic transfer + reward-hack mitigation",
        "caveat": "Evaluations must remain air-gapped on disjoint seeds (2027/2028/2030/2029) to avoid hidden-eval leakage.",
    },
    "2607.07316": {
        "pillar": "E_mechanistic_interp_to_symbolic",
        "short_name": "Mechanistic Circuits, SAEs & Symbolic Rules",
        "zero_sgd": 8.5,
        "intel_per_byte": 9.0,
        "flop_savings": 9.0,
        "rtx5090_leverage": 8.0,
        "armstrong_target": "SWR Sleep monosemantic MoE sub-circuit -> Cerebellar Python DAGs",
        "caveat": "Survey paper; concrete transcoder/SAE extraction requires GPU activation capture on real 40L checkpoint.",
    },
    "2602.10576": {
        "pillar": "F_physics_symbolic_sim2real",
        "short_name": "PiT-PO (Physics-Informed Token-Regularized Policy Opt)",
        "zero_sgd": 8.0,
        "intel_per_byte": 9.5,
        "flop_savings": 9.0,
        "rtx5090_leverage": 8.5,
        "armstrong_target": "Zero-SGD theorem-guided pruning + symmetry/unit gates in Discovery Lab",
        "caveat": "Full RL policy update needs GPU rollout; Armstrong first deploys zero-SGD dual-constraint pruning & symmetry gates.",
    },
    "2605.29184": {
        "pillar": "F_physics_symbolic_sim2real",
        "short_name": "IGSR (Influence-Guided Symbolic Regression)",
        "zero_sgd": 9.5,
        "intel_per_byte": 9.5,
        "flop_savings": 9.0,
        "rtx5090_leverage": 8.0,
        "armstrong_target": "Granular marginal-influence basis pruning + subordinate DualGPM residuals",
        "caveat": "MCTS basis search benefits strongly from active PrefrontalWorldModel counterfactual excitation.",
    },
}

_SECRET_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\brpa_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b"),
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def atomic_write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(str(tmp_path), str(path))
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return path


def scan_text_for_secrets(text: str) -> List[str]:
    return [pat.pattern for pat in _SECRET_PATTERNS if pat.search(text)]


def detect_hardware_profile() -> Dict[str, Any]:
    cuda_ok = bool(torch.cuda.is_available())
    if cuda_ok:
        props = torch.cuda.get_device_properties(0)
        vram_gb = round(props.total_memory / (1024 ** 3), 2)
        cap = f"sm_{props.major}{props.minor}"
        dev_name = props.name
        tier = "RTX_5090_SM120" if vram_gb >= 28.0 else ("RTX_5070_TI_16GB" if vram_gb >= 14.0 else "CUDA_OTHER")
    else:
        vram_gb = 0.0
        cap = "cpu"
        dev_name = "CPU"
        tier = "LOCAL_CPU_VENV"
    return {
        "torch_version": torch.__version__,
        "cuda_available": cuda_ok,
        "device_name": dev_name,
        "compute_capability": cap,
        "vram_gib": vram_gb,
        "detected_tier": tier,
        "target_upgrade_profile": {
            "gpu": "NVIDIA GeForce RTX 5090 (Blackwell)",
            "vram_gb": 32,
            "memory_type": "GDDR7",
            "bandwidth_gb_s": 1792,
            "compute_capability": "sm_120",
            "native_formats": ["NVFP4 (E2M1)", "MXFP4", "FP8 (E4M3)", "BF16"],
        },
    }


def _strip_id_version(raw_id: str) -> str:
    base = raw_id.strip().split("/")[-1]
    return re.sub(r"v\d+$", "", base)


def _parse_arxiv_atom(xml_text: str) -> List[Dict[str, Any]]:
    ns = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
    root = ET.fromstring(xml_text)
    papers: List[Dict[str, Any]] = []
    for entry in root.findall("atom:entry", ns):
        raw_id = (entry.findtext("atom:id", "", ns) or "").strip()
        aid = raw_id.split("/abs/")[-1] if "/abs/" in raw_id else raw_id.split("/")[-1]
        title = " ".join((entry.findtext("atom:title", "", ns) or "").split())
        summary = " ".join((entry.findtext("atom:summary", "", ns) or "").split())
        published = (entry.findtext("atom:published", "", ns) or "").strip()
        authors = [
            (a.findtext("atom:name", "", ns) or "").strip()
            for a in entry.findall("atom:author", ns)
        ]
        prim = entry.find("arxiv:primary_category", ns)
        cat = prim.attrib.get("term", "") if prim is not None else ""
        base = _strip_id_version(aid)
        papers.append({
            "id": aid,
            "base_id": base,
            "title": title,
            "summary": summary[:1200],
            "published": published,
            "primary_category": cat,
            "authors": authors[:8],
            "url": f"https://arxiv.org/abs/{base}",
            "pdf_url": f"https://arxiv.org/pdf/{aid}",
        })
    return papers


def _fetch_arxiv_url(params: Dict[str, Any]) -> str:
    query = urllib.parse.urlencode(params)
    url = f"{ARXIV_API_URL}?{query}"
    req = urllib.request.Request(url, headers={"User-Agent": "ProjectArmstrong-ScienceSweep/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read().decode("utf-8", errors="replace")


def collect_arxiv_records(
    *,
    cached_json: Optional[Path] = None,
    skip_network: bool = False,
    frontier_max_results: int = 10,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], str]:
    """
    Collects the 12 core anchor preprints plus recent cross-category frontier papers
    BEFORE engaging ``ARMSTRONG_PURE_RSI_AIRGAP=1`` (respects >= 3.1s arXiv rate limit).
    """
    anchor_papers: List[Dict[str, Any]] = []
    frontier_papers: List[Dict[str, Any]] = []
    source_mode = "offline_stub"

    if cached_json is not None and cached_json.is_file():
        raw = json.loads(cached_json.read_text(encoding="utf-8"))
        for p in raw.get("papers", []):
            aid = str(p.get("id", ""))
            base = _strip_id_version(aid)
            anchor_papers.append({
                "id": aid,
                "base_id": base,
                "title": str(p.get("title", "")),
                "summary": str(p.get("summary", ""))[:1200],
                "published": str(p.get("published", "")),
                "primary_category": str(p.get("primary_category", "")),
                "authors": list(p.get("authors", []))[:8],
                "url": f"https://arxiv.org/abs/{base}",
                "pdf_url": str(p.get("pdf_url", f"https://arxiv.org/pdf/{aid}")),
            })
        source_mode = f"cached_arxiv_json:{cached_json.name}"

    if not skip_network:
        if not anchor_papers:
            xml_anchors = _fetch_arxiv_url({
                "id_list": ",".join(ANCHOR_ARXIV_IDS),
                "max_results": len(ANCHOR_ARXIV_IDS) + 4,
            })
            anchor_papers = _parse_arxiv_atom(xml_anchors)
            source_mode = "live_arxiv_api"
            time.sleep(3.2)
        cat_query = " OR ".join(f"cat:{c}" for c in ARXIV_CATEGORIES)
        kw_query = "(MoE OR SwiGLU OR astrocyte OR \"KV cache\" OR \"symbolic regression\" OR \"recursive self-improvement\")"
        xml_front = _fetch_arxiv_url({
            "search_query": f"({cat_query}) AND {kw_query}",
            "start": 0,
            "max_results": int(frontier_max_results),
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        })
        frontier_papers = _parse_arxiv_atom(xml_front)
        source_mode = f"{source_mode}+live_category_sweep"

    return anchor_papers, frontier_papers, source_mode


def collect_local_repo_receipts(repo_root: Path) -> Dict[str, Any]:
    """Reads local summary receipts from Armstrong's verified milestone artifacts."""
    receipts: Dict[str, Any] = {}
    prog_path = repo_root / "artifacts" / "progress.json"
    if prog_path.is_file():
        prog = json.loads(prog_path.read_text(encoding="utf-8"))
        receipts["progress_commit"] = prog.get("commit")
        receipts["progress_version"] = prog.get("version")
        receipts["pytest_passed"] = (prog.get("pytest") or {}).get("passed")
        receipts["v083_option_a_hub4_gb_dec"] = (prog.get("v083_option_a_full_pack_and_ssh_driver") or {}).get("option_a_hub4_gb_decimal")
        receipts["v083_option_a_ternary_gb_dec"] = (prog.get("v083_option_a_full_pack_and_ssh_driver") or {}).get("option_a_ternary_gb_decimal")
        receipts["v082_physical_byte_delta"] = (prog.get("v082_wake_sleep_world_rsi") or {}).get("physical_byte_delta")
        receipts["v082_public_agi_vault_after"] = (prog.get("v082_wake_sleep_world_rsi") or {}).get("public_agi_vault_after")
        receipts["v082_interactive_env_after"] = (prog.get("v082_wake_sleep_world_rsi") or {}).get("interactive_frontier_env_after")
    dossier = repo_root / "artifacts" / "external_scout_dossier.jsonl"
    if dossier.is_file():
        receipts["local_scout_receipt_count"] = sum(
            1 for ln in dossier.read_text(encoding="utf-8").splitlines() if ln.strip()
        )
    skills = repo_root / "artifacts" / "compiled_cerebellar_skills.jsonl"
    if skills.is_file():
        receipts["compiled_cerebellar_skill_count"] = sum(
            1 for ln in skills.read_text(encoding="utf-8").splitlines() if ln.strip()
        )
    return receipts


def build_inbound_science_matrix(
    anchor_papers: Sequence[Mapping[str, Any]],
    frontier_papers: Sequence[Mapping[str, Any]],
    local_receipts: Mapping[str, Any],
    hardware: Mapping[str, Any],
    source_mode: str,
) -> Dict[str, Any]:
    paper_by_base: Dict[str, Mapping[str, Any]] = {str(p["base_id"]): p for p in anchor_papers}
    entries: List[Dict[str, Any]] = []
    for base_id in ANCHOR_ARXIV_IDS:
        spec = PILLAR_SPECS[base_id]
        meta = paper_by_base.get(base_id, {})
        composite = (
            0.30 * float(spec["zero_sgd"])
            + 0.25 * float(spec["intel_per_byte"])
            + 0.20 * float(spec["flop_savings"])
            + 0.25 * float(spec["rtx5090_leverage"])
        )
        entries.append({
            "arxiv_id": meta.get("id", base_id),
            "base_id": base_id,
            "url": meta.get("url", f"https://arxiv.org/abs/{base_id}"),
            "title": meta.get("title", spec["short_name"]),
            "authors": meta.get("authors", []),
            "published": meta.get("published", ""),
            "primary_category": meta.get("primary_category", ""),
            "pillar": spec["pillar"],
            "short_name": spec["short_name"],
            "scores": {
                "zero_sgd_feasibility": spec["zero_sgd"],
                "intelligence_per_byte": spec["intel_per_byte"],
                "flop_savings": spec["flop_savings"],
                "rtx5090_sm120_leverage": spec["rtx5090_leverage"],
                "composite_priority": round(composite, 3),
            },
            "armstrong_target": spec["armstrong_target"],
            "caveat": spec["caveat"],
            "abstract_excerpt": str(meta.get("summary", ""))[:420],
            "metadata_verified": bool(meta),
        })

    entries.sort(key=lambda e: (-e["scores"]["composite_priority"], e["base_id"]))
    return {
        "schema": "armstrong_v100_inbound_science_matrix_v1",
        "generated_utc": utc_now_iso(),
        "source_mode": source_mode,
        "categories_queried": list(ARXIV_CATEGORIES),
        "anchor_papers_verified": sum(1 for e in entries if e["metadata_verified"]),
        "anchor_papers_total": len(ANCHOR_ARXIV_IDS),
        "hardware_detected": dict(hardware),
        "local_repo_receipts": dict(local_receipts),
        "ranked_breakthroughs": entries,
        "recent_category_sweep_hits": [
            {
                "id": p.get("id"),
                "title": p.get("title"),
                "primary_category": p.get("primary_category"),
                "published": p.get("published"),
                "url": p.get("url"),
            }
            for p in frontier_papers
        ],
    }


def render_frontier_dossier_md(
    matrix: Mapping[str, Any],
    discovery: Optional[Mapping[str, Any]] = None,
) -> str:
    hw = matrix["hardware_detected"]
    lr = matrix["local_repo_receipts"]
    lines: List[str] = [
        "# Project Armstrong — Scientific Frontier Sweep 2026 (`v1.0.0-alpha`)",
        "",
        f"- **Generated UTC:** `{matrix['generated_utc']}`",
        f"- **Index Source:** `{matrix['source_mode']}` ({matrix['anchor_papers_verified']}/{matrix['anchor_papers_total']} core anchor preprints verified directly from arXiv)",
        f"- **Categories Swept:** `{', '.join(matrix['categories_queried'])}`",
        f"- **Detected Local Runtime:** `{hw['device_name']}` (`{hw['compute_capability']}`, PyTorch `{hw['torch_version']}`) -> Target Upgrade: **RTX 5090 (32 GB GDDR7, 1,792 GB/s, `sm_120` NVFP4)**",
        f"- **Local Repo Receipts:** commit `{lr.get('progress_commit')}`, `{lr.get('local_scout_receipt_count')}` scout receipts, Option-A 40L hub4 `{lr.get('v083_option_a_hub4_gb_dec')} GB` / ternary `{lr.get('v083_option_a_ternary_gb_dec')} GB` decimal, `v0.8.2` physical byte delta `{lr.get('v082_physical_byte_delta')} B`",
        "",
        "> **arXiv Terms of Use Notice:** Metadata retrieved via the open arXiv API honoring `<= 1 req / 3s` (`https://info.arxiv.org/help/api/index.html`). Review each preprint's individual license before redistribution.",
        "",
        "## 1. Quantitative Inbound Breakthrough Matrix (6 Pillars)",
        "",
        "Composite score = `0.30 * Zero-SGD + 0.25 * Intel/Byte + 0.20 * FLOP Savings + 0.25 * RTX 5090 sm_120 Leverage`.",
        "",
        "| Rank | Pillar | Paper | Zero-SGD | Intel/Byte | FLOPs | RTX 5090 | Composite | Target Module |",
        "| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for rank, e in enumerate(matrix["ranked_breakthroughs"], start=1):
        sc = e["scores"]
        lines.append(
            f"| {rank} | `{e['pillar']}` | [{e['short_name']} (`arXiv:{e['base_id']}`)]({e['url']}) | "
            f"{sc['zero_sgd_feasibility']:.1f} | {sc['intelligence_per_byte']:.1f} | {sc['flop_savings']:.1f} | "
            f"{sc['rtx5090_sm120_leverage']:.1f} | **{sc['composite_priority']:.3f}** | `{e['armstrong_target']}` |"
        )

    lines += ["", "## 2. Critical Technical Findings & Falsifiability Caveats", ""]
    for e in matrix["ranked_breakthroughs"]:
        lines.append(f"- **`arXiv:{e['base_id']}` — {e['title']}** ({e['published'][:10]}, `{e['primary_category']}`): {e['caveat']}")

    if matrix.get("recent_category_sweep_hits"):
        lines += ["", "## 3. Live Multi-Category Frontier Sweep Hits", ""]
        for hit in matrix["recent_category_sweep_hits"]:
            lines.append(
                f"- [`arXiv:{hit['id']}`]({hit['url']}) — **{hit['title']}** (`{hit['primary_category']}`, {str(hit.get('published', ''))[:10]})"
            )

    if discovery is not None:
        e1 = discovery["experiment_1_astrocyte_switchboard"]
        e2 = discovery["experiment_2_cats_maskedfold_scaling"]
        e3 = discovery["experiment_3_carrier_kv_law"]
        e4 = discovery["experiment_4_physics_equation_discovery"]
        lines += [
            "",
            "## 4. Outbound Experimental Discovery Lab (Air-Gapped `ARMSTRONG_PURE_RSI_AIRGAP=1`)",
            "",
            f"- **Hypotheses Supported:** **`{discovery['hypotheses_supported']}/{discovery['experiments_total']}`**",
            f"- **Exp 1 — Tripartite Neuron-Astrocyte-Dendritic:** loop-break `{e1['astrocyte_loop_break_rate']:.3f}` vs neuron-only `{e1['neuron_only_loop_break_rate']:.3f}`, false-alarm `{e1['astrocyte_false_alarm_rate']:.3f}` vs `{e1['neuron_only_false_alarm_rate']:.3f}`, cyclic FLOPs saved `{e1['cyclic_flops_saved_vs_unmodulated_pct']:.1f}%`, McNemar `mid-p={e1['paired_mcnemar_mid_p']:.3e}`, supported=`{e1['hypothesis_supported']}`",
            f"- **Exp 2 — CATS+MaskedFold & 640 KB Cartridge:** `40x256x512` bitmask = **`{e2['full_cartridge_bytes']}` bytes** (`< 1 MB`), phase transition at density `{e2['phase_transition_density']}`, 10%-density perm `p={e2['at_10pct_paired_perm_p']:.3e}`, Cohen's `d={e2['at_10pct_cohens_d']}`, supported=`{e2['hypothesis_supported']}`",
            f"- **Exp 3 — CarrierKV + 10% RoPE Residual (30 GDN + 10 Full-Attn):** NMSE raw `{e3['raw_fp4_nmse']:.4f}` -> CarrierKV `{e3['carrier_kv_fp4_nmse']:.4f}` -> Hybrid `{e3['carrier_kv_plus_rope10_nmse']:.4f}` (`-{e3['nmse_reduction_vs_raw_pct']:.1f}%`), recall@1 `{e3['raw_fp4_recall_at_1']:.2f}` -> `{e3['carrier_kv_plus_rope10_recall_at_1']:.2f}`, cold pages paged `{e3['box_bound_cold_pages_paged_pct']:.1f}%`, perm `p={e3['paired_nmse_perm_p']:.3e}`, supported=`{e3['hypothesis_supported']}`",
            f"- **Exp 4 — Active Counterfactual PiT-PO Physics Discovery:** Duffing term F1 `{e4['duffing_term_f1']:.3f}`, OOD RMSE pure neural `{e4['duffing_ood_rmse_pure_neural']:.4f}` -> PiT-PO `{e4['duffing_ood_rmse_curiosity_pit_po']:.4f}` (`-{e4['duffing_ood_error_reduction_vs_neural_pct']:.1f}%`), DualGPM `ortho_res={e4['dualgpm_orthogonality_residual']:.2e}`, Cerebellar 40-fuzz compiled=`{e4['cerebellar_skill_compiled']}`, perm `p={e4['paired_ood_perm_p']:.3e}`, supported=`{e4['hypothesis_supported']}`",
        ]

    lines += ["", "## 5. Referenced Paper URLs", ""]
    for e in matrix["ranked_breakthroughs"]:
        lines.append(f"- {e['url']}")
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run Project Armstrong v1.0.0 Scientific Frontier Sweep & Discovery Lab.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_REPO_ROOT / "artifacts" / "v100_scientific_frontier",
        help="Directory for generated Markdown/JSON reports (< 5 MB total).",
    )
    parser.add_argument(
        "--cached-arxiv-json",
        type=Path,
        default=None,
        help="Optional pre-fetched literature-search-arxiv JSON file for the 12 core IDs.",
    )
    parser.add_argument(
        "--skip-network",
        action="store_true",
        help="Skip live arXiv API calls (for deterministic offline unit tests).",
    )
    args = parser.parse_args(argv)

    t0 = time.monotonic()
    out_dir: Path = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Hardware detection & Prong A BEFORE engaging air-gap
    hardware = detect_hardware_profile()
    anchor_papers, frontier_papers, source_mode = collect_arxiv_records(
        cached_json=args.cached_arxiv_json,
        skip_network=bool(args.skip_network),
    )
    local_receipts = collect_local_repo_receipts(_REPO_ROOT)
    matrix = build_inbound_science_matrix(anchor_papers, frontier_papers, local_receipts, hardware, source_mode)

    # Prong B STRICTLY under ARMSTRONG_PURE_RSI_AIRGAP=1
    prev_flag = os.environ.get("ARMSTRONG_PURE_RSI_AIRGAP")
    os.environ["ARMSTRONG_PURE_RSI_AIRGAP"] = "1"
    try:
        with AirGappedExecutionGuard() as guard:
            discovery = run_all_discovery_experiments()
        airgap_rep = guard.report().to_dict()
    finally:
        if prev_flag is None:
            os.environ.pop("ARMSTRONG_PURE_RSI_AIRGAP", None)
        else:
            os.environ["ARMSTRONG_PURE_RSI_AIRGAP"] = prev_flag

    # Verify Ring-0 SHA-256 lock and Ring-1 AST anti-cheat firewall
    manifest_path = _REPO_ROOT / "artifacts" / "ring0_sha256_manifest.json"
    ring0_hashes = verify_integrity(manifest_path, repo_root=_REPO_ROOT, protected_files=RING0_PROTECTED_FILES)
    fw_report = audit_ring1_tree(_REPO_ROOT / "src" / "armstrong")

    discovery["generated_utc"] = utc_now_iso()
    discovery["airgap_guard"] = airgap_rep
    discovery["ring0_sha256_ok"] = f"{len(ring0_hashes)}/{len(RING0_PROTECTED_FILES)}"
    discovery["ring1_ast_firewall"] = fw_report.summary()
    discovery["elapsed_sec"] = round(time.monotonic() - t0, 3)

    matrix_text = json.dumps(matrix, indent=2, ensure_ascii=False) + "\n"
    discovery_text = json.dumps(discovery, indent=2, ensure_ascii=False) + "\n"
    dossier_text = render_frontier_dossier_md(matrix, discovery)

    secret_hits = (
        scan_text_for_secrets(matrix_text)
        + scan_text_for_secrets(discovery_text)
        + scan_text_for_secrets(dossier_text)
    )
    if secret_hits:
        raise RuntimeError(f"Secret scan failed on generated reports: {secret_hits}")
    discovery["secret_scan"] = "SECRET_SCAN_CLEAN"
    discovery_text = json.dumps(discovery, indent=2, ensure_ascii=False) + "\n"

    matrix_path = atomic_write_text(out_dir / "inbound_science_matrix.json", matrix_text)
    discovery_path = atomic_write_text(out_dir / "experimental_discovery_report.json", discovery_text)
    dossier_path = atomic_write_text(out_dir / "SCIENTIFIC_FRONTIER_SWEEP_2026.md", dossier_text)

    total_bytes = matrix_path.stat().st_size + discovery_path.stat().st_size + dossier_path.stat().st_size
    if total_bytes >= 5 * 1024 * 1024:
        raise RuntimeError(f"Generated reports exceed 5 MB cap: {total_bytes} bytes")

    summary = {
        "status": "OK" if (fw_report.passed and airgap_rep["blocked_attempts"] == 0) else "FAIL",
        "source_mode": source_mode,
        "anchor_papers_verified": matrix["anchor_papers_verified"],
        "recent_category_sweep_hits": len(frontier_papers),
        "hypotheses_supported": f"{discovery['hypotheses_supported']}/{discovery['experiments_total']}",
        "airgap_blocked_attempts": airgap_rep["blocked_attempts"],
        "airgap_restored_cleanly": airgap_rep["restored_cleanly"],
        "ring0_sha256_ok": discovery["ring0_sha256_ok"],
        "ring1_ast_firewall": discovery["ring1_ast_firewall"],
        "secret_scan": discovery["secret_scan"],
        "total_report_bytes": total_bytes,
        "elapsed_sec": discovery["elapsed_sec"],
    }
    print(json.dumps(summary, indent=2))
    return 0 if summary["status"] == "OK" else 1


if __name__ == "__main__":
    raise SystemExit(main())
