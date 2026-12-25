#!/usr/bin/env python3
"""Lightweight local Mission Control HTTP server for Project Armstrong telemetry.

Serves live telemetry from `artifacts/progress.json` and `artifacts/carbon_sync.md`
using only the Python standard library (`http.server` / `ThreadingHTTPServer`).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import html
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
DEFAULT_ARTIFACTS_DIR = "artifacts"
DEFAULT_REFRESH_SECONDS = 5

_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
_ITALIC_RE = re.compile(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)")
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)")


def _utc_iso(ts: Optional[float] = None) -> str:
    dt = datetime.now(timezone.utc) if ts is None else datetime.fromtimestamp(ts, tz=timezone.utc)
    return dt.replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _file_stat_meta(path: Path) -> Dict[str, Any]:
    try:
        st = path.stat()
        return {
            "exists": True,
            "size_bytes": int(st.st_size),
            "mtime_utc": _utc_iso(st.st_mtime),
        }
    except OSError:
        return {
            "exists": False,
            "size_bytes": 0,
            "mtime_utc": None,
        }


def _extract_carbon_sync_highlights(markdown_text: str) -> Dict[str, Optional[str]]:
    title: Optional[str] = None
    branch: Optional[str] = None
    commit: Optional[str] = None
    for line in markdown_text.splitlines():
        stripped = line.strip()
        if title is None and stripped.startswith("# "):
            title = stripped[2:].strip()
        if branch is None:
            m_branch = re.search(r"\*\*Branch:\*\*\s*`([^`]+)`", stripped)
            if m_branch:
                branch = m_branch.group(1)
        if commit is None:
            m_commit = re.search(r"\*\*Commit:\*\*\s*`([^`]+)`", stripped)
            if m_commit:
                commit = m_commit.group(1)
    return {"title": title, "branch": branch, "commit": commit}


def load_telemetry_state(artifacts_dir: str | Path = DEFAULT_ARTIFACTS_DIR) -> Dict[str, Any]:
    """Read `progress.json` and `carbon_sync.md` dynamically without raising on missing/malformed files."""
    base_dir = Path(artifacts_dir)
    progress_path = base_dir / "progress.json"
    carbon_path = base_dir / "carbon_sync.md"

    progress_data: Dict[str, Any] = {}
    progress_meta: Dict[str, Any] = {
        "path": str(progress_path),
        **_file_stat_meta(progress_path),
        "status": "missing",
        "error": None,
    }

    if progress_meta["exists"]:
        try:
            raw_text = progress_path.read_text(encoding="utf-8")
            parsed = json.loads(raw_text)
            if isinstance(parsed, dict):
                progress_data = parsed
                progress_meta["status"] = "ok"
            else:
                progress_meta["status"] = "invalid_json"
                progress_meta["error"] = f"Expected JSON object at root, got {type(parsed).__name__}."
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            progress_meta["status"] = "invalid_json"
            progress_meta["error"] = str(exc)

    carbon_content = ""
    carbon_meta: Dict[str, Any] = {
        "path": str(carbon_path),
        **_file_stat_meta(carbon_path),
        "status": "missing",
        "error": None,
        "title": None,
        "branch": None,
        "commit": None,
        "lines": 0,
        "content": "",
    }

    if carbon_meta["exists"]:
        try:
            carbon_content = carbon_path.read_text(encoding="utf-8", errors="replace")
            highlights = _extract_carbon_sync_highlights(carbon_content)
            carbon_meta.update(
                {
                    "status": "ok",
                    "title": highlights["title"],
                    "branch": highlights["branch"],
                    "commit": highlights["commit"],
                    "lines": len(carbon_content.splitlines()),
                    "content": carbon_content,
                }
            )
        except OSError as exc:
            carbon_meta["status"] = "error"
            carbon_meta["error"] = str(exc)

    rsi_telemetry = _load_rsi_telemetry(base_dir, progress_data)

    return {
        "ok": True,
        "service": "armstrong-mission-control",
        "server_time_utc": _utc_iso(),
        "artifacts_dir": str(base_dir),
        "progress": progress_data,
        "progress_meta": progress_meta,
        "carbon_sync": carbon_meta,
        "rsi_telemetry": rsi_telemetry,
    }


def _read_jsonl_safe(path: Path) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    if not path.is_file():
        return entries
    try:
        with path.open("r", encoding="utf-8", newline="\n") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    if isinstance(obj, dict):
                        entries.append(obj)
                except json.JSONDecodeError:
                    continue
    except OSError:
        return []
    return entries


def _read_json_dict_safe(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
        return parsed if isinstance(parsed, dict) else {}
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return {}


def _load_rsi_telemetry(base_dir: Path, progress_data: Dict[str, Any]) -> Dict[str, Any]:
    """Extracts RSI lineage, MAP-Elites, Ring-0 curve, skills, campaign clock, and v0.7.0 telemetry."""
    ledger_path = base_dir / "rsi_ledger.jsonl"
    clock_path = base_dir / "campaign_clock.json"
    v070_results_path = base_dir / "v070_meta_rsi_results.json"
    v070_contract_path = base_dir / "v070_rsi_contract.json"
    v070_clock_path = base_dir / "v070_campaign_clock.json"

    ledger_entries = _read_jsonl_safe(ledger_path)
    clock_file = _read_json_dict_safe(clock_path)
    v070_meta_rsi_results = _read_json_dict_safe(v070_results_path)
    v070_rsi_contract = _read_json_dict_safe(v070_contract_path)
    v070_campaign_clock = _read_json_dict_safe(v070_clock_path)
    rsi_nested = progress_data.get("rsi") if isinstance(progress_data.get("rsi"), dict) else {}
    cer_nested = progress_data.get("cerebellum") if isinstance(progress_data.get("cerebellum"), dict) else {}

    raw_lineage = (
        progress_data.get("rsi_generation_lineage")
        or progress_data.get("generation_lineage")
        or rsi_nested.get("generation_lineage")
        or ledger_entries
    )
    generation_lineage: List[Dict[str, Any]] = (
        [e for e in raw_lineage if isinstance(e, dict)] if isinstance(raw_lineage, list) else []
    )

    raw_map_elites = (
        progress_data.get("map_elites")
        or rsi_nested.get("map_elites")
        or {}
    )
    map_elites: Dict[str, Any] = dict(raw_map_elites) if isinstance(raw_map_elites, dict) else {}

    raw_curve = (
        progress_data.get("blind_ring0_score_curve")
        or progress_data.get("ring0_score_curve")
        or rsi_nested.get("blind_ring0_score_curve")
        or rsi_nested.get("ring0_score_curve")
    )
    blind_ring0_curve: List[Dict[str, Any]] = []
    if isinstance(raw_curve, list):
        for idx, pt in enumerate(raw_curve):
            if isinstance(pt, dict):
                blind_ring0_curve.append(pt)
            elif isinstance(pt, (int, float)):
                blind_ring0_curve.append({"generation": idx, "score": float(pt)})
    elif generation_lineage:
        for idx, entry in enumerate(generation_lineage):
            score_val = (
                entry.get("blind_ring0_score")
                if entry.get("blind_ring0_score") is not None
                else entry.get("ring0_score", entry.get("blind_score"))
            )
            if isinstance(score_val, (int, float)):
                blind_ring0_curve.append(
                    {
                        "generation": entry.get("generation", idx),
                        "score": float(score_val),
                        "verdict": entry.get("verdict") or entry.get("status") or "",
                    }
                )

    raw_skills = (
        progress_data.get("compiled_cerebellar_skills")
        or progress_data.get("compiled_skills")
        or cer_nested.get("compiled_skills")
        or rsi_nested.get("compiled_skills")
        or []
    )
    compiled_skills: List[Dict[str, Any]] = []
    if isinstance(raw_skills, list):
        for item in raw_skills:
            if isinstance(item, dict):
                compiled_skills.append(item)
            else:
                compiled_skills.append({"name": str(item), "status": "mounted"})
    elif isinstance(raw_skills, dict):
        for k, v in raw_skills.items():
            if isinstance(v, dict):
                compiled_skills.append({"name": str(k), **v})
            else:
                compiled_skills.append({"name": str(k), "status": str(v)})

    raw_clock = (
        progress_data.get("campaign_clock")
        or rsi_nested.get("campaign_clock")
        or clock_file
        or v070_campaign_clock
        or {}
    )
    campaign_clock: Dict[str, Any] = dict(raw_clock) if isinstance(raw_clock, dict) else {}

    v070_summary: Dict[str, Any] = {}
    if v070_rsi_contract:
        items_raw = v070_rsi_contract.get("items")
        if isinstance(items_raw, dict):
            total_items = len(items_raw)
            passed_items = sum(
                1 for v in items_raw.values() if isinstance(v, dict) and bool(v.get("passes", False))
            )
            v070_summary["contract_passed"] = int(passed_items)
            v070_summary["contract_total"] = int(total_items)
            v070_summary["contract_progress_pct"] = (
                round(100.0 * passed_items / total_items, 1) if total_items > 0 else 0.0
            )
            connectome_items = {
                k: v.get("metrics", {})
                for k, v in items_raw.items()
                if isinstance(v, dict) and k.startswith("W1_") and isinstance(v.get("metrics"), dict)
            }
            if connectome_items:
                v070_summary["connectome_metrics"] = connectome_items
    if v070_meta_rsi_results:
        for slope_key in ("endogenous_slope", "four_rung_slope", "meta_slope", "slope"):
            if slope_key in v070_meta_rsi_results:
                v070_summary["endogenous_slope"] = v070_meta_rsi_results[slope_key]
                break
        for mp_key in ("mcnemar_mid_p", "accept_mid_p", "paired_mcnemar_mid_p", "vault_mid_p"):
            if mp_key in v070_meta_rsi_results:
                v070_summary["mcnemar_mid_p"] = v070_meta_rsi_results[mp_key]
                break
        if isinstance(v070_meta_rsi_results.get("connectome_metrics"), dict):
            v070_summary["connectome_metrics"] = v070_meta_rsi_results["connectome_metrics"]
        if "elapsed_minutes" in v070_meta_rsi_results:
            v070_summary["elapsed_minutes"] = v070_meta_rsi_results["elapsed_minutes"]
    if v070_campaign_clock:
        v070_summary["campaign_clock"] = v070_campaign_clock

    has_data = bool(
        generation_lineage
        or map_elites
        or blind_ring0_curve
        or compiled_skills
        or campaign_clock
        or v070_meta_rsi_results
        or v070_rsi_contract
        or v070_campaign_clock
    )
    return {
        "has_data": has_data,
        "generation_lineage": generation_lineage,
        "map_elites": map_elites,
        "blind_ring0_score_curve": blind_ring0_curve,
        "compiled_cerebellar_skills": compiled_skills,
        "campaign_clock": campaign_clock,
        "v070_meta_rsi_results": v070_meta_rsi_results,
        "v070_rsi_contract": v070_rsi_contract,
        "v070_campaign_clock": v070_campaign_clock,
        "v070_summary": v070_summary,
        "sources": {
            "rsi_ledger_jsonl": _file_stat_meta(ledger_path),
            "campaign_clock_json": _file_stat_meta(clock_path),
            "v070_meta_rsi_results_json": _file_stat_meta(v070_results_path),
            "v070_rsi_contract_json": _file_stat_meta(v070_contract_path),
            "v070_campaign_clock_json": _file_stat_meta(v070_clock_path),
        },
    }


def _format_inline_markdown(escaped_text: str) -> str:
    """Apply safe inline formatting to ALREADY HTML-escaped text."""
    code_tokens: List[str] = []

    def _stash_code(match: re.Match[str]) -> str:
        idx = len(code_tokens)
        code_tokens.append(f"<code>{match.group(1)}</code>")
        return f"\x00CODE{idx}\x00"

    text = _INLINE_CODE_RE.sub(_stash_code, escaped_text)
    text = _LINK_RE.sub(
        lambda m: f'<a href="{m.group(2)}" target="_blank" rel="noopener noreferrer">{m.group(1)}</a>',
        text,
    )
    text = _BOLD_RE.sub(r"<strong>\1</strong>", text)
    text = _ITALIC_RE.sub(r"<em>\1</em>", text)

    for idx, token_html in enumerate(code_tokens):
        text = text.replace(f"\x00CODE{idx}\x00", token_html)
    return text


def render_markdown_safe(markdown_text: str) -> str:
    """Minimal, XSS-safe Markdown-to-HTML renderer using only the Python stdlib."""
    if not markdown_text.strip():
        return '<p class="muted">No Carbon Sync digest content available.</p>'

    out: List[str] = []
    in_code_block = False
    code_lines: List[str] = []
    list_tag: Optional[str] = None
    paragraph_lines: List[str] = []

    def _flush_paragraph() -> None:
        if paragraph_lines:
            joined = " ".join(_format_inline_markdown(html.escape(ln)) for ln in paragraph_lines)
            out.append(f"<p>{joined}</p>")
            paragraph_lines.clear()

    def _close_list() -> None:
        nonlocal list_tag
        if list_tag is not None:
            out.append(f"</{list_tag}>")
            list_tag = None

    for raw_line in markdown_text.splitlines():
        stripped = raw_line.strip()

        if stripped.startswith("```"):
            _flush_paragraph()
            _close_list()
            if in_code_block:
                out.append(f"<pre><code>{html.escape(chr(10).join(code_lines))}</code></pre>")
                code_lines.clear()
                in_code_block = False
            else:
                in_code_block = True
            continue

        if in_code_block:
            code_lines.append(raw_line)
            continue

        if not stripped:
            _flush_paragraph()
            _close_list()
            continue

        if stripped in ("---", "***", "___"):
            _flush_paragraph()
            _close_list()
            out.append("<hr />")
            continue

        heading_match = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if heading_match:
            _flush_paragraph()
            _close_list()
            level = len(heading_match.group(1))
            tag = f"h{min(level + 1, 5)}"
            body = _format_inline_markdown(html.escape(heading_match.group(2).strip()))
            out.append(f"<{tag}>{body}</{tag}>")
            continue

        ul_match = re.match(r"^[-*+]\s+(.*)$", stripped)
        if ul_match:
            _flush_paragraph()
            if list_tag != "ul":
                _close_list()
                out.append("<ul>")
                list_tag = "ul"
            body = _format_inline_markdown(html.escape(ul_match.group(1)))
            out.append(f"<li>{body}</li>")
            continue

        ol_match = re.match(r"^\d+\.\s+(.*)$", stripped)
        if ol_match:
            _flush_paragraph()
            if list_tag != "ol":
                _close_list()
                out.append("<ol>")
                list_tag = "ol"
            body = _format_inline_markdown(html.escape(ol_match.group(1)))
            out.append(f"<li>{body}</li>")
            continue

        _close_list()
        paragraph_lines.append(stripped)

    if in_code_block:
        out.append(f"<pre><code>{html.escape(chr(10).join(code_lines))}</code></pre>")
    _flush_paragraph()
    _close_list()
    return "\n".join(out)


def _status_badge(status: Any) -> str:
    raw = str(status or "unknown").strip()
    norm = raw.lower()
    if norm in ("ok", "done", "complete", "completed", "passed", "pass", "healthy", "ready", "released"):
        cls = "badge-ok"
    elif norm in ("working", "running", "in_progress", "in-progress", "active", "pending", "waiting"):
        cls = "badge-warn"
    elif norm in ("failed", "fail", "error", "blocked", "invalid_json"):
        cls = "badge-err"
    else:
        cls = "badge-neutral"
    return f'<span class="badge {cls}">{html.escape(raw)}</span>'


def _normalize_entries(raw: Any) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    if isinstance(raw, list):
        for idx, item in enumerate(raw):
            if isinstance(item, dict):
                entries.append(item)
            else:
                entries.append({"name": f"Item {idx + 1}", "status": str(item)})
    elif isinstance(raw, dict):
        for key, val in raw.items():
            if isinstance(val, dict):
                entry = {"name": key, **val}
                entries.append(entry)
            else:
                entries.append({"name": key, "status": str(val)})
    return entries


def _render_entries_table(entries: List[Dict[str, Any]], empty_message: str) -> str:
    if not entries:
        return f'<p class="muted">{html.escape(empty_message)}</p>'

    rows: List[str] = []
    for entry in entries:
        name = entry.get("name") or entry.get("id") or entry.get("worker") or entry.get("title") or "unnamed"
        status = entry.get("status") or entry.get("state") or "unknown"
        detail_parts: List[str] = []
        for k in ("summary", "detail", "notes", "branch", "commit", "owner", "progress", "progress_pct", "score"):
            if k in entry and entry[k] not in (None, ""):
                val = entry[k]
                if k == "progress_pct":
                    detail_parts.append(f"{val}%")
                elif k in ("branch", "commit", "owner"):
                    detail_parts.append(f"{k}: {val}")
                else:
                    detail_parts.append(str(val))
        detail_text = " · ".join(detail_parts) if detail_parts else "—"
        rows.append(
            "<tr>"
            f'<td class="mono">{html.escape(str(name))}</td>'
            f"<td>{_status_badge(status)}</td>"
            f"<td>{html.escape(detail_text)}</td>"
            "</tr>"
        )
    return (
        "<table>"
        "<thead><tr><th>Item</th><th>Status</th><th>Details</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody>"
        "</table>"
    )


def _render_metrics_block(progress: Dict[str, Any]) -> str:
    metrics_cards: List[str] = []

    def _add_kv(label: str, value: Any) -> None:
        if isinstance(value, (dict, list)):
            formatted = json.dumps(value, sort_keys=True)
        else:
            formatted = str(value)
        metrics_cards.append(
            '<div class="metric-item">'
            f'<div class="metric-label">{html.escape(label)}</div>'
            f'<div class="metric-value mono">{html.escape(formatted)}</div>'
            "</div>"
        )

    for section_key in ("pytest", "benchmarks", "benchmark", "gauntlet", "metrics"):
        section = progress.get(section_key)
        if isinstance(section, dict):
            for k, v in section.items():
                if isinstance(v, dict):
                    for sub_k, sub_v in v.items():
                        _add_kv(f"{section_key}.{k}.{sub_k}", sub_v)
                else:
                    _add_kv(f"{section_key}.{k}", v)
        elif section not in (None, ""):
            _add_kv(section_key, section)

    if not metrics_cards:
        return '<p class="muted">No benchmark or pytest metrics recorded in progress.json yet.</p>'
    return f'<div class="metric-grid">{"".join(metrics_cards)}</div>'


def _format_duration_human(seconds: Any) -> str:
    try:
        total = max(0.0, float(seconds))
    except (TypeError, ValueError):
        return str(seconds)
    hrs = int(total // 3600)
    mins = int((total % 3600) // 60)
    secs = int(total % 60)
    if hrs > 0:
        return f"{hrs}h {mins:02d}m {secs:02d}s"
    if mins > 0:
        return f"{mins}m {secs:02d}s"
    return f"{secs}s"


def _render_ring0_curve_svg(points: List[Dict[str, Any]]) -> str:
    vals: List[Tuple[str, float]] = []
    for idx, pt in enumerate(points):
        score = pt.get("score")
        if score is None:
            score = pt.get("blind_ring0_score", pt.get("composite_score"))
        if isinstance(score, (int, float)):
            gen_label = str(pt.get("generation", idx))
            vals.append((gen_label, max(0.0, min(1.0, float(score)))))
    if not vals:
        return '<p class="muted">No Blind Ring-0 score points recorded yet.</p>'

    width = 460
    height = 120
    pad_x = 24
    pad_y = 14
    plot_w = width - 2 * pad_x
    plot_h = height - 2 * pad_y

    coords: List[Tuple[float, float]] = []
    n = len(vals)
    for i, (_lbl, sc) in enumerate(vals):
        x = pad_x + (plot_w * i / max(n - 1, 1)) if n > 1 else (width / 2.0)
        y = pad_y + plot_h * (1.0 - sc)
        coords.append((x, y))

    polyline = " ".join(f"{x:.1f},{y:.1f}" for x, y in coords)
    circles = "".join(
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="#5cc8ff">'
        f"<title>Gen {html.escape(lbl)}: {sc:.4f}</title></circle>"
        for (x, y), (lbl, sc) in zip(coords, vals)
    )
    rows = "".join(
        f"<tr><td class=\"mono\">Gen {html.escape(lbl)}</td>"
        f"<td class=\"mono\">{sc:.4f}</td></tr>"
        for lbl, sc in vals
    )
    return (
        f'<svg viewBox="0 0 {width} {height}" style="width:100%;max-height:130px;background:#090e1a;'
        f'border:1px solid var(--border);border-radius:8px;margin-bottom:10px;" role="img" '
        f'aria-label="Blind Ring-0 Score Curve">'
        f'<line x1="{pad_x}" y1="{pad_y}" x2="{width - pad_x}" y2="{pad_y}" stroke="#253457" stroke-dasharray="3,3" />'
        f'<line x1="{pad_x}" y1="{height - pad_y}" x2="{width - pad_x}" y2="{height - pad_y}" stroke="#253457" />'
        f'<polyline fill="none" stroke="#5cc8ff" stroke-width="2" points="{polyline}" />'
        f"{circles}</svg>"
        f"<table><thead><tr><th>Generation</th><th>Blind Ring-0 Score</th></tr></thead>"
        f"<tbody>{rows}</tbody></table>"
    )


def _render_rsi_telemetry_section(rsi_telemetry: Dict[str, Any]) -> str:
    if not isinstance(rsi_telemetry, dict) or not rsi_telemetry.get("has_data"):
        return ""

    lineage = rsi_telemetry.get("generation_lineage") or []
    map_elites = rsi_telemetry.get("map_elites") or {}
    curve = rsi_telemetry.get("blind_ring0_score_curve") or []
    skills = rsi_telemetry.get("compiled_cerebellar_skills") or []
    clock = rsi_telemetry.get("campaign_clock") or {}

    blocks: List[str] = []

    if clock:
        elapsed_raw = clock.get("elapsed_sec", clock.get("elapsed_seconds"))
        target_raw = clock.get("target_sec", clock.get("target_seconds"))
        elapsed_disp = (
            _format_duration_human(elapsed_raw)
            if elapsed_raw is not None
            else str(clock.get("elapsed", clock.get("elapsed_hours", "—")))
        )
        target_disp = (
            _format_duration_human(target_raw)
            if target_raw is not None
            else str(clock.get("target", clock.get("target_hours", "—")))
        )
        pct = clock.get("progress_pct")
        if pct is None and isinstance(elapsed_raw, (int, float)) and isinstance(target_raw, (int, float)) and target_raw > 0:
            pct = round(min(100.0, 100.0 * float(elapsed_raw) / float(target_raw)), 1)
        pct_str = f"{pct}%" if pct is not None else "—"
        clock_status = clock.get("status", "active")
        blocks.append(
            '<div class="card">'
            '<h2 class="section-title"><span>Campaign Clock Elapsed / Target</span>'
            f"{_status_badge(clock_status)}</h2>"
            '<div class="metric-grid">'
            f'<div class="metric-item"><div class="metric-label">Elapsed</div>'
            f'<div class="metric-value mono">{html.escape(elapsed_disp)}</div></div>'
            f'<div class="metric-item"><div class="metric-label">Target</div>'
            f'<div class="metric-value mono">{html.escape(target_disp)}</div></div>'
            f'<div class="metric-item"><div class="metric-label">Completion</div>'
            f'<div class="metric-value mono">{html.escape(pct_str)}</div></div>'
            "</div></div>"
        )

    if map_elites:
        me_cards = "".join(
            '<div class="metric-item">'
            f'<div class="metric-label">{html.escape(str(k))}</div>'
            f'<div class="metric-value mono">{html.escape(json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else str(v))}</div>'
            "</div>"
            for k, v in map_elites.items()
        )
        blocks.append(
            '<div class="card">'
            '<h2 class="section-title">MAP-Elites Archive Stats</h2>'
            f'<div class="metric-grid">{me_cards}</div>'
            "</div>"
        )

    if curve:
        blocks.append(
            '<div class="card">'
            '<h2 class="section-title">Blind Ring-0 Score Curve</h2>'
            f"{_render_ring0_curve_svg(curve)}"
            "</div>"
        )

    if lineage:
        lin_rows: List[str] = []
        for idx, gen in enumerate(lineage):
            gen_id = gen.get("generation", gen.get("id", idx))
            parent = gen.get("parent", gen.get("parent_id", "—"))
            verdict = gen.get("verdict") or gen.get("status") or "evaluated"
            score = gen.get("blind_ring0_score", gen.get("ring0_score", gen.get("score", "—")))
            note = gen.get("summary") or gen.get("mutation") or gen.get("notes") or "—"
            lin_rows.append(
                "<tr>"
                f'<td class="mono">{html.escape(str(gen_id))}</td>'
                f'<td class="mono">{html.escape(str(parent))}</td>'
                f"<td>{_status_badge(verdict)}</td>"
                f'<td class="mono">{html.escape(str(score))}</td>'
                f"<td>{html.escape(str(note))}</td>"
                "</tr>"
            )
        blocks.append(
            '<div class="card">'
            '<h2 class="section-title">RSI Generation Lineage</h2>'
            "<table><thead><tr><th>Gen</th><th>Parent</th><th>Verdict</th><th>Score</th><th>Summary</th></tr></thead>"
            f"<tbody>{''.join(lin_rows)}</tbody></table>"
            "</div>"
        )

    if skills:
        skill_rows: List[str] = []
        for sk in skills:
            sk_name = sk.get("name") or sk.get("tool_name") or "unnamed_skill"
            sk_status = sk.get("status") or ("accepted" if sk.get("accepted", True) else "rejected")
            sk_details: List[str] = []
            for k in ("fuzz_trials", "fuzz_trials_run", "origin", "description", "steps"):
                if k in sk and sk[k] not in (None, ""):
                    sk_details.append(f"{k}: {sk[k]}")
            skill_rows.append(
                "<tr>"
                f'<td class="mono">{html.escape(str(sk_name))}</td>'
                f"<td>{_status_badge(sk_status)}</td>"
                f"<td>{html.escape(' · '.join(sk_details) if sk_details else '—')}</td>"
                "</tr>"
            )
        blocks.append(
            '<div class="card">'
            '<h2 class="section-title">Compiled Cerebellar Skills</h2>'
            "<table><thead><tr><th>Skill</th><th>Status</th><th>Details</th></tr></thead>"
            f"<tbody>{''.join(skill_rows)}</tbody></table>"
            "</div>"
        )

    v070_summary = rsi_telemetry.get("v070_summary") or {}
    if v070_summary:
        v070_cards: List[str] = []
        for k, v in v070_summary.items():
            if k == "campaign_clock":
                continue
            formatted = json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else str(v)
            v070_cards.append(
                '<div class="metric-item">'
                f'<div class="metric-label">{html.escape(str(k))}</div>'
                f'<div class="metric-value mono">{html.escape(formatted)}</div>'
                "</div>"
            )
        if v070_cards:
            blocks.append(
                '<div class="card">'
                '<h2 class="section-title">v0.7.0 Endogenous RSI &amp; Connectome</h2>'
                f'<div class="metric-grid">{"".join(v070_cards)}</div>'
                "</div>"
            )

    return f'<section class="grid-2">{"".join(blocks)}</section>'


def render_dashboard_html(state: Dict[str, Any], refresh_seconds: int = DEFAULT_REFRESH_SECONDS) -> str:
    """Render the Mission Control HTML dashboard from a telemetry state dict."""
    progress = state.get("progress") if isinstance(state.get("progress"), dict) else {}
    progress_meta = state.get("progress_meta") if isinstance(state.get("progress_meta"), dict) else {}
    carbon_sync = state.get("carbon_sync") if isinstance(state.get("carbon_sync"), dict) else {}
    rsi_telemetry = state.get("rsi_telemetry") if isinstance(state.get("rsi_telemetry"), dict) else {}

    project_name = str(progress.get("project") or "Project Armstrong")
    version = str(progress.get("version") or "v0.5.4")
    phase = str(progress.get("phase") or progress.get("milestone") or "Mission Control Telemetry")
    overall_status = str(progress.get("status") or progress_meta.get("status") or "idle")
    updated_at = str(
        progress.get("updated_at")
        or progress_meta.get("mtime_utc")
        or carbon_sync.get("mtime_utc")
        or state.get("server_time_utc")
        or "—"
    )
    branch = str(progress.get("branch") or carbon_sync.get("branch") or "—")
    commit = str(progress.get("commit") or carbon_sync.get("commit") or "—")

    workers = _normalize_entries(progress.get("workers") or progress.get("agents"))
    milestones = _normalize_entries(progress.get("milestones") or progress.get("tasks") or progress.get("stages"))

    progress_alert = ""
    p_status = progress_meta.get("status", "missing")
    if p_status == "missing":
        progress_alert = (
            '<div class="alert alert-warn">'
            f'<strong>progress.json not found</strong> at <code>{html.escape(str(progress_meta.get("path", "")))}</code>. '
            "Waiting for telemetry updates."
            "</div>"
        )
    elif p_status != "ok":
        progress_alert = (
            '<div class="alert alert-err">'
            f'<strong>Malformed progress.json</strong> ({html.escape(str(progress_meta.get("error", "parse error")))}). '
            "Serving fallback dashboard safely."
            "</div>"
        )

    carbon_alert = ""
    c_status = carbon_sync.get("status", "missing")
    if c_status == "missing":
        carbon_alert = (
            '<div class="alert alert-warn">'
            f'<strong>carbon_sync.md not found</strong> at <code>{html.escape(str(carbon_sync.get("path", "")))}</code>.'
            "</div>"
        )
    elif c_status != "ok":
        carbon_alert = (
            '<div class="alert alert-err">'
            f'<strong>Could not read carbon_sync.md</strong>: {html.escape(str(carbon_sync.get("error", "unknown error")))}'
            "</div>"
        )

    rendered_carbon_html = render_markdown_safe(str(carbon_sync.get("content") or ""))
    refresh_meta = (
        f'<meta http-equiv="refresh" content="{int(refresh_seconds)}" />'
        if refresh_seconds and refresh_seconds > 0
        else ""
    )
    refresh_label = f"Auto-refresh: {int(refresh_seconds)}s" if refresh_seconds and refresh_seconds > 0 else "Auto-refresh: off"

    raw_progress_json = html.escape(json.dumps(progress, indent=2, sort_keys=True)) if progress else "{}"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  {refresh_meta}
  <title>{html.escape(project_name)} — Mission Control ({html.escape(version)})</title>
  <style>
    :root {{
      --bg: #0b1020;
      --panel: #121a2e;
      --panel-alt: #18233d;
      --border: #253457;
      --text: #e6edf8;
      --muted: #93a4c3;
      --accent: #5cc8ff;
      --ok-bg: #123b2a;
      --ok-fg: #6ee7b7;
      --warn-bg: #3b2d12;
      --warn-fg: #fcd34d;
      --err-bg: #451a1f;
      --err-fg: #fca5a5;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
      background: radial-gradient(circle at top right, #162241 0%, var(--bg) 55%);
      color: var(--text);
      line-height: 1.55;
    }}
    .container {{
      max-width: 1180px;
      margin: 0 auto;
      padding: 24px 20px 48px;
    }}
    header {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 16px;
      padding-bottom: 18px;
      border-bottom: 1px solid var(--border);
      margin-bottom: 22px;
    }}
    h1 {{
      margin: 0;
      font-size: 1.65rem;
      letter-spacing: 0.01em;
    }}
    .subtitle {{
      color: var(--muted);
      font-size: 0.92rem;
      margin-top: 4px;
    }}
    .header-meta {{
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      align-items: center;
      font-size: 0.85rem;
      color: var(--muted);
    }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 14px;
      margin-bottom: 20px;
    }}
    .card {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 16px 18px;
      box-shadow: 0 6px 20px rgba(0, 0, 0, 0.25);
    }}
    .kpi-label {{
      font-size: 0.78rem;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--muted);
      margin-bottom: 6px;
    }}
    .kpi-value {{
      font-size: 1.15rem;
      font-weight: 600;
      word-break: break-word;
    }}
    .grid-2 {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
      gap: 16px;
      margin-bottom: 20px;
    }}
    .section-title {{
      margin: 0 0 12px;
      font-size: 1.05rem;
      color: var(--accent);
      display: flex;
      justify-content: space-between;
      align-items: center;
    }}
    .badge {{
      display: inline-block;
      padding: 2px 9px;
      border-radius: 999px;
      font-size: 0.78rem;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }}
    .badge-ok {{ background: var(--ok-bg); color: var(--ok-fg); }}
    .badge-warn {{ background: var(--warn-bg); color: var(--warn-fg); }}
    .badge-err {{ background: var(--err-bg); color: var(--err-fg); }}
    .badge-neutral {{ background: var(--panel-alt); color: var(--muted); }}
    .alert {{
      padding: 12px 14px;
      border-radius: 10px;
      margin-bottom: 16px;
      font-size: 0.9rem;
      border: 1px solid var(--border);
    }}
    .alert-warn {{ background: var(--warn-bg); color: var(--warn-fg); }}
    .alert-err {{ background: var(--err-bg); color: var(--err-fg); }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.9rem;
    }}
    th, td {{
      text-align: left;
      padding: 9px 10px;
      border-bottom: 1px solid var(--border);
      vertical-align: top;
    }}
    th {{
      color: var(--muted);
      font-weight: 600;
      font-size: 0.8rem;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }}
    .metric-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 10px;
    }}
    .metric-item {{
      background: var(--panel-alt);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px 12px;
    }}
    .metric-label {{
      font-size: 0.76rem;
      color: var(--muted);
      margin-bottom: 4px;
      word-break: break-word;
    }}
    .metric-value {{
      font-size: 0.98rem;
      font-weight: 600;
      word-break: break-word;
    }}
    .mono, code, pre {{
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    }}
    code {{
      background: var(--panel-alt);
      padding: 1px 5px;
      border-radius: 4px;
      font-size: 0.88em;
    }}
    pre {{
      background: #090e1a;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 12px;
      overflow-x: auto;
      font-size: 0.84rem;
    }}
    .markdown h2, .markdown h3, .markdown h4, .markdown h5 {{
      color: var(--text);
      margin: 16px 0 8px;
    }}
    .markdown ul, .markdown ol {{
      padding-left: 22px;
      margin: 6px 0 12px;
    }}
    .markdown a {{ color: var(--accent); }}
    .muted {{ color: var(--muted); }}
    details summary {{
      cursor: pointer;
      color: var(--accent);
      font-size: 0.9rem;
      margin-top: 10px;
    }}
    footer {{
      margin-top: 24px;
      color: var(--muted);
      font-size: 0.82rem;
      display: flex;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 10px;
    }}
    footer a {{ color: var(--accent); text-decoration: none; }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>{html.escape(project_name)} · Mission Control</h1>
        <div class="subtitle">{html.escape(phase)}</div>
      </div>
      <div class="header-meta">
        {_status_badge(overall_status)}
        <span class="mono">{html.escape(version)}</span>
        <span>{html.escape(refresh_label)}</span>
        <a href="/api/progress" style="color: var(--accent);">JSON API</a>
      </div>
    </header>

    {progress_alert}

    <section class="kpi-grid">
      <div class="card">
        <div class="kpi-label">Version &amp; Phase</div>
        <div class="kpi-value">{html.escape(version)}</div>
        <div class="muted">{html.escape(phase)}</div>
      </div>
      <div class="card">
        <div class="kpi-label">Git Context</div>
        <div class="kpi-value mono">{html.escape(branch)}</div>
        <div class="muted mono">{html.escape(commit[:12] if len(commit) > 12 else commit)}</div>
      </div>
      <div class="card">
        <div class="kpi-label">Workers / Milestones</div>
        <div class="kpi-value">{len(workers)} workers · {len(milestones)} milestones</div>
        <div class="muted">progress.json: {html.escape(str(p_status))}</div>
      </div>
      <div class="card">
        <div class="kpi-label">Last Updated (UTC)</div>
        <div class="kpi-value mono">{html.escape(updated_at)}</div>
        <div class="muted">Server: {html.escape(str(state.get("server_time_utc", "—")))}</div>
      </div>
    </section>

    <section class="card" style="margin-bottom: 20px;">
      <h2 class="section-title">Benchmark &amp; Pytest Metrics</h2>
      {_render_metrics_block(progress)}
    </section>

    <section class="grid-2">
      <div class="card">
        <h2 class="section-title">Swarm Workers</h2>
        {_render_entries_table(workers, "No worker entries in progress.json.")}
      </div>
      <div class="card">
        <h2 class="section-title">Milestones &amp; Stages</h2>
        {_render_entries_table(milestones, "No milestone entries in progress.json.")}
      </div>
    </section>

    {_render_rsi_telemetry_section(rsi_telemetry)}

    <section class="card">
      <h2 class="section-title">
        <span>Carbon Sync Digest</span>
        {_status_badge(c_status)}
      </h2>
      {carbon_alert}
      <div class="markdown">
        {rendered_carbon_html}
      </div>
      <details>
        <summary>Inspect raw progress.json payload</summary>
        <pre><code>{raw_progress_json}</code></pre>
      </details>
    </section>

    <footer>
      <span>Artifacts directory: <code class="mono">{html.escape(str(state.get("artifacts_dir", "")))}</code></span>
      <span>Endpoints: <a href="/">/</a> · <a href="/api/progress">/api/progress</a> · <a href="/health">/health</a></span>
    </footer>
  </div>
</body>
</html>
"""


class MissionControlHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: Tuple[str, int],
        handler_cls: type[BaseHTTPRequestHandler],
        *,
        artifacts_dir: str | Path = DEFAULT_ARTIFACTS_DIR,
        refresh_seconds: int = DEFAULT_REFRESH_SECONDS,
        quiet: bool = False,
    ) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.refresh_seconds = int(refresh_seconds)
        self.quiet = quiet
        super().__init__(server_address, handler_cls)


class MissionControlRequestHandler(BaseHTTPRequestHandler):
    server: MissionControlHTTPServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        if not getattr(self.server, "quiet", False):
            super().log_message(format, *args)

    def _send_bytes(self, status: HTTPStatus, content_type: str, payload: bytes, head_only: bool = False) -> None:
        self.send_response(int(status))
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if not head_only:
            self.wfile.write(payload)

    def _handle_request(self, head_only: bool = False) -> None:
        parsed = urlparse(self.path)
        route = parsed.path
        query = parse_qs(parsed.query)

        if route in ("/", "/index.html"):
            state = load_telemetry_state(self.server.artifacts_dir)
            refresh_sec = self.server.refresh_seconds
            if "refresh" in query:
                try:
                    refresh_sec = max(0, int(query["refresh"][0]))
                except ValueError:
                    pass
            body = render_dashboard_html(state, refresh_seconds=refresh_sec).encode("utf-8")
            self._send_bytes(HTTPStatus.OK, "text/html; charset=utf-8", body, head_only=head_only)
            return

        if route == "/api/progress":
            state = load_telemetry_state(self.server.artifacts_dir)
            body = json.dumps(state, indent=2).encode("utf-8")
            self._send_bytes(HTTPStatus.OK, "application/json; charset=utf-8", body, head_only=head_only)
            return

        if route == "/health":
            health = {
                "status": "ok",
                "service": "armstrong-mission-control",
                "artifacts_dir": str(self.server.artifacts_dir),
                "server_time_utc": _utc_iso(),
            }
            body = json.dumps(health).encode("utf-8")
            self._send_bytes(HTTPStatus.OK, "application/json; charset=utf-8", body, head_only=head_only)
            return

        err_body = json.dumps({"error": "Not Found", "path": route}).encode("utf-8")
        self._send_bytes(HTTPStatus.NOT_FOUND, "application/json; charset=utf-8", err_body, head_only=head_only)

    def do_GET(self) -> None:  # noqa: N802
        self._handle_request(head_only=False)

    def do_HEAD(self) -> None:  # noqa: N802
        self._handle_request(head_only=True)


def create_server(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    artifacts_dir: str | Path = DEFAULT_ARTIFACTS_DIR,
    *,
    refresh_seconds: int = DEFAULT_REFRESH_SECONDS,
    quiet: bool = False,
) -> MissionControlHTTPServer:
    """Create a configured MissionControlHTTPServer (pass port=0 for an ephemeral test port)."""
    return MissionControlHTTPServer(
        (host, int(port)),
        MissionControlRequestHandler,
        artifacts_dir=artifacts_dir,
        refresh_seconds=refresh_seconds,
        quiet=quiet,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Serve Project Armstrong local Mission Control telemetry dashboard."
    )
    parser.add_argument("--host", default=DEFAULT_HOST, help=f"Bind host (default: {DEFAULT_HOST})")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Bind port (default: {DEFAULT_PORT})")
    parser.add_argument(
        "--artifacts-dir",
        default=DEFAULT_ARTIFACTS_DIR,
        help=f"Directory containing progress.json and carbon_sync.md (default: {DEFAULT_ARTIFACTS_DIR})",
    )
    parser.add_argument(
        "--refresh-seconds",
        type=int,
        default=DEFAULT_REFRESH_SECONDS,
        help=f"HTML auto-refresh interval in seconds; 0 disables (default: {DEFAULT_REFRESH_SECONDS})",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    args = build_arg_parser().parse_args(argv)
    server = create_server(
        host=args.host,
        port=args.port,
        artifacts_dir=args.artifacts_dir,
        refresh_seconds=args.refresh_seconds,
        quiet=False,
    )
    bound_host, bound_port = server.server_address[:2]
    print(
        f"[Armstrong] Mission Control serving http://{bound_host}:{bound_port} "
        f"(artifacts={Path(args.artifacts_dir).resolve()})"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[Armstrong] Mission Control shutting down.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
