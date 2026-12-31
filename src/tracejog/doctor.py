"""Environment, companion-tool, and memory-index health diagnostics (`tracejog doctor`)."""

from __future__ import annotations

import platform
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

from tracejog.consolidate import resolve_gesearch_bin
from tracejog.schema import card_status, load_episode_cards


def _probe_version(binary: Path | str, args: list[str]) -> str | None:
    try:
        proc = subprocess.run(
            [str(binary), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            timeout=5,
        )
        out = (proc.stdout or proc.stderr or "").strip()
        return out.splitlines()[0] if out else None
    except Exception:
        return None


def _check_memory_dir(memory_dir: Path | None) -> dict[str, Any]:
    if memory_dir is None:
        return {"checked": False}
    cards_path = memory_dir / "episode_cards.jsonl"
    cards_md_dir = memory_dir / "memory_cards"
    quarantine_dir = memory_dir / "quarantine"
    mem_idx = memory_dir / "memory-index"

    exists = memory_dir.is_dir()
    cards = load_episode_cards(cards_path) if cards_path.is_file() else []
    status_counts = Counter(card_status(c) for c in cards)
    md_files = len(list(cards_md_dir.glob("*.md"))) if cards_md_dir.is_dir() else 0
    quarantined_files = len(list(quarantine_dir.glob("*.md"))) if quarantine_dir.is_dir() else 0
    has_index = mem_idx.is_dir() and any(mem_idx.iterdir())

    return {
        "checked": True,
        "memory_dir": str(memory_dir),
        "exists": exists,
        "cards_jsonl_exists": cards_path.is_file(),
        "total_cards": len(cards),
        "status_counts": dict(status_counts),
        "rendered_md_cards": md_files,
        "quarantined_md_cards": quarantined_files,
        "gesearch_index_present": has_index,
        "healthy": exists and cards_path.is_file(),
    }


def run_doctor(
    *,
    memory_dir: Path | None = None,
    gesearch_bin: Path | str | None = None,
) -> dict[str, Any]:
    """Inspect `python`, `git`, optional `trace-collector` and `gesearch`, and memory-index health."""
    git_bin = shutil.which("git")
    gs_bin = resolve_gesearch_bin(gesearch_bin)
    tc_bin = shutil.which("trace-collector")

    checks = {
        "python": {
            "ok": True,
            "version": platform.python_version(),
        },
        "git": {
            "ok": git_bin is not None,
            "path": git_bin,
            "version": _probe_version(git_bin, ["--version"]) if git_bin else None,
        },
        "gesearch": {
            "ok": gs_bin is not None,
            "path": str(gs_bin) if gs_bin else None,
            "version": _probe_version(gs_bin, ["--version"]) if gs_bin else None,
            "fallback": "pure-python-bm25+",
        },
        "trace_collector": {
            "ok": tc_bin is not None,
            "path": tc_bin,
            "version": _probe_version(tc_bin, ["--version"]) if tc_bin else None,
        },
        "memory": _check_memory_dir(memory_dir),
    }

    # Core traceJog is healthy as long as Python >= 3.12 and git are available
    # (gesearch and trace-collector are optional companion tools).
    mem = checks["memory"]
    overall_ok = checks["python"]["ok"] and checks["git"]["ok"] and (
        not mem["checked"] or mem["healthy"]
    )

    return {
        "ok": overall_ok,
        "checks": checks,
    }


def format_doctor_human(report: dict[str, Any]) -> str:
    c = report["checks"]
    lines = [
        f"traceJog doctor: {'OK' if report['ok'] else 'DEGRADED'}",
        f"  python:          {c['python']['version']} [ok]",
        f"  git:             {c['git']['path'] or 'not found'} [{'ok' if c['git']['ok'] else 'MISSING'}]",
        f"  gesearch:        {c['gesearch']['path'] or 'not found (using built-in BM25+ fallback)'} [{'ok' if c['gesearch']['ok'] else 'fallback'}]",
        f"  trace-collector: {c['trace_collector']['path'] or 'not found (optional)'} [{'ok' if c['trace_collector']['ok'] else 'optional'}]",
    ]
    mem = c["memory"]
    if mem.get("checked"):
        sc = mem.get("status_counts") or {}
        lines.append(
            f"  memory_dir:      {mem['memory_dir']} "
            f"(cards={mem['total_cards']}, fresh={sc.get('FRESH', 0)}, "
            f"stale={sc.get('STALE_UNVERIFIED', 0)}, quarantined={sc.get('QUARANTINED', 0)}, "
            f"gesearch_index={'yes' if mem['gesearch_index_present'] else 'no'})"
        )
    return "\n".join(lines)
