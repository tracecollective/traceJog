"""Git-diff staleness detection and quarantine for Episode Cards."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

from tracejog.consolidate import get_git_sha, index_memory_with_gesearch, resolve_gesearch_bin
from tracejog.schema import load_episode_cards, save_episode_cards


def check_stale_cards(
    repo: Path,
    memory_dir: Path,
    *,
    quarantine: bool = False,
    include_dirty: bool = False,
    write_back: bool = False,
    gesearch_bin: Path | str | None = None,
) -> dict[str, Any]:
    """Check Episode Cards in `memory_dir` against `git diff <card.git_sha>..HEAD`.

    When `quarantine=True`:
      - Marks touched cards `QUARANTINED` in `episode_cards.jsonl`
      - Moves their rendered `.md` files from `memory_cards/` to `quarantine/`
      - Re-indexes `memory-index/` if `gesearch` is available and an index already exists
    """
    cards_path = memory_dir / "episode_cards.jsonl"
    if not cards_path.is_file():
        raise FileNotFoundError(f"Episode cards file not found: {cards_path}")

    cards = load_episode_cards(cards_path)
    head_sha = get_git_sha(repo)

    dirty_files: set[str] = set()
    if include_dirty:
        proc = subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            timeout=15,
        )
        for line in proc.stdout.splitlines():
            if len(line) >= 4:
                dirty_files.add(line[3:].strip())

    diff_cache: dict[str, set[str]] = {}
    fresh_count = 0
    stale_count = 0
    quarantined_ids: list[str] = []
    details: list[dict[str, Any]] = []

    cards_md_dir = memory_dir / "memory_cards"
    quarantine_dir = memory_dir / "quarantine"

    for card in cards:
        base_sha = (
            card.get("git_sha")
            or (card.get("lifecycle") or {}).get("last_verified_sha")
            or ""
        )
        changed: set[str] = set(dirty_files)
        if base_sha and base_sha != "unknown" and head_sha != "unknown" and base_sha != head_sha:
            if base_sha not in diff_cache:
                proc = subprocess.run(
                    ["git", "-C", str(repo), "diff", "--name-only", f"{base_sha}..{head_sha}"],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    check=False,
                    timeout=15,
                )
                diff_cache[base_sha] = {
                    line.strip() for line in proc.stdout.splitlines() if line.strip()
                }
            changed |= diff_cache[base_sha]

        anchors = list(card.get("touched_files") or []) + list(card.get("decoy_paths") or [])
        hit_files: list[str] = []
        for ch in sorted(changed):
            ch_norm = ch.replace("\\", "/")
            for anc in anchors:
                if not anc:
                    continue
                anc_norm = anc.replace("\\", "/")
                if (
                    ch_norm == anc_norm
                    or ch_norm.endswith(anc_norm)
                    or (anc_norm.endswith("/") and ch_norm.startswith(anc_norm))
                ):
                    if ch_norm not in hit_files:
                        hit_files.append(ch_norm)

        lc = card.setdefault("lifecycle", {})
        eid = card["episode_id"]
        if hit_files:
            lc["status"] = "QUARANTINED" if quarantine else "STALE_UNVERIFIED"
            lc["stale_files"] = hit_files
            stale_count += 1
            if quarantine:
                quarantined_ids.append(eid)
                src_md = cards_md_dir / f"{eid}.md"
                if src_md.is_file():
                    quarantine_dir.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(src_md), str(quarantine_dir / f"{eid}.md"))
        else:
            if lc.get("status") != "QUARANTINED":
                lc["status"] = "FRESH"
                lc.pop("stale_files", None)
                fresh_count += 1
            else:
                stale_count += 1

        details.append(
            {
                "episode_id": eid,
                "base_sha": base_sha[:8],
                "head_sha": head_sha[:8],
                "status": lc["status"],
                "stale_files": hit_files,
            }
        )

    if write_back or quarantine:
        save_episode_cards(cards_path, cards)

    reindexed = False
    if quarantine and quarantined_ids:
        mem_idx = memory_dir / "memory-index"
        gs_bin = resolve_gesearch_bin(gesearch_bin)
        if gs_bin is not None and mem_idx.is_dir() and cards_md_dir.is_dir():
            remaining = list(cards_md_dir.glob("*.md"))
            if remaining:
                index_memory_with_gesearch(cards_md_dir, mem_idx, gs_bin)
                reindexed = True
            else:
                shutil.rmtree(mem_idx, ignore_errors=True)

    return {
        "repo": str(repo),
        "memory_dir": str(memory_dir),
        "head_sha": head_sha,
        "total_cards": len(cards),
        "fresh": fresh_count,
        "stale": stale_count,
        "quarantined": quarantined_ids,
        "reindexed": reindexed,
        "cards": details,
    }
