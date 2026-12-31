"""Offline sleep-consolidation pipeline: ATIF v2.0 -> 90us triage -> Episode Cards -> memory index."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from tracejog.schema import (
    TriagedSpan,
    est_tokens,
    render_episode_card_md,
    save_episode_cards,
    validate_no_broad_decoy_paths,
)
from tracejog.triage import (
    DEFAULT_DECOY_PATTERNS,
    RE_ERR_TAG,
    RE_FILE_PATH,
    RE_TEST_FILE,
    extract_error_tags,
    extract_qid,
    extract_step_tool_call,
    is_search_tool,
    triage_span_fast,
)

_RE_SUBSYS_CAT = re.compile(r"[a-z]+_\d+_([a-z0-9_]+)_\d+$")
_RE_TMP_PATH = re.compile(r"/tmp/[a-zA-Z0-9_.-]+(?:/[a-zA-Z0-9_.-]+)*")


def resolve_gesearch_bin(explicit: Path | str | None = None) -> Path | None:
    """Locate `gesearch` (or `hysearch`) via explicit arg, env var, or PATH."""
    candidates: list[str] = []
    if explicit is not None:
        candidates.append(str(explicit))
    env_bin = os.environ.get("TRACEJOG_GESEARCH_BIN")
    if env_bin:
        candidates.append(env_bin)

    for cand in candidates:
        p = Path(cand)
        if p.is_file():
            return p
        found = shutil.which(cand)
        if found:
            return Path(found)

    for name in ("gesearch", "hysearch"):
        found = shutil.which(name)
        if found:
            return Path(found)
    return None


def get_git_sha(repo: Path | None) -> str:
    """Return HEAD git SHA for `repo`, or `'unknown'` if unavailable."""
    if repo is None or not repo.exists():
        return "unknown"
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=True,
            timeout=10,
        )
        return proc.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def _infer_category(qid: str) -> str:
    m = _RE_SUBSYS_CAT.search(qid)
    if m:
        return m.group(1)
    return qid or "general"


def _sanitize_cmd(cmd: str) -> str:
    cleaned = _RE_TMP_PATH.sub("/tmp/<work_dir>", cmd.strip())
    return cleaned[:160]


def consolidate_atif_files(
    atif_paths: list[Path],
    *,
    allow_qids: set[str] | None = None,
    forbid_qids: set[str] | None = None,
    filter_allowlist: bool = False,
    min_friction: int = 1,
    git_sha: str = "unknown",
    repo_name: str = "default",
    seed_cards_path: Path | None = None,
    decoy_patterns: tuple[str, ...] = DEFAULT_DECOY_PATTERNS,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run sub-90us span triage over ATIF v2.0 traces and emit compact Episode Cards."""
    allow_set = allow_qids or set()
    forbid_set = forbid_qids or set()
    min_friction = max(1, int(min_friction))

    total_trajs = 0
    ingested_trajs = 0
    skipped_trajs = 0
    forbid_seen = 0
    total_spans = 0
    friction_spans: list[TriagedSpan] = []
    label_counts: dict[str, int] = defaultdict(int)
    ingested_qids: set[str] = set()

    cat_frictions: dict[str, list[TriagedSpan]] = defaultdict(list)
    cat_recoveries: dict[str, list[str]] = defaultdict(list)
    cat_recovery_cmds: dict[str, list[str]] = defaultdict(list)
    cat_err_tags: dict[str, list[str]] = defaultdict(list)
    cat_err_msgs: dict[str, list[str]] = defaultdict(list)

    t0 = time.perf_counter()
    triage_elapsed_s = 0.0

    for ap in atif_paths:
        for raw_line in ap.read_text(encoding="utf-8").splitlines():
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            traj = json.loads(raw_line)
            total_trajs += 1
            qid = extract_qid(traj)

            if forbid_set and qid in forbid_set:
                forbid_seen += 1
                if not filter_allowlist:
                    raise ValueError(
                        f"LEAKAGE_DETECTED: Held-out QID {qid!r} found in {ap}. "
                        "Refusing to consolidate held-out evaluation traces."
                    )
                skipped_trajs += 1
                continue

            if allow_set and qid not in allow_set:
                if filter_allowlist:
                    skipped_trajs += 1
                    continue

            ingested_trajs += 1
            ingested_qids.add(qid)
            sid = str(traj.get("session_id") or qid)
            cat = _infer_category(qid)

            prev_search_cmds: list[str] = []
            consec_searches = 0
            traj_had_friction = False

            for step in traj.get("steps") or []:
                parsed = extract_step_tool_call(step)
                if parsed is None:
                    continue
                cmd, tools, ec, oc, preview = parsed
                total_spans += 1
                ts_start = time.perf_counter()
                tri = triage_span_fast(
                    session_id=sid,
                    qid=qid,
                    step_id=int(step.get("step_id", 0)),
                    command=cmd,
                    tools=tools,
                    exit_code=ec,
                    output_chars=oc,
                    preview=preview,
                    prev_search_cmds=prev_search_cmds,
                    consecutive_searches=consec_searches,
                    decoy_patterns=decoy_patterns,
                )
                triage_elapsed_s += time.perf_counter() - ts_start

                label_counts[tri.label] += 1
                if is_search_tool(tools):
                    prev_search_cmds.append(cmd)
                    consec_searches += 1
                else:
                    consec_searches = 0

                if tri.label != "none":
                    friction_spans.append(tri)
                    cat_frictions[cat].append(tri)
                    traj_had_friction = True
                    for tag, msg in RE_ERR_TAG.findall(preview):
                        if tag not in cat_err_tags[cat]:
                            cat_err_tags[cat].append(tag)
                        short_msg = (msg or "").strip()[:90]
                        if short_msg and short_msg not in cat_err_msgs[cat]:
                            cat_err_msgs[cat].append(short_msg)
                    for tag in extract_error_tags(preview, include_exceptions=True):
                        if tag not in cat_err_tags[cat]:
                            cat_err_tags[cat].append(tag)
                elif traj_had_friction and ec == 0:
                    # Capture verified recovery files and winning CLI commands
                    for fp in RE_FILE_PATH.findall(cmd):
                        if not RE_TEST_FILE.search(fp) and fp not in cat_recoveries[cat]:
                            cat_recoveries[cat].append(fp)
                    if not is_search_tool(tools) and cmd.strip() and "--help" not in cmd:
                        san = _sanitize_cmd(cmd)
                        if san not in cat_recovery_cmds[cat]:
                            cat_recovery_cmds[cat].append(san)

    total_elapsed_s = time.perf_counter() - t0
    us_per_span = (triage_elapsed_s / max(1, total_spans)) * 1_000_000.0

    cards: list[dict[str, Any]] = []
    if seed_cards_path and seed_cards_path.is_file():
        for line in seed_cards_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            card = json.loads(line)
            card["git_sha"] = git_sha
            card.setdefault("source_split", "train_only")
            cat_key = str(card.get("category") or "")
            matched_fr = cat_frictions.get(cat_key, [])
            if not card.get("error_tags"):
                inferred_tags = list(cat_err_tags.get(cat_key, []))
                for field_name in ("symptom", "avoid", "proof"):
                    for tag in extract_error_tags(str(card.get(field_name) or "")):
                        if tag not in inferred_tags:
                            inferred_tags.append(tag)
                card["error_tags"] = inferred_tags
            card["lifecycle"] = {
                "status": "FRESH",
                "last_verified_sha": git_sha,
                "friction_spans_observed": len(matched_fr),
                "source_qids": (
                    sorted({f.qid for f in matched_fr})
                    if matched_fr
                    else sorted(ingested_qids)[:3]
                ),
            }
            card["est_tokens"] = est_tokens(render_episode_card_md(card))
            cards.append(card)
    else:
        idx = 1
        for cat, fr_list in sorted(cat_frictions.items()):
            if len(fr_list) < min_friction:
                continue
            decoys = sorted(
                {p for f in fr_list if f.label == "decoy_hit" for p in f.matched_paths}
            )[:4]
            missing = sorted(
                {p for f in fr_list if f.label == "shell_error" for p in f.matched_paths}
            )[:4]
            recov_files = cat_recoveries.get(cat, [])[:4]
            recov_cmds = cat_recovery_cmds.get(cat, [])
            err_tags = cat_err_tags.get(cat, [])[:4]
            err_msgs = cat_err_msgs.get(cat, [])

            if not decoys and not missing and not recov_files and not recov_cmds and not err_tags:
                continue

            if err_tags:
                msg_suffix = f" ({err_msgs[0]})" if err_msgs else ""
                symptom = f"{cat}: {', '.join(err_tags)}{msg_suffix}"
            else:
                labels = ", ".join(sorted({f.label for f in fr_list}))
                symptom = f"{cat}: {len(fr_list)} friction spans ({labels})."

            avoid_items = decoys + missing
            if avoid_items:
                avoid = ", ".join(avoid_items[:3])
            else:
                avoid = f"Unconfigured/failed invocation ({_sanitize_cmd(fr_list[0].command)[:90]})"

            if recov_cmds and err_tags:
                do_str = recov_cmds[-1]
            elif recov_files:
                do_str = f"Use verified recovery files: {', '.join(recov_files[:3])}."
            elif recov_cmds:
                do_str = recov_cmds[-1]
            else:
                do_str = "Narrow search query to exact symbol names or file paths."

            qids = sorted({f.qid for f in fr_list})
            proof = f"Distilled from {len(fr_list)} friction spans across {len(qids)} session(s)."

            card = {
                "episode_id": f"ep_{idx:02d}_{cat}",
                "card_type": "scar",
                "repo": repo_name,
                "category": cat,
                "source_split": "train_only",
                "git_sha": git_sha,
                "symptom": symptom,
                "avoid": avoid,
                "do": do_str,
                "proof": proof,
                "decoy_paths": decoys,
                "missing_paths": missing,
                "touched_files": recov_files,
                "error_tags": err_tags,
                "lifecycle": {
                    "status": "FRESH",
                    "last_verified_sha": git_sha,
                    "friction_spans_observed": len(fr_list),
                    "source_qids": qids,
                },
            }
            card["est_tokens"] = est_tokens(render_episode_card_md(card))
            cards.append(card)
            idx += 1

    validate_no_broad_decoy_paths(cards)

    # Final fail-closed anti-leakage assertion
    if forbid_set:
        if ingested_qids & forbid_set:
            raise AssertionError("LEAKAGE_DETECTED in ingested_qids!")
        for card in cards:
            sq = set((card.get("lifecycle") or {}).get("source_qids") or [])
            if sq & forbid_set:
                raise AssertionError(f"LEAKAGE_DETECTED in card {card['episode_id']}!")

    report: dict[str, Any] = {
        "total_trajectories_scanned": total_trajs,
        "ingested_trajectories": ingested_trajs,
        "skipped_trajectories": skipped_trajs,
        "ingested_unique_qids": len(ingested_qids),
        "leakage_audit": {
            "heldout_seen": forbid_seen,
            "heldout_ingested": 0,
            "zero_heldout_leakage": True,
        },
        "triage_stats": {
            "total_spans": total_spans,
            "friction_spans": len(friction_spans),
            "keep_rate": round(len(friction_spans) / max(1, total_spans), 4),
            "label_counts": dict(label_counts),
            "triage_us_per_span": round(us_per_span, 2),
            "total_elapsed_ms": round(total_elapsed_s * 1000.0, 2),
        },
        "cards_emitted": len(cards),
        "mean_card_tokens": round(sum(c["est_tokens"] for c in cards) / max(1, len(cards)), 1),
        "git_sha": git_sha,
    }
    return cards, report


def index_memory_with_gesearch(
    cards_md_dir: Path,
    index_dir: Path,
    gesearch_bin: Path,
) -> dict[str, Any]:
    """Index rendered Episode Cards into native `gesearch --lane memory`."""
    if index_dir.exists():
        shutil.rmtree(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(gesearch_bin),
        "index",
        str(cards_md_dir),
        "--index-dir",
        str(index_dir),
        "--lane",
        "memory",
        "--memory-dir",
        str(cards_md_dir),
        "--no-sparse",
        "--no-dense",
        "--no-late",
        "--json",
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
        timeout=60,
    )
    return json.loads(proc.stdout)


def consolidate_to_dir(
    atif_paths: list[Path],
    out_dir: Path,
    *,
    repo: Path | None = None,
    repo_name: str | None = None,
    allow_qids: set[str] | None = None,
    forbid_qids: set[str] | None = None,
    filter_allowlist: bool = False,
    min_friction: int = 1,
    seed_cards_path: Path | None = None,
    decoy_patterns: tuple[str, ...] = DEFAULT_DECOY_PATTERNS,
    index_memory: bool = True,
    index_dir: Path | None = None,
    gesearch_bin: Path | str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run full consolidation and persist JSONL, markdown cards, report, and optional memory index."""
    git_sha = get_git_sha(repo)
    resolved_repo_name = repo_name or (repo.name if repo is not None else "default")

    cards, report = consolidate_atif_files(
        atif_paths,
        allow_qids=allow_qids,
        forbid_qids=forbid_qids,
        filter_allowlist=filter_allowlist,
        min_friction=min_friction,
        git_sha=git_sha,
        repo_name=resolved_repo_name,
        seed_cards_path=seed_cards_path,
        decoy_patterns=decoy_patterns,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    cards_md_dir = out_dir / "memory_cards"
    cards_md_dir.mkdir(parents=True, exist_ok=True)

    save_episode_cards(out_dir / "episode_cards.jsonl", cards)

    for old_md in cards_md_dir.glob("*.md"):
        old_md.unlink()
    for card in cards:
        (cards_md_dir / f"{card['episode_id']}.md").write_text(
            render_episode_card_md(card), encoding="utf-8"
        )

    if index_memory and cards:
        gs_bin = resolve_gesearch_bin(gesearch_bin)
        if gs_bin is not None:
            target_idx = index_dir or (out_dir / "memory-index")
            idx_report = index_memory_with_gesearch(cards_md_dir, target_idx, gs_bin)
            report["gesearch_memory_index"] = {
                "binary": str(gs_bin),
                "index_dir": str(target_idx),
                "lane_counts": idx_report.get("manifest", {}).get("lane_counts", {}),
                "chunks": idx_report.get("manifest", {}).get("chunks", 0),
            }
        else:
            report["gesearch_memory_index"] = {
                "indexed": False,
                "reason": "gesearch not found on PATH (built-in pure-Python BM25+ recall ready)",
            }

    (out_dir / "consolidation_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return cards, report
