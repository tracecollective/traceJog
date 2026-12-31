"""Command-line interface for `tracejog`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from tracejog import __version__
from tracejog.consolidate import consolidate_to_dir
from tracejog.doctor import format_doctor_human, run_doctor
from tracejog.recall import recall_memory
from tracejog.stale import check_stale_cards
from tracejog.triage import DEFAULT_DECOY_PATTERNS, load_split_manifest


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tracejog",
        description=(
            "traceJog: Offline sleep-consolidation and score-gated episodic memory "
            "for coding agents."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="subcommand", required=True)

    # 1. consolidate
    p_cons = sub.add_parser(
        "consolidate",
        help="Distill ATIF v2.0 traces into compact ~90-token Episode Cards.",
    )
    p_cons.add_argument(
        "atif",
        nargs="+",
        type=Path,
        help="Input ATIF v2.0 .atif.jsonl file(s).",
    )
    p_cons.add_argument(
        "--out",
        "-o",
        required=True,
        type=Path,
        help="Output memory directory for episode_cards.jsonl, memory_cards/, and report.",
    )
    p_cons.add_argument(
        "--repo",
        type=Path,
        default=None,
        help="Target git repository (for git_sha stamping).",
    )
    p_cons.add_argument(
        "--repo-name",
        default=None,
        help="Repository label stored in Episode Cards (defaults to --repo basename).",
    )
    p_cons.add_argument(
        "--min-friction",
        type=int,
        default=1,
        help="Minimum friction spans per category required to emit a card (default: 1).",
    )
    p_cons.add_argument(
        "--split-manifest",
        type=Path,
        default=None,
        help="Optional split_manifest.json enforcing zero held-out evaluation leakage.",
    )
    p_cons.add_argument(
        "--filter-allowlist",
        action="store_true",
        help="Skip non-allowlisted / held-out traces instead of raising on leakage.",
    )
    p_cons.add_argument(
        "--seed-cards",
        type=Path,
        default=None,
        help="Optional seed Episode Cards JSONL to enrich with triage stats and git_sha.",
    )
    p_cons.add_argument(
        "--decoy-pattern",
        action="append",
        default=[],
        help="Additional exact decoy file path or suffix to flag during triage (repeatable).",
    )
    p_cons.add_argument(
        "--no-index-memory",
        action="store_true",
        help="Skip indexing emitted Episode Cards into gesearch --lane memory.",
    )
    p_cons.add_argument(
        "--index-dir",
        type=Path,
        default=None,
        help="Custom directory for gesearch memory index (default: <out>/memory-index).",
    )
    p_cons.add_argument(
        "--gesearch-bin",
        type=Path,
        default=None,
        help="Explicit path to gesearch / hysearch binary (default: auto-discover on PATH).",
    )
    p_cons.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON report to stdout.",
    )

    # 2. recall
    p_rec = sub.add_parser(
        "recall",
        help="Score-gated recall of <=300-token Episode Cards (gesearch or pure-Python BM25+).",
    )
    p_rec.add_argument("query", help="Search query, error signature, or task intent.")
    p_rec.add_argument(
        "--memory-dir",
        "-m",
        required=True,
        type=Path,
        help="Directory containing episode_cards.jsonl (and optional memory-index/).",
    )
    p_rec.add_argument(
        "--token-budget",
        type=int,
        default=300,
        help="Maximum rendered tokens to return (default: 300).",
    )
    p_rec.add_argument(
        "--min-score",
        type=float,
        default=2.0,
        help="Minimum BM25+ relevance score gate; below this returns 0 hits (default: 2.0).",
    )
    p_rec.add_argument(
        "--max-cards",
        type=int,
        default=2,
        help="Maximum number of Episode Cards to return (default: 2).",
    )
    p_rec.add_argument(
        "--backend",
        choices=("auto", "gesearch", "bm25"),
        default="auto",
        help="Retrieval backend: auto (gesearch if indexed, else BM25+), gesearch, or bm25.",
    )
    p_rec.add_argument(
        "--include-stale",
        action="store_true",
        help="Include STALE_UNVERIFIED / QUARANTINED cards (default: fresh only).",
    )
    p_rec.add_argument(
        "--error-tag",
        action="append",
        default=[],
        help="Enforce exact error_tag compatibility (e.g. ERR_TZ_DRIFT, ValueError; repeatable).",
    )
    p_rec.add_argument(
        "--index-dir",
        type=Path,
        default=None,
        help="Custom gesearch memory-index directory (default: <memory-dir>/memory-index).",
    )
    p_rec.add_argument(
        "--gesearch-bin",
        type=Path,
        default=None,
        help="Explicit path to gesearch / hysearch binary.",
    )
    p_rec.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON response.",
    )

    # 3. check-stale
    p_stale = sub.add_parser(
        "check-stale",
        help="Check Episode Cards against `git diff <card.git_sha>..HEAD` and optionally quarantine.",
    )
    p_stale.add_argument("repo", type=Path, help="Path to target git repository.")
    p_stale.add_argument(
        "--memory-dir",
        "-m",
        required=True,
        type=Path,
        help="Directory containing episode_cards.jsonl and memory_cards/.",
    )
    p_stale.add_argument(
        "--quarantine",
        action="store_true",
        help="Mark stale cards QUARANTINED, move their .md files to quarantine/, and update JSONL.",
    )
    p_stale.add_argument(
        "--include-dirty",
        action="store_true",
        help="Also treat uncommitted working-tree edits as staleness triggers.",
    )
    p_stale.add_argument(
        "--write-back",
        action="store_true",
        help="Write STALE_UNVERIFIED statuses back to episode_cards.jsonl without quarantining.",
    )
    p_stale.add_argument(
        "--gesearch-bin",
        type=Path,
        default=None,
        help="Explicit path to gesearch / hysearch binary (for re-indexing after quarantine).",
    )
    p_stale.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON response.",
    )

    # 4. doctor
    p_doc = sub.add_parser(
        "doctor",
        help="Check python, git, optional companion tools (trace-collector, gesearch), and memory-index health.",
    )
    p_doc.add_argument(
        "--memory-dir",
        "-m",
        type=Path,
        default=None,
        help="Optional memory directory to inspect.",
    )
    p_doc.add_argument(
        "--gesearch-bin",
        type=Path,
        default=None,
        help="Explicit path to gesearch / hysearch binary.",
    )
    p_doc.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON report.",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.subcommand == "consolidate":
        allow_qids, forbid_qids = load_split_manifest(args.split_manifest)
        decoy_patterns = DEFAULT_DECOY_PATTERNS + tuple(args.decoy_pattern or [])
        _, report = consolidate_to_dir(
            args.atif,
            args.out,
            repo=args.repo,
            repo_name=args.repo_name,
            allow_qids=allow_qids,
            forbid_qids=forbid_qids,
            filter_allowlist=args.filter_allowlist,
            min_friction=args.min_friction,
            seed_cards_path=args.seed_cards,
            decoy_patterns=decoy_patterns,
            index_memory=not args.no_index_memory,
            index_dir=args.index_dir,
            gesearch_bin=args.gesearch_bin,
        )
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            ts = report["triage_stats"]
            print(
                f"Consolidated {report['ingested_trajectories']} trajectories "
                f"({ts['total_spans']} spans, {ts['friction_spans']} friction, "
                f"{ts['triage_us_per_span']:.1f} us/span) -> "
                f"{report['cards_emitted']} Episode Cards "
                f"(mean {report['mean_card_tokens']} tok, sha={report['git_sha'][:8]}) "
                f"in {args.out}"
            )
        return 0

    if args.subcommand == "recall":
        res = recall_memory(
            args.query,
            args.memory_dir,
            token_budget=args.token_budget,
            min_score=args.min_score,
            max_cards=args.max_cards,
            backend=args.backend,
            include_stale=args.include_stale,
            error_tags=args.error_tag or None,
            index_dir=args.index_dir,
            gesearch_bin=args.gesearch_bin,
        )
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            if not res["hits"]:
                print(f"hits=0 (backend={res['backend']}, min_score={res['min_score']})")
            else:
                sys.stdout.write(res["rendered"])
        return 0

    if args.subcommand == "check-stale":
        res = check_stale_cards(
            args.repo,
            args.memory_dir,
            quarantine=args.quarantine,
            include_dirty=args.include_dirty,
            write_back=args.write_back,
            gesearch_bin=args.gesearch_bin,
        )
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(
                f"check-stale ({res['head_sha'][:8]}): "
                f"fresh={res['fresh']} stale={res['stale']} "
                f"quarantined={len(res['quarantined'])}"
            )
            for c in res["cards"]:
                if c["stale_files"]:
                    print(f"  - {c['episode_id']}: {c['status']} ({', '.join(c['stale_files'])})")
        return 0

    if args.subcommand == "doctor":
        rep = run_doctor(memory_dir=args.memory_dir, gesearch_bin=args.gesearch_bin)
        if args.json:
            print(json.dumps(rep, indent=2))
        else:
            print(format_doctor_human(rep))
        return 0 if rep["ok"] else 1

    parser.error(f"Unknown subcommand: {args.subcommand}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
