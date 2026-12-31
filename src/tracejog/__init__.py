"""traceJog — Offline sleep-consolidation and score-gated episodic memory for coding agents."""

from __future__ import annotations

__version__ = "0.1.0"

from tracejog.consolidate import consolidate_atif_files, consolidate_to_dir
from tracejog.doctor import run_doctor
from tracejog.recall import recall_memory
from tracejog.schema import (
    FORBIDDEN_BROAD_PREFIXES,
    EpisodeCard,
    TriagedSpan,
    est_tokens,
    load_episode_cards,
    render_episode_card_md,
    save_episode_cards,
    validate_no_broad_decoy_paths,
)
from tracejog.stale import check_stale_cards
from tracejog.triage import load_split_manifest, triage_span_fast

__all__ = [
    "__version__",
    "FORBIDDEN_BROAD_PREFIXES",
    "EpisodeCard",
    "TriagedSpan",
    "est_tokens",
    "load_episode_cards",
    "save_episode_cards",
    "render_episode_card_md",
    "validate_no_broad_decoy_paths",
    "load_split_manifest",
    "triage_span_fast",
    "consolidate_atif_files",
    "consolidate_to_dir",
    "recall_memory",
    "check_stale_cards",
    "run_doctor",
]
