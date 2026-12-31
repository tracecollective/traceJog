#![forbid(unsafe_code)]

//! traceJog — Offline sleep-consolidation and score-gated episodic memory for coding agents.

pub mod cli;
pub mod consolidate;
pub mod doctor;
pub mod recall;
pub mod schema;
pub mod stale;
pub mod triage;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub use consolidate::{
    ConsolidateOptions, ConsolidationReport, consolidate_atif_files, consolidate_to_dir,
    get_git_sha, resolve_gesearch_bin,
};
pub use doctor::{DoctorReport, format_doctor_human, run_doctor};
pub use recall::{BM25PlusIndex, RecallOptions, RecallResult, recall_memory, tokenize_for_bm25};
pub use schema::{
    ACTIVE_STATUSES, EpisodeCard, FORBIDDEN_BROAD_PREFIXES, Lifecycle, TriagedSpan, card_status,
    est_tokens, is_card_fresh, load_episode_cards, render_episode_card_md, save_episode_cards,
    validate_no_broad_decoy_paths,
};
pub use stale::{CheckStaleOptions, StaleReport, check_stale_cards};
pub use triage::{
    DEFAULT_DECOY_PATTERNS, SplitManifest, extract_error_tags, extract_qid, extract_step_tool_call,
    is_search_tool, load_split_manifest, triage_span_fast,
};
