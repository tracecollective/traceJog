//! Command-line interface for `tracejog`.

use std::io::Write;
use std::path::PathBuf;

use clap::{Args, Parser, Subcommand, ValueEnum};

use crate::consolidate::{ConsolidateDirOptions, consolidate_to_dir};
use crate::doctor::{format_doctor_human, run_doctor};
use crate::recall::{RecallOptions, recall_memory};
use crate::schema::prefix_chars;
use crate::stale::{CheckStaleOptions, check_stale_cards};
use crate::triage::{DEFAULT_DECOY_PATTERNS, load_split_manifest};

#[derive(Debug, Parser)]
#[command(
    name = "tracejog",
    version,
    about = "traceJog: Offline sleep-consolidation and score-gated episodic memory for coding agents."
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Debug, Subcommand)]
pub enum Commands {
    /// Distill ATIF v2.0 traces into compact ~90-token Episode Cards.
    Consolidate(Box<ConsolidateArgs>),
    /// Score-gated recall of <=300-token Episode Cards (gesearch or pure-Rust BM25+).
    Recall(Box<RecallArgs>),
    /// Check Episode Cards against `git diff <card.git_sha>..HEAD` and optionally quarantine.
    #[command(name = "check-stale")]
    CheckStale(Box<CheckStaleArgs>),
    /// Check runtime, git, optional companion tools (trace-collector, gesearch), and memory-index health.
    Doctor(Box<DoctorArgs>),
}

#[derive(Debug, Args)]
pub struct ConsolidateArgs {
    /// Input ATIF v2.0 .atif.jsonl file(s).
    #[arg(required = true)]
    pub atif: Vec<PathBuf>,

    /// Output memory directory for episode_cards.jsonl, memory_cards/, and report.
    #[arg(long, short = 'o')]
    pub out: PathBuf,

    /// Target git repository (for git_sha stamping).
    #[arg(long)]
    pub repo: Option<PathBuf>,

    /// Repository label stored in Episode Cards (defaults to --repo basename).
    #[arg(long)]
    pub repo_name: Option<String>,

    /// Minimum friction spans per category required to emit a card (default: 1).
    #[arg(long, default_value_t = 1)]
    pub min_friction: usize,

    /// Optional split_manifest.json enforcing zero held-out evaluation leakage.
    #[arg(long)]
    pub split_manifest: Option<PathBuf>,

    /// Skip non-allowlisted / held-out traces instead of raising on leakage.
    #[arg(long)]
    pub filter_allowlist: bool,

    /// Optional seed Episode Cards JSONL to enrich with triage stats and git_sha.
    #[arg(long)]
    pub seed_cards: Option<PathBuf>,

    /// Additional exact decoy file path or suffix to flag during triage (repeatable).
    #[arg(long = "decoy-pattern")]
    pub decoy_patterns: Vec<String>,

    /// Skip indexing emitted Episode Cards into gesearch --lane memory.
    #[arg(long)]
    pub no_index_memory: bool,

    /// Custom directory for gesearch memory index (default: <out>/memory-index).
    #[arg(long)]
    pub index_dir: Option<PathBuf>,

    /// Explicit path to gesearch / hysearch binary (default: auto-discover on PATH).
    #[arg(long)]
    pub gesearch_bin: Option<PathBuf>,

    /// Emit machine-readable JSON report to stdout.
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum BackendChoice {
    Auto,
    Gesearch,
    Bm25,
}

impl BackendChoice {
    fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Gesearch => "gesearch",
            Self::Bm25 => "bm25",
        }
    }
}

#[derive(Debug, Args)]
pub struct RecallArgs {
    /// Search query, error signature, or task intent.
    pub query: String,

    /// Directory containing episode_cards.jsonl (and optional memory-index/).
    #[arg(long, short = 'm')]
    pub memory_dir: PathBuf,

    /// Maximum rendered tokens to return (default: 300).
    #[arg(long, default_value_t = 300)]
    pub token_budget: usize,

    /// Minimum BM25+ relevance score gate; below this returns 0 hits (default: 2.0).
    #[arg(long, default_value_t = 2.0)]
    pub min_score: f64,

    /// Maximum number of Episode Cards to return (default: 2).
    #[arg(long, default_value_t = 2)]
    pub max_cards: usize,

    /// Retrieval backend: auto (gesearch if indexed, else BM25+), gesearch, or bm25.
    #[arg(long, value_enum, default_value_t = BackendChoice::Auto)]
    pub backend: BackendChoice,

    /// Include STALE_UNVERIFIED / QUARANTINED cards (default: fresh only).
    #[arg(long)]
    pub include_stale: bool,

    /// Enforce exact error_tag compatibility (e.g. ERR_TZ_DRIFT, ValueError; repeatable).
    #[arg(long = "error-tag")]
    pub error_tags: Vec<String>,

    /// Custom gesearch memory-index directory (default: <memory-dir>/memory-index).
    #[arg(long)]
    pub index_dir: Option<PathBuf>,

    /// Explicit path to gesearch / hysearch binary.
    #[arg(long)]
    pub gesearch_bin: Option<PathBuf>,

    /// Emit machine-readable JSON response.
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Args)]
pub struct CheckStaleArgs {
    /// Path to target git repository.
    pub repo: PathBuf,

    /// Directory containing episode_cards.jsonl and memory_cards/.
    #[arg(long, short = 'm')]
    pub memory_dir: PathBuf,

    /// Mark stale cards QUARANTINED, move their .md files to quarantine/, and update JSONL.
    #[arg(long)]
    pub quarantine: bool,

    /// Also treat uncommitted working-tree edits as staleness triggers.
    #[arg(long)]
    pub include_dirty: bool,

    /// Write STALE_UNVERIFIED statuses back to episode_cards.jsonl without quarantining.
    #[arg(long)]
    pub write_back: bool,

    /// Explicit path to gesearch / hysearch binary (for re-indexing after quarantine).
    #[arg(long)]
    pub gesearch_bin: Option<PathBuf>,

    /// Emit machine-readable JSON response.
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Args)]
pub struct DoctorArgs {
    /// Optional memory directory to inspect.
    #[arg(long, short = 'm')]
    pub memory_dir: Option<PathBuf>,

    /// Explicit path to gesearch / hysearch binary.
    #[arg(long)]
    pub gesearch_bin: Option<PathBuf>,

    /// Emit machine-readable JSON report.
    #[arg(long)]
    pub json: bool,
}

/// Execute a parsed CLI command, writing output to `out`, returning process exit code.
pub fn run_cli<W: Write>(cli: Cli, mut out: W) -> Result<i32, String> {
    match cli.command {
        Commands::Consolidate(args) => {
            let manifest = load_split_manifest(args.split_manifest.as_deref())?;
            let mut decoy_patterns: Vec<String> = DEFAULT_DECOY_PATTERNS
                .iter()
                .map(|s| (*s).to_owned())
                .collect();
            decoy_patterns.extend(args.decoy_patterns);

            let (_, report) = consolidate_to_dir(
                &args.atif,
                &args.out,
                ConsolidateDirOptions {
                    repo: args.repo.as_deref(),
                    repo_name: args.repo_name.as_deref(),
                    allow_qids: manifest.allow_qids,
                    forbid_qids: manifest.forbid_qids,
                    filter_allowlist: args.filter_allowlist,
                    min_friction: args.min_friction,
                    seed_cards_path: args.seed_cards,
                    decoy_patterns,
                    index_memory: !args.no_index_memory,
                    index_dir: args.index_dir,
                    gesearch_bin: args.gesearch_bin,
                },
            )?;

            if args.json {
                let json_str = serde_json::to_string_pretty(&report)
                    .map_err(|err| format!("Failed to serialize report: {err}"))?;
                writeln!(out, "{json_str}").map_err(|err| err.to_string())?;
            } else {
                let ts = &report.triage_stats;
                writeln!(
                    out,
                    "Consolidated {} trajectories ({} spans, {} friction, {:.1} us/span) -> {} Episode Cards (mean {} tok, sha={}) in {}",
                    report.ingested_trajectories,
                    ts.total_spans,
                    ts.friction_spans,
                    ts.triage_us_per_span,
                    report.cards_emitted,
                    report.mean_card_tokens,
                    prefix_chars(&report.git_sha, 8),
                    args.out.display()
                )
                .map_err(|err| err.to_string())?;
            }
            Ok(0)
        }
        Commands::Recall(args) => {
            let res = recall_memory(
                &args.query,
                &args.memory_dir,
                &RecallOptions {
                    token_budget: args.token_budget,
                    min_score: args.min_score,
                    max_cards: args.max_cards,
                    backend: args.backend.as_str().to_owned(),
                    include_stale: args.include_stale,
                    error_tags: args.error_tags,
                    index_dir: args.index_dir,
                    gesearch_bin: args.gesearch_bin,
                },
            )?;

            if args.json {
                let json_str = serde_json::to_string_pretty(&res)
                    .map_err(|err| format!("Failed to serialize recall result: {err}"))?;
                writeln!(out, "{json_str}").map_err(|err| err.to_string())?;
            } else if res.hits.is_empty() {
                writeln!(
                    out,
                    "hits=0 (backend={}, min_score={})",
                    res.backend, res.min_score
                )
                .map_err(|err| err.to_string())?;
            } else {
                write!(out, "{}", res.rendered).map_err(|err| err.to_string())?;
            }
            Ok(0)
        }
        Commands::CheckStale(args) => {
            let res = check_stale_cards(
                &args.repo,
                &args.memory_dir,
                &CheckStaleOptions {
                    quarantine: args.quarantine,
                    include_dirty: args.include_dirty,
                    write_back: args.write_back,
                    gesearch_bin: args.gesearch_bin,
                },
            )?;

            if args.json {
                let json_str = serde_json::to_string_pretty(&res)
                    .map_err(|err| format!("Failed to serialize stale report: {err}"))?;
                writeln!(out, "{json_str}").map_err(|err| err.to_string())?;
            } else {
                writeln!(
                    out,
                    "check-stale ({}): fresh={} stale={} quarantined={}",
                    prefix_chars(&res.head_sha, 8),
                    res.fresh,
                    res.stale,
                    res.quarantined.len()
                )
                .map_err(|err| err.to_string())?;
                for c in &res.cards {
                    if !c.stale_files.is_empty() {
                        writeln!(
                            out,
                            "  - {}: {} ({})",
                            c.episode_id,
                            c.status,
                            c.stale_files.join(", ")
                        )
                        .map_err(|err| err.to_string())?;
                    }
                }
            }
            Ok(0)
        }
        Commands::Doctor(args) => {
            let rep = run_doctor(args.memory_dir.as_deref(), args.gesearch_bin.as_deref());
            if args.json {
                let json_str = serde_json::to_string_pretty(&rep)
                    .map_err(|err| format!("Failed to serialize doctor report: {err}"))?;
                writeln!(out, "{json_str}").map_err(|err| err.to_string())?;
            } else {
                writeln!(out, "{}", format_doctor_human(&rep)).map_err(|err| err.to_string())?;
            }
            Ok(if rep.ok { 0 } else { 1 })
        }
    }
}
