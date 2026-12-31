//! Episode Card schema, rendering, validation, and JSONL persistence.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Broad directory prefixes explicitly forbidden as decoy triggers (prevents over-blocking).
pub const FORBIDDEN_BROAD_PREFIXES: &[&str] = &[
    "src/",
    "lib/",
    "pkg/",
    "app/",
    "packages/",
    "extensions/",
    "crates/",
    "tests/",
    "docs/",
];

pub const ACTIVE_STATUSES: &[&str] = &["FRESH", "active"];

/// Result of sub-microsecond deterministic/structural span triage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TriagedSpan {
    pub session_id: String,
    pub qid: String,
    pub step_id: i64,
    pub command: String,
    pub tools: Vec<String>,
    pub exit_code: i32,
    pub output_chars: usize,
    pub preview: String,
    pub label: String,
    pub rule: String,
    pub confidence: f64,
    #[serde(default)]
    pub matched_paths: Vec<String>,
}

fn default_card_type() -> String {
    "scar".to_owned()
}

fn default_repo() -> String {
    "default".to_owned()
}

fn default_category() -> String {
    "general".to_owned()
}

fn default_source_split() -> String {
    "train".to_owned()
}

fn default_unknown() -> String {
    "unknown".to_owned()
}

fn default_status() -> String {
    "FRESH".to_owned()
}

/// Lifecycle metadata anchored to a card's verified git commit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Lifecycle {
    #[serde(default = "default_status")]
    pub status: String,
    #[serde(default = "default_unknown")]
    pub last_verified_sha: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub friction_spans_observed: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_qids: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stale_files: Option<Vec<String>>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

impl Default for Lifecycle {
    fn default() -> Self {
        Self {
            status: default_status(),
            last_verified_sha: default_unknown(),
            friction_spans_observed: None,
            source_qids: None,
            stale_files: None,
            extra: BTreeMap::new(),
        }
    }
}

/// Compact ~90-token `SYMPTOM / AVOID / DO / PROOF` episodic memory card.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EpisodeCard {
    pub episode_id: String,
    #[serde(default = "default_card_type")]
    pub card_type: String,
    #[serde(default = "default_repo")]
    pub repo: String,
    #[serde(default = "default_category")]
    pub category: String,
    #[serde(default = "default_source_split")]
    pub source_split: String,
    #[serde(default = "default_unknown")]
    pub git_sha: String,
    #[serde(default)]
    pub symptom: String,
    #[serde(default)]
    pub avoid: String,
    #[serde(rename = "do", default)]
    pub do_action: String,
    #[serde(default)]
    pub proof: String,
    #[serde(default)]
    pub decoy_paths: Vec<String>,
    #[serde(default)]
    pub missing_paths: Vec<String>,
    #[serde(default)]
    pub touched_files: Vec<String>,
    #[serde(default)]
    pub error_tags: Vec<String>,
    #[serde(default)]
    pub lifecycle: Lifecycle,
    #[serde(default)]
    pub est_tokens: usize,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

impl EpisodeCard {
    /// Ensure `est_tokens` is populated from the rendered markdown card.
    pub fn ensure_est_tokens(&mut self) {
        if self.est_tokens == 0 {
            self.est_tokens = est_tokens(&render_episode_card_md(self, None));
        }
    }
}

/// Fast ~4-chars/token estimator for strict token-budget packing.
pub fn est_tokens(text: &str) -> usize {
    let chars = text.chars().count();
    chars.saturating_add(3).saturating_div(4).max(1)
}

pub fn card_status(card: &EpisodeCard) -> &str {
    if card.lifecycle.status.is_empty() {
        "FRESH"
    } else {
        card.lifecycle.status.as_str()
    }
}

pub fn is_card_fresh(card: &EpisodeCard) -> bool {
    let status = card_status(card);
    ACTIVE_STATUSES.contains(&status)
}

/// Slice up to `max_chars` Unicode scalar values from the start of `s`.
pub(crate) fn prefix_chars(s: &str, max_chars: usize) -> &str {
    match s.char_indices().nth(max_chars) {
        Some((idx, _)) => &s[..idx],
        None => s,
    }
}

/// Render a compact ~90-token `SYMPTOM / AVOID / DO / PROOF` card.
pub fn render_episode_card_md(card: &EpisodeCard, index_num: Option<usize>) -> String {
    let eid = card.episode_id.as_str();
    let ctype_src = if card.card_type.is_empty() {
        "scar"
    } else {
        card.card_type.as_str()
    };
    let sha_src = if card.git_sha.is_empty() {
        "unknown"
    } else {
        card.git_sha.as_str()
    };
    let sha = prefix_chars(sha_src, 8);
    let status = card_status(card);

    let mut out = String::with_capacity(256);
    out.push_str("--- ");
    if let Some(num) = index_num {
        use std::fmt::Write as _;
        let _ = write!(out, "[M{num}] ");
    }
    for ch in ctype_src.chars() {
        for upper in ch.to_uppercase() {
            out.push(upper);
        }
    }
    out.push(' ');
    out.push_str(eid);
    out.push_str(" [verified@");
    out.push_str(sha);
    out.push_str(" | ");
    out.push_str(status);
    out.push_str("] ---\nSYMPTOM: ");
    out.push_str(&card.symptom);
    out.push_str("\nAVOID:   ");
    out.push_str(&card.avoid);
    out.push_str("\nDO:      ");
    out.push_str(&card.do_action);
    out.push_str("\nPROOF:   ");
    out.push_str(&card.proof);
    if !card.decoy_paths.is_empty() {
        out.push_str("\nDECOYS:  ");
        for (idx, dp) in card.decoy_paths.iter().enumerate() {
            if idx > 0 {
                out.push_str(", ");
            }
            out.push_str(dp);
        }
    }
    out.push('\n');
    out
}

/// Fail-closed guard: `decoy_paths` must NEVER contain broad directory prefixes.
pub fn validate_no_broad_decoy_paths(cards: &[EpisodeCard]) -> Result<(), String> {
    for card in cards {
        let eid = if card.episode_id.is_empty() {
            "<unknown>"
        } else {
            card.episode_id.as_str()
        };
        for dp in &card.decoy_paths {
            let norm = dp.trim();
            if norm.is_empty() {
                continue;
            }
            let slash_count = norm.bytes().filter(|&b| b == b'/').count();
            if FORBIDDEN_BROAD_PREFIXES.contains(&norm) || (norm.ends_with('/') && slash_count <= 2)
            {
                return Err(format!(
                    "Broad module prefix forbidden in decoy_paths for {eid}: {dp:?}. \
                     Use exact file paths or specific file suffixes instead."
                ));
            }
        }
    }
    Ok(())
}

/// Load Episode Cards from a JSONL file using buffered streaming I/O.
pub fn load_episode_cards(path: &Path) -> Result<Vec<EpisodeCard>, String> {
    if !path.is_file() {
        return Ok(Vec::new());
    }
    let file = File::open(path)
        .map_err(|err| format!("Failed to open episode cards {}: {err}", path.display()))?;
    let mut reader = BufReader::new(file);
    let mut cards = Vec::new();
    let mut line = String::new();
    loop {
        line.clear();
        let read = reader
            .read_line(&mut line)
            .map_err(|err| format!("Failed to read episode cards {}: {err}", path.display()))?;
        if read == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let card: EpisodeCard = serde_json::from_str(trimmed)
            .map_err(|err| format!("Failed to parse episode card in {}: {err}", path.display()))?;
        cards.push(card);
    }
    Ok(cards)
}

/// Write Episode Cards to a JSONL file using buffered streaming I/O.
pub fn save_episode_cards(path: &Path, cards: &[EpisodeCard]) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|err| format!("Failed to create directory {}: {err}", parent.display()))?;
    }
    let file = File::create(path)
        .map_err(|err| format!("Failed to create episode cards {}: {err}", path.display()))?;
    let mut writer = BufWriter::new(file);
    for card in cards {
        serde_json::to_writer(&mut writer, card)
            .map_err(|err| format!("Failed to serialize episode card: {err}"))?;
        writer
            .write_all(b"\n")
            .map_err(|err| format!("Failed to write episode cards {}: {err}", path.display()))?;
    }
    writer
        .flush()
        .map_err(|err| format!("Failed to flush episode cards {}: {err}", path.display()))?;
    Ok(())
}
