//! Score-gated episodic memory recall (`gesearch --lane memory` + pure-Rust BM25+ fallback).

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::consolidate::resolve_gesearch_bin;
use crate::schema::{
    EpisodeCard, card_status, est_tokens, is_card_fresh, load_episode_cards, render_episode_card_md,
};
use crate::triage::extract_error_tags;

const SUB_STOP: &[&str] = &["err", "src", "py", "ts", "js", "rs", "md", "json"];

fn is_raw_tok_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '/' | '-')
}

/// Code- and path-aware tokenizer emitting both compound tokens and sub-tokens.
pub fn tokenize_for_bm25(text: &str) -> Vec<String> {
    let lower = text.to_ascii_lowercase();
    let mut slices: Vec<&str> = Vec::new();

    for raw in lower.split(|c: char| !is_raw_tok_char(c)) {
        let tok = raw.trim_matches(|c| matches!(c, '.' | '-' | '_' | '/'));
        if tok.len() < 2 {
            continue;
        }
        slices.push(tok);

        let mut parts = tok
            .split(|c: char| !c.is_ascii_alphanumeric())
            .filter(|p| !p.is_empty());
        if let Some(first) = parts.next()
            && let Some(second) = parts.next()
        {
            if first.len() >= 2 && !SUB_STOP.contains(&first) {
                slices.push(first);
            }
            if second.len() >= 2 && !SUB_STOP.contains(&second) {
                slices.push(second);
            }
            for p in parts {
                if p.len() >= 2 && !SUB_STOP.contains(&p) {
                    slices.push(p);
                }
            }
        }
    }

    slices.into_iter().map(str::to_owned).collect()
}

/// Zero-dependency pure-Rust BM25+ ranker over Episode Cards.
///
/// Precomputes per-document term weights `((tf * (k1 + 1)) / (tf + denom_norm)) + delta`
/// at index construction time so [`BM25PlusIndex::search`] performs zero divisions in its inner loop.
#[derive(Debug, Clone)]
pub struct BM25PlusIndex {
    doc_ids: Vec<String>,
    doc_weights: Vec<HashMap<String, f64>>,
    idf_map: HashMap<String, f64>,
    n_docs: usize,
}

impl BM25PlusIndex {
    pub fn new(docs: &[(String, String)]) -> Self {
        Self::with_params(docs, 1.2, 0.75, 0.5)
    }

    pub fn with_params(docs: &[(String, String)], k1: f64, b: f64, delta: f64) -> Self {
        let mut doc_ids = Vec::with_capacity(docs.len());
        let mut raw_tfs: Vec<HashMap<String, usize>> = Vec::with_capacity(docs.len());
        let mut doc_lens = Vec::with_capacity(docs.len());
        let mut df: HashMap<String, usize> = HashMap::new();
        let mut total_len = 0_usize;

        for (doc_id, text) in docs {
            let toks = tokenize_for_bm25(text);
            let dl = toks.len();
            total_len += dl;
            let mut tf: HashMap<String, usize> = HashMap::with_capacity(dl);
            for tok in toks {
                *tf.entry(tok).or_insert(0) += 1;
            }
            for term in tf.keys() {
                *df.entry(term.clone()).or_insert(0) += 1;
            }
            doc_ids.push(doc_id.clone());
            raw_tfs.push(tf);
            doc_lens.push(dl);
        }

        let n_docs = doc_ids.len();
        let avgdl_safe = if n_docs > 0 {
            (total_len as f64 / n_docs as f64).max(1e-9)
        } else {
            1.0
        };
        let inv_avgdl = 1.0 / avgdl_safe;

        let idf_map: HashMap<String, f64> = df
            .into_iter()
            .map(|(term, d)| {
                let idf = if d == 0 {
                    0.0
                } else if n_docs == 1 {
                    0.85
                } else {
                    let n = n_docs as f64;
                    let df_f = d as f64;
                    ((n - df_f + 0.5) / (df_f + 0.5) + 1.0).ln()
                };
                (term, idf)
            })
            .collect();

        let doc_weights: Vec<HashMap<String, f64>> = raw_tfs
            .into_iter()
            .zip(doc_lens)
            .map(|(tf_map, dl)| {
                let denom_norm = k1 * (1.0 - b + b * (dl as f64 * inv_avgdl));
                tf_map
                    .into_iter()
                    .map(|(term, tf)| {
                        let tf_f = tf as f64;
                        let w = ((tf_f * (k1 + 1.0)) / (tf_f + denom_norm)) + delta;
                        (term, w)
                    })
                    .collect()
            })
            .collect();

        Self {
            doc_ids,
            doc_weights,
            idf_map,
            n_docs,
        }
    }

    pub fn search(&self, query: &str, top_k: usize) -> Vec<(String, f64)> {
        let mut q_toks = Vec::new();
        let mut seen = HashSet::new();
        for tok in tokenize_for_bm25(query) {
            if seen.insert(tok.clone()) {
                q_toks.push(tok);
            }
        }
        if q_toks.is_empty() || self.n_docs == 0 {
            return Vec::new();
        }

        let q_terms: Vec<(&str, f64)> = q_toks
            .iter()
            .filter_map(|t| self.idf_map.get(t).map(|&idf| (t.as_str(), idf)))
            .collect();
        if q_terms.is_empty() {
            return Vec::new();
        }

        let mut scored: Vec<(String, f64)> = Vec::new();
        for (doc_id, weight_map) in self.doc_ids.iter().zip(self.doc_weights.iter()) {
            let mut score = 0.0_f64;
            let mut matched = 0_usize;
            for &(term, idf) in &q_terms {
                if let Some(&w) = weight_map.get(term) {
                    matched += 1;
                    score += idf * w;
                }
            }
            if matched > 0 {
                let rounded = (score * 10_000.0).round() * 0.0001;
                scored.push((doc_id.clone(), rounded));
            }
        }

        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored.truncate(top_k);
        scored
    }
}

fn card_search_text(card: &EpisodeCard) -> String {
    let mut out = String::with_capacity(256);
    for s in [
        card.episode_id.as_str(),
        card.category.as_str(),
        card.symptom.as_str(),
        card.avoid.as_str(),
        card.do_action.as_str(),
        card.proof.as_str(),
    ] {
        if !s.is_empty() {
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str(s);
        }
    }
    for list in [&card.decoy_paths, &card.touched_files, &card.error_tags] {
        if !list.is_empty() {
            if !out.is_empty() {
                out.push('\n');
            }
            for (idx, item) in list.iter().enumerate() {
                if idx > 0 {
                    out.push(' ');
                }
                out.push_str(item);
            }
        }
    }
    out
}

fn search_gesearch(
    query: &str,
    index_dir: &Path,
    gesearch_bin: &Path,
    top_k: usize,
) -> Vec<(String, f64)> {
    let output = Command::new(gesearch_bin)
        .arg("bm25")
        .arg(query)
        .arg("--index-dir")
        .arg(index_dir)
        .args(["--lane", "memory", "-n"])
        .arg(top_k.to_string())
        .arg("--json")
        .output();

    let Ok(out) = output else {
        return Vec::new();
    };
    if !out.status.success() || out.stdout.is_empty() {
        return Vec::new();
    }
    let Ok(data) = serde_json::from_slice::<Value>(&out.stdout) else {
        return Vec::new();
    };
    let hits = data
        .get("hits")
        .or_else(|| data.get("results"))
        .and_then(Value::as_array);
    let Some(hits) = hits else {
        return Vec::new();
    };

    hits.iter()
        .filter_map(|h| {
            let rel = h
                .get("relpath")
                .or_else(|| h.get("path"))
                .and_then(Value::as_str)
                .unwrap_or_default();
            let stem = if !rel.is_empty() {
                Path::new(rel)
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or_default()
            } else {
                h.get("doc_id").and_then(Value::as_str).unwrap_or_default()
            };
            if stem.is_empty() {
                return None;
            }
            let score = h.get("score").and_then(Value::as_f64).unwrap_or(0.0);
            Some((stem.to_owned(), score))
        })
        .collect()
}

fn normalize_error_tag(tag: &str) -> String {
    let cleaned = tag.trim();
    if cleaned.len() >= 4 && cleaned[..4].eq_ignore_ascii_case("ERR_") {
        cleaned.to_ascii_uppercase()
    } else {
        cleaned.to_owned()
    }
}

fn resolve_required_error_tags(query: &str, explicit_error_tags: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for raw in explicit_error_tags {
        let tag = normalize_error_tag(raw);
        if !tag.is_empty() && seen.insert(tag.clone()) {
            out.push(tag);
        }
    }
    for tag in extract_error_tags(query, false) {
        let norm = normalize_error_tag(&tag);
        if !norm.is_empty() && seen.insert(norm.clone()) {
            out.push(norm);
        }
    }
    out
}

fn card_error_tags(card: &EpisodeCard) -> HashSet<String> {
    if !card.error_tags.is_empty() {
        return card
            .error_tags
            .iter()
            .filter(|t| !t.trim().is_empty())
            .map(|t| normalize_error_tag(t))
            .collect();
    }
    extract_error_tags(&card.symptom, true)
        .into_iter()
        .map(|t| normalize_error_tag(&t))
        .collect()
}

/// Options for [`recall_memory`].
#[derive(Debug, Clone)]
pub struct RecallOptions {
    pub token_budget: usize,
    pub min_score: f64,
    pub max_cards: usize,
    pub backend: String,
    pub include_stale: bool,
    pub error_tags: Vec<String>,
    pub index_dir: Option<PathBuf>,
    pub gesearch_bin: Option<PathBuf>,
}

impl Default for RecallOptions {
    fn default() -> Self {
        Self {
            token_budget: 300,
            min_score: 2.0,
            max_cards: 2,
            backend: "auto".to_owned(),
            include_stale: false,
            error_tags: Vec::new(),
            index_dir: None,
            gesearch_bin: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecallHit {
    pub episode_id: String,
    pub score: f64,
    pub est_tokens: usize,
    pub status: String,
    pub rendered: String,
    pub card: EpisodeCard,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecallResult {
    pub query: String,
    pub backend: String,
    pub min_score: f64,
    pub token_budget: usize,
    pub error_tags: Vec<String>,
    pub hits: Vec<RecallHit>,
    pub total_tokens: usize,
    pub rendered: String,
    pub elapsed_ms: f64,
}

fn dir_has_entries(dir: &Path) -> bool {
    dir.is_dir()
        && fs::read_dir(dir)
            .ok()
            .and_then(|mut it| it.next())
            .is_some()
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

fn build_recall_hit(eid: String, score: f64, card: &EpisodeCard, index_num: usize) -> RecallHit {
    let md_full = render_episode_card_md(card, Some(index_num));
    let md = md_full.trim_end_matches('\n').to_owned();
    let toks = est_tokens(&md);
    RecallHit {
        episode_id: eid,
        score: (score * 10_000.0).round() / 10_000.0,
        est_tokens: toks,
        status: card_status(card).to_owned(),
        rendered: md,
        card: card.clone(),
    }
}

/// Retrieve score-gated, budget-packed Episode Cards from `memory_dir`.
pub fn recall_memory(
    query: &str,
    memory_dir: &Path,
    opts: &RecallOptions,
) -> Result<RecallResult, String> {
    let t0 = Instant::now();
    let required_error_tags = resolve_required_error_tags(query, &opts.error_tags);
    let required_tag_set: HashSet<&str> = required_error_tags.iter().map(String::as_str).collect();

    let cards_path = memory_dir.join("episode_cards.jsonl");
    let all_cards = load_episode_cards(&cards_path)?;
    let mut eligible: HashMap<String, EpisodeCard> = HashMap::new();
    let mut eligible_order: Vec<String> = Vec::new();
    for card in all_cards {
        if opts.include_stale || is_card_fresh(&card) {
            let eid = card.episode_id.clone();
            if !eligible.contains_key(&eid) {
                eligible_order.push(eid.clone());
            }
            eligible.insert(eid, card);
        }
    }

    let mut search_query = query.trim().to_owned();
    if !opts.error_tags.is_empty() {
        let mut extra_tags: Vec<&str> = Vec::new();
        for tag in &required_error_tags {
            if !search_query.contains(tag.as_str()) {
                extra_tags.push(tag.as_str());
            }
        }
        if !extra_tags.is_empty() {
            if !search_query.is_empty() {
                search_query.push(' ');
            }
            search_query.push_str(&extra_tags.join(" "));
        }
    }

    if search_query.is_empty() || eligible.is_empty() {
        let backend_label = if eligible.is_empty() {
            "none".to_owned()
        } else {
            opts.backend.clone()
        };
        return Ok(RecallResult {
            query: query.to_owned(),
            backend: backend_label,
            min_score: opts.min_score,
            token_budget: opts.token_budget,
            error_tags: required_error_tags,
            hits: Vec::new(),
            total_tokens: 0,
            rendered: String::new(),
            elapsed_ms: round3(t0.elapsed().as_secs_f64() * 1000.0),
        });
    }

    let resolved_idx = opts
        .index_dir
        .clone()
        .unwrap_or_else(|| memory_dir.join("memory-index"));
    let gs_bin = resolve_gesearch_bin(opts.gesearch_bin.as_deref());
    let has_gs_index = gs_bin.is_some() && dir_has_entries(&resolved_idx);

    let search_top_k = if !required_tag_set.is_empty() {
        eligible.len().max(10)
    } else {
        (opts.max_cards.saturating_mul(2)).max(4)
    };

    let (used_backend, raw_hits): (&str, Vec<(String, f64)>) = match opts.backend.as_str() {
        "gesearch" => {
            let Some(bin) = gs_bin.as_deref().filter(|_| has_gs_index) else {
                return Err(format!(
                    "gesearch backend requested but binary or memory index is unavailable \
                     (binary={gs_bin:?}, index_dir={}).",
                    resolved_idx.display()
                ));
            };
            (
                "gesearch",
                search_gesearch(&search_query, &resolved_idx, bin, search_top_k),
            )
        }
        "bm25" => {
            let docs: Vec<(String, String)> = eligible_order
                .iter()
                .filter_map(|eid| {
                    eligible
                        .get(eid)
                        .map(|c| (eid.clone(), card_search_text(c)))
                })
                .collect();
            let bm25 = BM25PlusIndex::new(&docs);
            ("bm25", bm25.search(&search_query, search_top_k))
        }
        "auto" => {
            if let Some(bin) = gs_bin.as_deref().filter(|_| has_gs_index) {
                (
                    "gesearch",
                    search_gesearch(&search_query, &resolved_idx, bin, search_top_k),
                )
            } else {
                let docs: Vec<(String, String)> = eligible_order
                    .iter()
                    .filter_map(|eid| {
                        eligible
                            .get(eid)
                            .map(|c| (eid.clone(), card_search_text(c)))
                    })
                    .collect();
                let bm25 = BM25PlusIndex::new(&docs);
                ("bm25", bm25.search(&search_query, search_top_k))
            }
        }
        other => {
            return Err(format!(
                "Unsupported backend {other:?}; expected 'auto', 'gesearch', or 'bm25'."
            ));
        }
    };

    let mut packed: Vec<RecallHit> = Vec::new();
    let mut rendered_out = String::new();
    let mut used_tokens = 0_usize;
    let mut seen_ids: HashSet<String> = HashSet::new();

    for (eid, score) in raw_hits {
        if score < opts.min_score || seen_ids.contains(&eid) {
            continue;
        }
        let Some(card) = eligible.get(&eid) else {
            continue;
        };
        if !required_tag_set.is_empty() {
            let ctags = card_error_tags(card);
            if !ctags.iter().any(|t| required_tag_set.contains(t.as_str())) {
                continue;
            }
        }
        let hit = build_recall_hit(eid.clone(), score, card, packed.len() + 1);
        if used_tokens + hit.est_tokens > opts.token_budget {
            continue;
        }
        seen_ids.insert(eid);
        used_tokens += hit.est_tokens;
        rendered_out.push_str(&hit.rendered);
        rendered_out.push('\n');
        packed.push(hit);
        if packed.len() >= opts.max_cards {
            break;
        }
    }

    Ok(RecallResult {
        query: query.to_owned(),
        backend: used_backend.to_owned(),
        min_score: opts.min_score,
        token_budget: opts.token_budget,
        error_tags: required_error_tags,
        hits: packed,
        total_tokens: used_tokens,
        rendered: rendered_out,
        elapsed_ms: round3(t0.elapsed().as_secs_f64() * 1000.0),
    })
}
