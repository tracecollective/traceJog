//! Offline sleep-consolidation pipeline: ATIF v2.0 -> fast span triage -> Episode Cards -> memory index.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::env;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::schema::{
    EpisodeCard, Lifecycle, TriagedSpan, est_tokens, load_episode_cards, prefix_chars,
    render_episode_card_md, save_episode_cards, validate_no_broad_decoy_paths,
};
use crate::triage::{
    DEFAULT_DECOY_PATTERNS, TriageInput, extract_error_tags, extract_qid, extract_step_tool_call,
    find_err_tags_with_messages, find_file_paths, is_search_tool, is_test_file, triage_span_fast,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LeakageAudit {
    pub heldout_seen: usize,
    pub heldout_ingested: usize,
    pub zero_heldout_leakage: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TriageStats {
    pub total_spans: usize,
    pub friction_spans: usize,
    pub keep_rate: f64,
    pub label_counts: BTreeMap<String, usize>,
    pub triage_us_per_span: f64,
    pub total_elapsed_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConsolidationReport {
    pub total_trajectories_scanned: usize,
    pub ingested_trajectories: usize,
    pub skipped_trajectories: usize,
    pub ingested_unique_qids: usize,
    pub leakage_audit: LeakageAudit,
    pub triage_stats: TriageStats,
    pub cards_emitted: usize,
    pub mean_card_tokens: f64,
    pub git_sha: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gesearch_memory_index: Option<Value>,
}

/// Options for [`consolidate_atif_files`] and [`consolidate_to_dir`].
#[derive(Debug, Clone)]
pub struct ConsolidateOptions {
    pub allow_qids: HashSet<String>,
    pub forbid_qids: HashSet<String>,
    pub filter_allowlist: bool,
    pub min_friction: usize,
    pub git_sha: String,
    pub repo_name: String,
    pub seed_cards_path: Option<PathBuf>,
    pub decoy_patterns: Vec<String>,
}

impl Default for ConsolidateOptions {
    fn default() -> Self {
        Self {
            allow_qids: HashSet::new(),
            forbid_qids: HashSet::new(),
            filter_allowlist: false,
            min_friction: 1,
            git_sha: "unknown".to_owned(),
            repo_name: "default".to_owned(),
            seed_cards_path: None,
            decoy_patterns: DEFAULT_DECOY_PATTERNS
                .iter()
                .map(|s| (*s).to_owned())
                .collect(),
        }
    }
}

/// Locate an executable on `PATH`.
pub(crate) fn find_in_path(name: &str) -> Option<PathBuf> {
    let direct = Path::new(name);
    if direct.components().count() > 1 && direct.is_file() {
        return Some(direct.to_path_buf());
    }
    let path_var = env::var_os("PATH")?;
    #[cfg(windows)]
    let exe_name = format!("{name}.exe");
    for dir in env::split_paths(&path_var) {
        let candidate = dir.join(name);
        if candidate.is_file() {
            return Some(candidate);
        }
        #[cfg(windows)]
        {
            let exe = dir.join(&exe_name);
            if exe.is_file() {
                return Some(exe);
            }
        }
    }
    None
}

/// Locate `gesearch` (or `hysearch`) via explicit arg, `TRACEJOG_GESEARCH_BIN`, or `PATH`.
pub fn resolve_gesearch_bin(explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = explicit {
        if p.is_file() {
            return Some(p.to_path_buf());
        }
        if let Some(name) = p.to_str()
            && let Some(found) = find_in_path(name)
        {
            return Some(found);
        }
    }

    if let Ok(env_bin) = env::var("TRACEJOG_GESEARCH_BIN")
        && !env_bin.is_empty()
    {
        let p = PathBuf::from(&env_bin);
        if p.is_file() {
            return Some(p);
        }
        if let Some(found) = find_in_path(&env_bin) {
            return Some(found);
        }
    }

    for name in ["gesearch", "hysearch"] {
        if let Some(found) = find_in_path(name) {
            return Some(found);
        }
    }
    None
}

/// Return HEAD git SHA for `repo`, or `"unknown"` if unavailable.
pub fn get_git_sha(repo: Option<&Path>) -> String {
    let Some(repo) = repo else {
        return "unknown".to_owned();
    };
    if !repo.exists() {
        return "unknown".to_owned();
    }
    let output = Command::new("git")
        .arg("-C")
        .arg(repo)
        .args(["rev-parse", "HEAD"])
        .output();
    match output {
        Ok(out) if out.status.success() => {
            let sha = String::from_utf8_lossy(&out.stdout).trim().to_owned();
            if sha.is_empty() {
                "unknown".to_owned()
            } else {
                sha
            }
        }
        _ => "unknown".to_owned(),
    }
}

/// Match `[a-z]+_\d+_([a-z0-9_]+)_\d+$` against `qid`, returning the captured category.
fn infer_category(qid: &str) -> String {
    if qid.is_empty() {
        return "general".to_owned();
    }
    if let Some((head, tail)) = qid.rsplit_once('_')
        && !tail.is_empty()
        && tail.bytes().all(|b| b.is_ascii_digit())
    {
        // Search for [a-z]+_\d+_ prefix inside `head`
        let mut cursor = head;
        while !cursor.is_empty() {
            if cursor.starts_with(|c: char| c.is_ascii_lowercase()) {
                let after_alpha = cursor.trim_start_matches(|c: char| c.is_ascii_lowercase());
                if let Some(after_u1) = after_alpha.strip_prefix('_') {
                    let after_digits = after_u1.trim_start_matches(|c: char| c.is_ascii_digit());
                    if after_digits.len() < after_u1.len()
                        && let Some(cat) = after_digits.strip_prefix('_')
                        && !cat.is_empty()
                        && cat
                            .bytes()
                            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
                    {
                        return cat.to_owned();
                    }
                }
            }
            let Some(ch) = cursor.chars().next() else {
                break;
            };
            let (_, next_cursor) = cursor.split_at(ch.len_utf8());
            cursor = next_cursor;
        }
    }
    qid.to_owned()
}

fn is_tmp_path_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-' | '/')
}

fn sanitize_cmd(cmd: &str) -> String {
    let trimmed = cmd.trim();
    let mut out = String::with_capacity(trimmed.len().min(160));
    let mut rest = trimmed;

    while let Some((before, after_tmp)) = rest.split_once("/tmp/") {
        out.push_str(before);
        if after_tmp.starts_with(|c: char| is_tmp_path_char(c) && c != '/') {
            let run_len = after_tmp
                .find(|c| !is_tmp_path_char(c))
                .unwrap_or(after_tmp.len());
            let (run, _) = after_tmp.split_at(run_len);
            let trimmed_run = run.trim_end_matches('/');
            out.push_str("/tmp/<work_dir>");
            let (_, next_rest) = after_tmp.split_at(trimmed_run.len());
            rest = next_rest;
        } else {
            out.push_str("/tmp/");
            rest = after_tmp;
        }
    }
    out.push_str(rest);
    prefix_chars(&out, 160).to_owned()
}

fn round_decimals(val: f64, places: i32) -> f64 {
    let factor = 10_f64.powi(places);
    (val * factor).round() / factor
}

fn push_unique(list: &mut Vec<String>, val: &str) {
    if !val.is_empty() && !list.iter().any(|item| item == val) {
        list.push(val.to_owned());
    }
}

fn record_friction_tags(preview: &str, tags_entry: &mut Vec<String>, msgs_entry: &mut Vec<String>) {
    for (tag, msg) in find_err_tags_with_messages(preview) {
        push_unique(tags_entry, tag);
        let short_msg = prefix_chars(msg.trim(), 90);
        push_unique(msgs_entry, short_msg);
    }
    for tag in extract_error_tags(preview, true) {
        push_unique(tags_entry, &tag);
    }
}

fn record_recovery_paths(command: &str, recov_entry: &mut Vec<String>) {
    for fp in find_file_paths(command) {
        if !is_test_file(fp) {
            push_unique(recov_entry, fp);
        }
    }
}

fn enrich_seed_card(
    mut card: EpisodeCard,
    git_sha: &str,
    cat_frictions: &BTreeMap<String, Vec<TriagedSpan>>,
    cat_err_tags: &HashMap<String, Vec<String>>,
    ingested_qids: &BTreeSet<String>,
) -> EpisodeCard {
    card.git_sha = git_sha.to_owned();
    if card.source_split.is_empty() || card.source_split == "train" {
        card.source_split = "train_only".to_owned();
    }
    let matched_fr = cat_frictions
        .get(&card.category)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    if card.error_tags.is_empty() {
        let mut inferred_tags = cat_err_tags
            .get(&card.category)
            .cloned()
            .unwrap_or_default();
        for field_text in [&card.symptom, &card.avoid, &card.proof] {
            for tag in extract_error_tags(field_text, true) {
                if !inferred_tags.contains(&tag) {
                    inferred_tags.push(tag);
                }
            }
        }
        card.error_tags = inferred_tags;
    }
    let source_qids: Vec<String> = if !matched_fr.is_empty() {
        matched_fr
            .iter()
            .map(|f| f.qid.clone())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect()
    } else {
        ingested_qids.iter().take(3).cloned().collect()
    };
    card.lifecycle = Lifecycle {
        status: "FRESH".to_owned(),
        last_verified_sha: git_sha.to_owned(),
        friction_spans_observed: Some(matched_fr.len()),
        source_qids: Some(source_qids),
        stale_files: None,
        extra: BTreeMap::new(),
    };
    card.est_tokens = est_tokens(&render_episode_card_md(&card, None));
    card
}

struct CategoryCardContext<'a> {
    repo_name: &'a str,
    git_sha: &'a str,
    cat_recoveries: &'a HashMap<String, Vec<String>>,
    cat_recovery_cmds: &'a HashMap<String, Vec<String>>,
    cat_err_tags: &'a HashMap<String, Vec<String>>,
    cat_err_msgs: &'a HashMap<String, Vec<String>>,
}

fn build_category_card(
    idx: usize,
    cat: &str,
    fr_list: &[TriagedSpan],
    ctx: &CategoryCardContext<'_>,
) -> Option<EpisodeCard> {
    let decoys: Vec<String> = fr_list
        .iter()
        .filter(|f| f.label == "decoy_hit")
        .flat_map(|f| f.matched_paths.iter().cloned())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .take(4)
        .collect();
    let missing: Vec<String> = fr_list
        .iter()
        .filter(|f| f.label == "shell_error")
        .flat_map(|f| f.matched_paths.iter().cloned())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .take(4)
        .collect();
    let recov_files: Vec<String> = ctx
        .cat_recoveries
        .get(cat)
        .map(|v| v.iter().take(4).cloned().collect())
        .unwrap_or_default();
    let recov_cmds = ctx
        .cat_recovery_cmds
        .get(cat)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let err_tags: Vec<String> = ctx
        .cat_err_tags
        .get(cat)
        .map(|v| v.iter().take(4).cloned().collect())
        .unwrap_or_default();
    let err_msgs = ctx.cat_err_msgs.get(cat).map(Vec::as_slice).unwrap_or(&[]);

    if decoys.is_empty()
        && missing.is_empty()
        && recov_files.is_empty()
        && recov_cmds.is_empty()
        && err_tags.is_empty()
    {
        return None;
    }

    let symptom = if !err_tags.is_empty() {
        if let Some(first_msg) = err_msgs.first() {
            format!("{cat}: {} ({first_msg})", err_tags.join(", "))
        } else {
            format!("{cat}: {}", err_tags.join(", "))
        }
    } else {
        let labels: Vec<&str> = fr_list
            .iter()
            .map(|f| f.label.as_str())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        format!(
            "{cat}: {} friction spans ({}).",
            fr_list.len(),
            labels.join(", ")
        )
    };

    let avoid_items: Vec<&str> = decoys
        .iter()
        .chain(missing.iter())
        .take(3)
        .map(String::as_str)
        .collect();
    let avoid = if !avoid_items.is_empty() {
        avoid_items.join(", ")
    } else {
        let first_cmd = fr_list.first().map(|f| f.command.as_str()).unwrap_or("");
        let san = sanitize_cmd(first_cmd);
        format!(
            "Unconfigured/failed invocation ({})",
            prefix_chars(&san, 90)
        )
    };

    let do_action = if !recov_cmds.is_empty() && !err_tags.is_empty() {
        recov_cmds.last().cloned().unwrap_or_default()
    } else if !recov_files.is_empty() {
        let top: Vec<&str> = recov_files.iter().take(3).map(String::as_str).collect();
        format!("Use verified recovery files: {}.", top.join(", "))
    } else if let Some(last_cmd) = recov_cmds.last() {
        last_cmd.clone()
    } else {
        "Narrow search query to exact symbol names or file paths.".to_owned()
    };

    let qids: Vec<String> = fr_list
        .iter()
        .map(|f| f.qid.clone())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let proof = format!(
        "Distilled from {} friction spans across {} session(s).",
        fr_list.len(),
        qids.len()
    );

    let mut card = EpisodeCard {
        episode_id: format!("ep_{idx:02}_{cat}"),
        card_type: "scar".to_owned(),
        repo: ctx.repo_name.to_owned(),
        category: cat.to_owned(),
        source_split: "train_only".to_owned(),
        git_sha: ctx.git_sha.to_owned(),
        symptom,
        avoid,
        do_action,
        proof,
        decoy_paths: decoys,
        missing_paths: missing,
        touched_files: recov_files,
        error_tags: err_tags,
        lifecycle: Lifecycle {
            status: "FRESH".to_owned(),
            last_verified_sha: ctx.git_sha.to_owned(),
            friction_spans_observed: Some(fr_list.len()),
            source_qids: Some(qids),
            stale_files: None,
            extra: BTreeMap::new(),
        },
        est_tokens: 0,
        extra: BTreeMap::new(),
    };
    card.est_tokens = est_tokens(&render_episode_card_md(&card, None));
    Some(card)
}

/// Run sub-microsecond span triage over ATIF v2.0 traces and emit compact Episode Cards.
pub fn consolidate_atif_files(
    atif_paths: &[PathBuf],
    opts: &ConsolidateOptions,
) -> Result<(Vec<EpisodeCard>, ConsolidationReport), String> {
    let min_friction = opts.min_friction.max(1);

    let mut total_trajs = 0_usize;
    let mut ingested_trajs = 0_usize;
    let mut skipped_trajs = 0_usize;
    let mut forbid_seen = 0_usize;
    let mut total_spans = 0_usize;
    let mut friction_count = 0_usize;
    let mut label_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut ingested_qids: BTreeSet<String> = BTreeSet::new();

    let mut cat_frictions: BTreeMap<String, Vec<TriagedSpan>> = BTreeMap::new();
    let mut cat_recoveries: HashMap<String, Vec<String>> = HashMap::new();
    let mut cat_recovery_cmds: HashMap<String, Vec<String>> = HashMap::new();
    let mut cat_err_tags: HashMap<String, Vec<String>> = HashMap::new();
    let mut cat_err_msgs: HashMap<String, Vec<String>> = HashMap::new();

    let t0 = Instant::now();

    let mut raw_line = String::new();
    let mut prev_search_cmds: Vec<String> = Vec::new();
    for ap in atif_paths {
        let file = File::open(ap)
            .map_err(|err| format!("Failed to open ATIF file {}: {err}", ap.display()))?;
        let mut reader = BufReader::new(file);
        loop {
            raw_line.clear();
            let read = reader
                .read_line(&mut raw_line)
                .map_err(|err| format!("Failed to read ATIF file {}: {err}", ap.display()))?;
            if read == 0 {
                break;
            }
            let trimmed = raw_line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let traj: Value = serde_json::from_str(trimmed)
                .map_err(|err| format!("Failed to parse ATIF JSON in {}: {err}", ap.display()))?;
            total_trajs += 1;
            let qid = extract_qid(&traj);

            if !opts.forbid_qids.is_empty() && opts.forbid_qids.contains(&qid) {
                forbid_seen += 1;
                if !opts.filter_allowlist {
                    return Err(format!(
                        "LEAKAGE_DETECTED: Held-out QID {qid:?} found in {}. \
                         Refusing to consolidate held-out evaluation traces.",
                        ap.display()
                    ));
                }
                skipped_trajs += 1;
                continue;
            }

            if !opts.allow_qids.is_empty()
                && !opts.allow_qids.contains(&qid)
                && opts.filter_allowlist
            {
                skipped_trajs += 1;
                continue;
            }

            ingested_trajs += 1;
            ingested_qids.insert(qid.clone());
            let sid = traj
                .get("session_id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or(qid.as_str());
            let cat = infer_category(&qid);

            prev_search_cmds.clear();
            let mut consec_searches = 0_usize;
            let mut traj_had_friction = false;

            if let Some(steps) = traj.get("steps").and_then(Value::as_array) {
                for step in steps {
                    let Some(parsed) = extract_step_tool_call(step) else {
                        continue;
                    };
                    total_spans += 1;
                    let step_id = step.get("step_id").and_then(Value::as_i64).unwrap_or(0);
                    let tri = triage_span_fast(&TriageInput {
                        session_id: sid,
                        qid: &qid,
                        step_id,
                        command: &parsed.command,
                        tools: &parsed.tools,
                        exit_code: parsed.exit_code,
                        output_chars: parsed.output_chars,
                        preview: &parsed.preview,
                        prev_search_cmds: &prev_search_cmds,
                        consecutive_searches: consec_searches,
                        decoy_patterns: &opts.decoy_patterns,
                    });

                    *label_counts.entry(tri.label.clone()).or_insert(0) += 1;
                    if is_search_tool(&parsed.tools) {
                        prev_search_cmds.push(parsed.command.clone());
                        consec_searches += 1;
                    } else {
                        consec_searches = 0;
                    }

                    if tri.label != "none" {
                        friction_count += 1;
                        traj_had_friction = true;
                        let tags_entry = cat_err_tags.entry(cat.clone()).or_default();
                        let msgs_entry = cat_err_msgs.entry(cat.clone()).or_default();
                        record_friction_tags(&parsed.preview, tags_entry, msgs_entry);
                        cat_frictions.entry(cat.clone()).or_default().push(tri);
                    } else if traj_had_friction && parsed.exit_code == 0 {
                        let recov_entry = cat_recoveries.entry(cat.clone()).or_default();
                        record_recovery_paths(&parsed.command, recov_entry);
                        if !is_search_tool(&parsed.tools)
                            && !parsed.command.trim().is_empty()
                            && !parsed.command.contains("--help")
                        {
                            let san = sanitize_cmd(&parsed.command);
                            let cmds_entry = cat_recovery_cmds.entry(cat.clone()).or_default();
                            push_unique(cmds_entry, &san);
                        }
                    }
                }
            }
        }
    }

    let total_elapsed_secs = t0.elapsed().as_secs_f64();
    let us_per_span = (total_elapsed_secs / total_spans.max(1) as f64) * 1_000_000.0;

    let mut cards: Vec<EpisodeCard> = Vec::new();
    if let Some(seed_path) = opts.seed_cards_path.as_deref()
        && seed_path.is_file()
    {
        for card in load_episode_cards(seed_path)? {
            cards.push(enrich_seed_card(
                card,
                &opts.git_sha,
                &cat_frictions,
                &cat_err_tags,
                &ingested_qids,
            ));
        }
    } else {
        let card_ctx = CategoryCardContext {
            repo_name: &opts.repo_name,
            git_sha: &opts.git_sha,
            cat_recoveries: &cat_recoveries,
            cat_recovery_cmds: &cat_recovery_cmds,
            cat_err_tags: &cat_err_tags,
            cat_err_msgs: &cat_err_msgs,
        };
        let mut idx = 1_usize;
        for (cat, fr_list) in &cat_frictions {
            if fr_list.len() < min_friction {
                continue;
            }
            if let Some(card) = build_category_card(idx, cat, fr_list, &card_ctx) {
                cards.push(card);
                idx += 1;
            }
        }
    }

    validate_no_broad_decoy_paths(&cards)?;

    // Final fail-closed anti-leakage assertion
    if !opts.forbid_qids.is_empty() {
        if ingested_qids.iter().any(|q| opts.forbid_qids.contains(q)) {
            return Err("LEAKAGE_DETECTED in ingested_qids!".to_owned());
        }
        for card in &cards {
            if let Some(source_qids) = &card.lifecycle.source_qids
                && source_qids.iter().any(|q| opts.forbid_qids.contains(q))
            {
                return Err(format!("LEAKAGE_DETECTED in card {}!", card.episode_id));
            }
        }
    }

    let mean_tokens = if cards.is_empty() {
        0.0
    } else {
        cards.iter().map(|c| c.est_tokens).sum::<usize>() as f64 / cards.len() as f64
    };

    let report = ConsolidationReport {
        total_trajectories_scanned: total_trajs,
        ingested_trajectories: ingested_trajs,
        skipped_trajectories: skipped_trajs,
        ingested_unique_qids: ingested_qids.len(),
        leakage_audit: LeakageAudit {
            heldout_seen: forbid_seen,
            heldout_ingested: 0,
            zero_heldout_leakage: true,
        },
        triage_stats: TriageStats {
            total_spans,
            friction_spans: friction_count,
            keep_rate: round_decimals(friction_count as f64 / total_spans.max(1) as f64, 4),
            label_counts,
            triage_us_per_span: round_decimals(us_per_span, 2),
            total_elapsed_ms: round_decimals(total_elapsed_secs * 1000.0, 2),
        },
        cards_emitted: cards.len(),
        mean_card_tokens: round_decimals(mean_tokens, 1),
        git_sha: opts.git_sha.clone(),
        gesearch_memory_index: None,
    };

    Ok((cards, report))
}

/// Index rendered Episode Cards into native `gesearch --lane memory`.
pub fn index_memory_with_gesearch(
    cards_md_dir: &Path,
    index_dir: &Path,
    gesearch_bin: &Path,
) -> Result<Value, String> {
    if index_dir.exists() {
        fs::remove_dir_all(index_dir).map_err(|err| {
            format!(
                "Failed to clean index directory {}: {err}",
                index_dir.display()
            )
        })?;
    }
    fs::create_dir_all(index_dir).map_err(|err| {
        format!(
            "Failed to create index directory {}: {err}",
            index_dir.display()
        )
    })?;

    let output = Command::new(gesearch_bin)
        .arg("index")
        .arg(cards_md_dir)
        .arg("--index-dir")
        .arg(index_dir)
        .args(["--lane", "memory", "--memory-dir"])
        .arg(cards_md_dir)
        .args(["--no-sparse", "--no-dense", "--no-late", "--json"])
        .output()
        .map_err(|err| {
            format!(
                "Failed to execute gesearch binary {}: {err}",
                gesearch_bin.display()
            )
        })?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!(
            "gesearch index failed (status {}): {}",
            output.status,
            stderr.trim()
        ));
    }

    serde_json::from_slice(&output.stdout)
        .map_err(|err| format!("Failed to parse gesearch index JSON output: {err}"))
}

/// Parameters for [`consolidate_to_dir`].
pub struct ConsolidateDirOptions<'a> {
    pub repo: Option<&'a Path>,
    pub repo_name: Option<&'a str>,
    pub allow_qids: HashSet<String>,
    pub forbid_qids: HashSet<String>,
    pub filter_allowlist: bool,
    pub min_friction: usize,
    pub seed_cards_path: Option<PathBuf>,
    pub decoy_patterns: Vec<String>,
    pub index_memory: bool,
    pub index_dir: Option<PathBuf>,
    pub gesearch_bin: Option<PathBuf>,
}

/// Run full consolidation and persist JSONL, markdown cards, report, and optional memory index.
pub fn consolidate_to_dir(
    atif_paths: &[PathBuf],
    out_dir: &Path,
    dir_opts: ConsolidateDirOptions<'_>,
) -> Result<(Vec<EpisodeCard>, ConsolidationReport), String> {
    let git_sha = get_git_sha(dir_opts.repo);
    let resolved_repo_name = dir_opts
        .repo_name
        .map(str::to_owned)
        .or_else(|| {
            dir_opts
                .repo
                .and_then(|p| p.file_name())
                .and_then(|n| n.to_str())
                .map(str::to_owned)
        })
        .unwrap_or_else(|| "default".to_owned());

    let opts = ConsolidateOptions {
        allow_qids: dir_opts.allow_qids,
        forbid_qids: dir_opts.forbid_qids,
        filter_allowlist: dir_opts.filter_allowlist,
        min_friction: dir_opts.min_friction,
        git_sha,
        repo_name: resolved_repo_name,
        seed_cards_path: dir_opts.seed_cards_path,
        decoy_patterns: dir_opts.decoy_patterns,
    };

    let (cards, mut report) = consolidate_atif_files(atif_paths, &opts)?;

    fs::create_dir_all(out_dir).map_err(|err| {
        format!(
            "Failed to create output directory {}: {err}",
            out_dir.display()
        )
    })?;
    let cards_md_dir = out_dir.join("memory_cards");
    fs::create_dir_all(&cards_md_dir).map_err(|err| {
        format!(
            "Failed to create cards directory {}: {err}",
            cards_md_dir.display()
        )
    })?;

    save_episode_cards(&out_dir.join("episode_cards.jsonl"), &cards)?;

    if let Ok(entries) = fs::read_dir(&cards_md_dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.extension().and_then(|e| e.to_str()) == Some("md") {
                let _ = fs::remove_file(p);
            }
        }
    }
    let mut filename_buf = String::with_capacity(64);
    for card in &cards {
        filename_buf.clear();
        let _ = write!(&mut filename_buf, "{}.md", card.episode_id);
        let md_path = cards_md_dir.join(&filename_buf);
        let md = render_episode_card_md(card, None);
        let file = File::create(&md_path)
            .map_err(|err| format!("Failed to create {}: {err}", md_path.display()))?;
        let mut writer = BufWriter::new(file);
        writer
            .write_all(md.as_bytes())
            .map_err(|err| format!("Failed to write {}: {err}", md_path.display()))?;
        writer
            .flush()
            .map_err(|err| format!("Failed to flush {}: {err}", md_path.display()))?;
    }

    if dir_opts.index_memory && !cards.is_empty() {
        if let Some(gs_bin) = resolve_gesearch_bin(dir_opts.gesearch_bin.as_deref()) {
            let target_idx = dir_opts
                .index_dir
                .unwrap_or_else(|| out_dir.join("memory-index"));
            let idx_report = index_memory_with_gesearch(&cards_md_dir, &target_idx, &gs_bin)?;
            let manifest = idx_report.get("manifest");
            let lane_counts = manifest
                .and_then(|m| m.get("lane_counts"))
                .cloned()
                .unwrap_or_else(|| json!({}));
            let chunks = manifest
                .and_then(|m| m.get("chunks"))
                .and_then(Value::as_u64)
                .unwrap_or(0);
            report.gesearch_memory_index = Some(json!({
                "binary": gs_bin.to_string_lossy(),
                "index_dir": target_idx.to_string_lossy(),
                "lane_counts": lane_counts,
                "chunks": chunks,
            }));
        } else {
            report.gesearch_memory_index = Some(json!({
                "indexed": false,
                "reason": "gesearch not found on PATH (built-in pure-Rust BM25+ recall ready)",
            }));
        }
    }

    let report_path = out_dir.join("consolidation_report.json");
    let report_file = File::create(&report_path)
        .map_err(|err| format!("Failed to create {}: {err}", report_path.display()))?;
    let mut report_writer = BufWriter::new(report_file);
    serde_json::to_writer_pretty(&mut report_writer, &report)
        .map_err(|err| format!("Failed to serialize consolidation report: {err}"))?;
    report_writer
        .write_all(b"\n")
        .map_err(|err| format!("Failed to write {}: {err}", report_path.display()))?;
    report_writer
        .flush()
        .map_err(|err| format!("Failed to flush {}: {err}", report_path.display()))?;

    Ok((cards, report))
}
