//! Fast sub-microsecond local span-triage filter for ATIF v2.0 trajectories.

use std::collections::{BTreeSet, HashSet};
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use serde_json::Value;

use crate::schema::{TriagedSpan, prefix_chars};

pub const SEARCH_TOOLS: &[&str] = &[
    "rg", "grep", "egrep", "fgrep", "ag", "ack", "fd", "hsearch", "hysearch", "gesearch",
];

pub const HARD_ERR_SUBSTRS: &[&str] = &[
    "no such file or directory",
    "enoent",
    "command not found",
    "cannot access",
    "unrecognized option",
    "syntaxerror",
    "traceback (most recent call last)",
    "unexpected argument",
    "unknown flag",
    "invalid option",
    "permission denied",
    "is a directory",
];

/// Generic, repo-agnostic decoy file suffix patterns (NEVER broad directory prefixes).
pub const DEFAULT_DECOY_PATTERNS: &[&str] = &[
    ".test-helpers.ts",
    ".test-fixtures.ts",
    ".cases.ts",
    ".test-helpers.js",
    ".test-fixtures.js",
    "_test_helpers.py",
    "_fixtures.py",
];

const FILE_EXTS: &[&str] = &[
    "py", "ts", "tsx", "js", "jsx", "rs", "go", "java", "rb", "c", "cc", "cpp", "h", "hpp", "json",
    "yaml", "yml", "toml", "md", "sh",
];

const TEST_FILE_MARKERS: &[&str] = &[
    ".test.",
    ".spec.",
    ".test-helpers.",
    ".test-fixtures.",
    ".cases.",
    "__tests__/",
    "/test/",
    "/tests/",
];

const ENOENT_TRIGGERS: &[&str] = &["cannot access", "no such file or directory", "open", "stat"];

/// Parsed ATIF v2.0 tool-call step.
#[derive(Debug, Clone)]
pub struct ParsedStepToolCall {
    pub command: String,
    pub tools: Vec<String>,
    pub exit_code: i32,
    pub output_chars: usize,
    pub preview: String,
}

/// Allow/forbid QID sets loaded from a split manifest.
#[derive(Debug, Clone, Default)]
pub struct SplitManifest {
    pub allow_qids: HashSet<String>,
    pub forbid_qids: HashSet<String>,
}

/// Input parameters for [`triage_span_fast`].
pub struct TriageInput<'a> {
    pub session_id: &'a str,
    pub qid: &'a str,
    pub step_id: i64,
    pub command: &'a str,
    pub tools: &'a [String],
    pub exit_code: i32,
    pub output_chars: usize,
    pub preview: &'a str,
    pub prev_search_cmds: &'a [String],
    pub consecutive_searches: usize,
    pub decoy_patterns: &'a [String],
}

fn is_word_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

fn is_path_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '/' | '-')
}

fn is_file_prefix_boundary(c: char) -> bool {
    c.is_ascii_whitespace() || matches!(c, ':' | '\'' | '"' | '(')
}

/// Return true if any tool in `tools` is a search command.
pub fn is_search_tool(tools: &[String]) -> bool {
    tools
        .iter()
        .any(|tool| SEARCH_TOOLS.contains(&tool.as_str()))
}

/// Return true if `path` looks like a test/fixture file.
pub(crate) fn is_test_file(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    TEST_FILE_MARKERS
        .iter()
        .any(|marker| lower.contains(marker))
}

/// Extract `(ERR_*, optional message)` pairs matching `\b(ERR_[A-Z0-9_]+)\b(?::\s*([^\n|]+))?`.
pub(crate) fn find_err_tags_with_messages(text: &str) -> Vec<(&str, &str)> {
    let mut out = Vec::new();
    let mut rest = text;
    let mut prev_word = false;

    while let Some((before, after_prefix)) = rest.split_once("ERR_") {
        if let Some(last_ch) = before.chars().next_back() {
            prev_word = is_word_char(last_ch);
        }
        let tag_tail_len = after_prefix
            .find(|c: char| !(c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_'))
            .unwrap_or(after_prefix.len());
        let (_, after_tag) = after_prefix.split_at(tag_tail_len);
        let next_word = after_tag.chars().next().is_some_and(is_word_char);

        if !prev_word && tag_tail_len > 0 && !next_word {
            let tag_start = before.len();
            let (_, from_tag) = rest.split_at(tag_start);
            let (tag, _) = from_tag.split_at(4 + tag_tail_len);
            if let Some(after_colon) = after_tag.strip_prefix(':') {
                let msg_start = after_colon.trim_start_matches(|c: char| c.is_ascii_whitespace());
                let msg_len = msg_start.find(['\n', '|']).unwrap_or(msg_start.len());
                let (msg, next_rest) = msg_start.split_at(msg_len);
                out.push((tag, msg));
                rest = next_rest;
                prev_word = msg.chars().next_back().is_some_and(is_word_char);
            } else {
                out.push((tag, ""));
                rest = after_tag;
                prev_word = true;
            }
        } else {
            rest = after_prefix;
            prev_word = true;
        }
    }
    out
}

/// Extract structured `ERR_*` codes and (optionally) exception class names in order.
pub fn extract_error_tags(text: &str, include_exceptions: bool) -> Vec<String> {
    if text.is_empty() {
        return Vec::new();
    }
    let mut tags: Vec<&str> = Vec::new();
    let mut seen: HashSet<&str> = HashSet::new();

    for (tag, _) in find_err_tags_with_messages(text) {
        if seen.insert(tag) {
            tags.push(tag);
        }
    }

    if include_exceptions {
        for word in text.split(|c: char| !is_word_char(c)) {
            let is_exc = word.starts_with(|c: char| c.is_ascii_uppercase())
                && word.bytes().all(|b| b.is_ascii_alphanumeric())
                && (word.ends_with("Error")
                    || word.ends_with("Exception")
                    || word.ends_with("Fault"));
            if is_exc && seen.insert(word) {
                tags.push(word);
            }
        }
    }

    tags.into_iter().map(str::to_owned).collect()
}

/// Find file paths matching `RE_FILE_PATH`.
pub(crate) fn find_file_paths(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut rest = text;
    let mut prev_ok = true;

    while !rest.is_empty() {
        if prev_ok && rest.starts_with(is_path_char) {
            let len = rest.find(|c| !is_path_char(c)).unwrap_or(rest.len());
            let (candidate, next_rest) = rest.split_at(len);
            if let Some((stem, ext)) = candidate.rsplit_once('.')
                && !stem.is_empty()
                && FILE_EXTS.contains(&ext)
            {
                out.push(candidate);
            }
            rest = next_rest;
            prev_ok = false;
        } else {
            let Some(ch) = rest.chars().next() else {
                break;
            };
            prev_ok = is_file_prefix_boundary(ch);
            let (_, next_rest) = rest.split_at(ch.len_utf8());
            rest = next_rest;
        }
    }
    out
}

/// Find ENOENT/missing paths matching `RE_ENOENT_PATH`.
fn find_enoent_paths(text: &str) -> Vec<String> {
    let lower = text.to_ascii_lowercase();
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let mut pos = 0;

    while pos < lower.len() {
        let Some(slice) = lower.get(pos..) else {
            break;
        };
        let best = ENOENT_TRIGGERS
            .iter()
            .filter_map(|&trigger| slice.find(trigger).map(|rel| (pos + rel, trigger.len())))
            .min_by_key(|&(abs, _)| abs);
        let Some((found_pos, found_len)) = best else {
            break;
        };
        let after_pos = found_pos + found_len;
        let Some(tail) = text.get(after_pos..) else {
            break;
        };
        let trimmed = tail
            .trim_start_matches(|c: char| c.is_ascii_whitespace() || matches!(c, ':' | '\'' | '"'));
        let skipped = tail.len() - trimmed.len();
        let path_len = trimmed.find(|c| !is_path_char(c)).unwrap_or(trimmed.len());
        if path_len > 0 {
            let start = after_pos + skipped;
            let end = start + path_len;
            spans.push((start, end));
            pos = end;
        } else {
            pos = after_pos;
        }
    }

    spans
        .into_iter()
        .filter_map(|(s, e)| text.get(s..e).map(str::to_owned))
        .collect()
}

fn has_hard_err(preview: &str) -> bool {
    if preview.is_empty() {
        return false;
    }
    let head = prefix_chars(preview, 512).to_ascii_lowercase();
    HARD_ERR_SUBSTRS.iter().any(|needle| head.contains(needle))
}

fn has_empty_search_hint(preview: &str) -> bool {
    let head = prefix_chars(preview, 300).to_ascii_lowercase();
    let mut rest = head.as_str();
    let mut prev_word = false;

    while let Some((before, after_zero)) = rest.split_once('0') {
        if let Some(ch) = before.chars().next_back() {
            prev_word = is_word_char(ch);
        }
        if !prev_word && after_zero.starts_with(|c: char| c.is_ascii_whitespace()) {
            let mut cursor = after_zero.trim_start_matches(|c: char| c.is_ascii_whitespace());
            if let Some(after_ranked) = cursor.strip_prefix("ranked")
                && after_ranked.starts_with(|c: char| c.is_ascii_whitespace())
            {
                cursor = after_ranked.trim_start_matches(|c: char| c.is_ascii_whitespace());
            }
            if let Some(after_hits) = cursor.strip_prefix("hits")
                && !after_hits.chars().next().is_some_and(is_word_char)
            {
                return true;
            }
        }
        rest = after_zero;
        prev_word = true;
    }
    false
}

fn match_decoy_paths(preview: &str, decoy_patterns: &[String]) -> Vec<String> {
    if preview.is_empty() || decoy_patterns.is_empty() {
        return Vec::new();
    }
    let head = prefix_chars(preview, 2000);
    let mut hits: Vec<&str> = Vec::new();
    for path in find_file_paths(head) {
        if decoy_patterns
            .iter()
            .any(|dec| path == dec.as_str() || path.ends_with(dec.as_str()))
            && !hits.contains(&path)
        {
            hits.push(path);
        }
    }
    hits.into_iter().map(str::to_owned).collect()
}

fn extract_word_tokens_lower(text: &str, out: &mut HashSet<String>) {
    out.clear();
    let lower = text.to_ascii_lowercase();
    out.extend(
        lower
            .split(|c: char| !is_word_char(c))
            .filter(|w| {
                w.len() >= 3 && w.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
            })
            .map(str::to_owned),
    );
}

/// Sub-microsecond deterministic + structural span triage filter.
pub fn triage_span_fast(input: &TriageInput<'_>) -> TriagedSpan {
    let is_search = is_search_tool(input.tools);

    // 1. Non-zero exit on non-search command (CLI/runtime/file-read error)
    if input.exit_code != 0 && !is_search {
        let mut paths: Vec<String> = find_file_paths(input.command)
            .into_iter()
            .take(4)
            .map(str::to_owned)
            .collect();
        if paths.is_empty() {
            paths = find_enoent_paths(prefix_chars(input.preview, 400));
            paths.truncate(4);
        }
        return TriagedSpan {
            session_id: input.session_id.to_owned(),
            qid: input.qid.to_owned(),
            step_id: input.step_id,
            command: input.command.to_owned(),
            tools: input.tools.to_vec(),
            exit_code: input.exit_code,
            output_chars: input.output_chars,
            preview: prefix_chars(input.preview, 400).to_owned(),
            label: "shell_error".to_owned(),
            rule: "T0_NONSEARCH_NONZERO".to_owned(),
            confidence: 0.96,
            matched_paths: paths,
        };
    }

    // 2. Hard shell/OS error string in bounded output
    if input.output_chars < 3500 && has_hard_err(input.preview) {
        let mut paths: Vec<String> = find_file_paths(input.command)
            .into_iter()
            .take(4)
            .map(str::to_owned)
            .collect();
        if paths.is_empty() {
            paths = find_enoent_paths(prefix_chars(input.preview, 400));
            paths.truncate(4);
        }
        return TriagedSpan {
            session_id: input.session_id.to_owned(),
            qid: input.qid.to_owned(),
            step_id: input.step_id,
            command: input.command.to_owned(),
            tools: input.tools.to_vec(),
            exit_code: input.exit_code,
            output_chars: input.output_chars,
            preview: prefix_chars(input.preview, 400).to_owned(),
            label: "shell_error".to_owned(),
            rule: "T0_HARD_SHELL_ERR".to_owned(),
            confidence: 0.95,
            matched_paths: paths,
        };
    }

    // 3. Empty search result
    if is_search
        && (input.output_chars == 0
            || (input.exit_code == 1 && input.output_chars < 40)
            || has_empty_search_hint(input.preview))
    {
        let paths: Vec<String> = find_file_paths(input.command)
            .into_iter()
            .take(4)
            .map(str::to_owned)
            .collect();
        return TriagedSpan {
            session_id: input.session_id.to_owned(),
            qid: input.qid.to_owned(),
            step_id: input.step_id,
            command: input.command.to_owned(),
            tools: input.tools.to_vec(),
            exit_code: input.exit_code,
            output_chars: input.output_chars,
            preview: prefix_chars(input.preview, 400).to_owned(),
            label: "empty_search".to_owned(),
            rule: "T0_EMPTY_SEARCH".to_owned(),
            confidence: 0.92,
            matched_paths: paths,
        };
    }

    // 4. Exact decoy-file hit in search output
    if is_search {
        let mut decoys = match_decoy_paths(input.preview, input.decoy_patterns);
        if !decoys.is_empty() {
            decoys.truncate(4);
            return TriagedSpan {
                session_id: input.session_id.to_owned(),
                qid: input.qid.to_owned(),
                step_id: input.step_id,
                command: input.command.to_owned(),
                tools: input.tools.to_vec(),
                exit_code: input.exit_code,
                output_chars: input.output_chars,
                preview: prefix_chars(input.preview, 400).to_owned(),
                label: "decoy_hit".to_owned(),
                rule: "T0_EXACT_DECOY_HIT".to_owned(),
                confidence: 0.90,
                matched_paths: decoys,
            };
        }
    }

    // 5. Retry / query thrash loop
    if is_search && !input.prev_search_cmds.is_empty() {
        let mut cur_toks = HashSet::new();
        extract_word_tokens_lower(input.command, &mut cur_toks);
        let mut max_jacc = 0.0_f64;
        if !cur_toks.is_empty() {
            let mut prev_toks = HashSet::new();
            for pc in input.prev_search_cmds.iter().rev().take(4) {
                extract_word_tokens_lower(pc, &mut prev_toks);
                if !prev_toks.is_empty() {
                    let inter = cur_toks.intersection(&prev_toks).count();
                    let union = cur_toks.len() + prev_toks.len() - inter;
                    let jacc = inter as f64 / union as f64;
                    if jacc > max_jacc {
                        max_jacc = jacc;
                    }
                }
            }
        }
        if max_jacc >= 0.55 || input.consecutive_searches >= 3 {
            return TriagedSpan {
                session_id: input.session_id.to_owned(),
                qid: input.qid.to_owned(),
                step_id: input.step_id,
                command: input.command.to_owned(),
                tools: input.tools.to_vec(),
                exit_code: input.exit_code,
                output_chars: input.output_chars,
                preview: prefix_chars(input.preview, 400).to_owned(),
                label: "retry_thrash".to_owned(),
                rule: "T1_RETRY_THRASH".to_owned(),
                confidence: 0.85,
                matched_paths: Vec::new(),
            };
        }
    }

    TriagedSpan {
        session_id: input.session_id.to_owned(),
        qid: input.qid.to_owned(),
        step_id: input.step_id,
        command: input.command.to_owned(),
        tools: input.tools.to_vec(),
        exit_code: input.exit_code,
        output_chars: input.output_chars,
        preview: prefix_chars(input.preview, 200).to_owned(),
        label: "none".to_owned(),
        rule: "T0_CLEAN".to_owned(),
        confidence: 0.95,
        matched_paths: Vec::new(),
    }
}

fn value_as_nonempty_string(val: &Value) -> Option<String> {
    match val {
        Value::String(s) if !s.is_empty() => Some(s.clone()),
        Value::Number(n) => Some(n.to_string()),
        Value::Bool(b) => Some(b.to_string()),
        _ => None,
    }
}

/// Extract a stable task/question identifier from an ATIF v2.0 trajectory.
pub fn extract_qid(traj: &Value) -> String {
    if let Some(extra) = traj.get("extra").and_then(Value::as_object) {
        for key in ["qid", "task_id", "instance_id"] {
            if let Some(val) = extra.get(key).and_then(value_as_nonempty_string) {
                return val;
            }
        }
    }
    let sid = traj
        .get("session_id")
        .and_then(value_as_nonempty_string)
        .unwrap_or_default();
    if let Some((_, tail)) = sid.rsplit_once("__") {
        tail.to_owned()
    } else {
        sid
    }
}

/// Parse an ATIF v2.0 step into a [`ParsedStepToolCall`].
pub fn extract_step_tool_call(step: &Value) -> Option<ParsedStepToolCall> {
    let tc = step.get("tool_calls")?.as_array()?.first()?;
    let args = tc.get("arguments").and_then(Value::as_object);
    let extra = step.get("extra").and_then(Value::as_object);

    let command = args
        .and_then(|a| a.get("command").or_else(|| a.get("cmd")))
        .and_then(value_as_nonempty_string)
        .unwrap_or_default();

    let raw_tools = args
        .and_then(|a| a.get("tools"))
        .or_else(|| extra.and_then(|e| e.get("tools")));
    let mut tools: Vec<String> = match raw_tools {
        Some(Value::String(s)) => s
            .split(',')
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .map(str::to_owned)
            .collect(),
        Some(Value::Array(arr)) => arr.iter().filter_map(value_as_nonempty_string).collect(),
        _ => Vec::new(),
    };
    if tools.is_empty()
        && let Some(fn_name) = tc.get("function_name").and_then(value_as_nonempty_string)
    {
        tools.push(fn_name);
    }

    let exit_code = args
        .and_then(|a| a.get("exit_code"))
        .or_else(|| extra.and_then(|e| e.get("exit_code")))
        .and_then(Value::as_i64)
        .unwrap_or(0) as i32;

    let mut output_chars = args
        .and_then(|a| a.get("output_chars"))
        .or_else(|| extra.and_then(|e| e.get("output_chars")))
        .and_then(Value::as_u64)
        .unwrap_or(0) as usize;

    let preview = step
        .get("observation")
        .and_then(|o| o.get("results"))
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .and_then(|r| r.get("content"))
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();

    if output_chars == 0 && !preview.is_empty() {
        output_chars = preview.chars().count();
    }

    Some(ParsedStepToolCall {
        command,
        tools,
        exit_code,
        output_chars,
        preview,
    })
}

fn extract_string_set(obj: &serde_json::Map<String, Value>, keys: &[&str]) -> HashSet<String> {
    for &key in keys {
        if let Some(Value::Array(arr)) = obj.get(key)
            && !arr.is_empty()
        {
            return arr.iter().filter_map(value_as_nonempty_string).collect();
        }
    }
    HashSet::new()
}

/// Load train/allow and held-out/forbid QID sets from a split manifest JSON.
pub fn load_split_manifest(path: Option<&Path>) -> Result<SplitManifest, String> {
    let Some(path) = path else {
        return Ok(SplitManifest::default());
    };
    let file = File::open(path)
        .map_err(|err| format!("Failed to open split manifest {}: {err}", path.display()))?;
    let data: Value = serde_json::from_reader(BufReader::new(file))
        .map_err(|err| format!("Failed to parse split manifest {}: {err}", path.display()))?;
    let obj = data
        .as_object()
        .ok_or_else(|| format!("Split manifest {} must be a JSON object", path.display()))?;

    let allow_qids = extract_string_set(
        obj,
        &["train_qids", "allow_qids", "half_a_train_experience_qids"],
    );
    let forbid_qids = extract_string_set(
        obj,
        &["eval_qids", "forbid_qids", "half_b_heldout_eval_qids"],
    );

    let overlap: BTreeSet<&String> = allow_qids.intersection(&forbid_qids).collect();
    if !overlap.is_empty() {
        return Err(format!(
            "Split manifest overlap between train and held-out QIDs: {:?}",
            overlap.into_iter().collect::<Vec<_>>()
        ));
    }

    Ok(SplitManifest {
        allow_qids,
        forbid_qids,
    })
}
