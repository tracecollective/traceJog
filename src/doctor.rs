//! Environment, companion-tool, and memory-index health diagnostics (`tracejog doctor`).

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::process::Command;

use serde::{Deserialize, Serialize};

use crate::VERSION;
use crate::consolidate::{find_in_path, resolve_gesearch_bin};
use crate::schema::{card_status, load_episode_cards};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeCheck {
    pub ok: bool,
    pub kind: String,
    pub version: String,
    pub os: String,
    pub arch: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCheck {
    pub ok: bool,
    pub path: Option<String>,
    pub version: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GesearchCheck {
    pub ok: bool,
    pub path: Option<String>,
    pub version: Option<String>,
    pub fallback: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryCheck {
    pub checked: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_dir: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exists: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cards_jsonl_exists: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_cards: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status_counts: Option<BTreeMap<String, usize>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rendered_md_cards: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quarantined_md_cards: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gesearch_index_present: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub healthy: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DoctorChecks {
    pub runtime: RuntimeCheck,
    pub git: ToolCheck,
    pub gesearch: GesearchCheck,
    pub trace_collector: ToolCheck,
    pub memory: MemoryCheck,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DoctorReport {
    pub ok: bool,
    pub checks: DoctorChecks,
}

fn probe_version(binary: &Path, args: &[&str]) -> Option<String> {
    let output = Command::new(binary).args(args).output().ok()?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let text = if !stdout.trim().is_empty() {
        stdout.trim()
    } else {
        stderr.trim()
    };
    text.lines().next().map(str::to_owned)
}

fn count_md_files(dir: &Path) -> usize {
    if !dir.is_dir() {
        return 0;
    }
    fs::read_dir(dir)
        .ok()
        .map(|entries| {
            entries
                .flatten()
                .filter(|e| e.path().extension().and_then(|x| x.to_str()) == Some("md"))
                .count()
        })
        .unwrap_or(0)
}

fn check_memory_dir(memory_dir: Option<&Path>) -> MemoryCheck {
    let Some(memory_dir) = memory_dir else {
        return MemoryCheck {
            checked: false,
            memory_dir: None,
            exists: None,
            cards_jsonl_exists: None,
            total_cards: None,
            status_counts: None,
            rendered_md_cards: None,
            quarantined_md_cards: None,
            gesearch_index_present: None,
            healthy: None,
        };
    };

    let cards_path = memory_dir.join("episode_cards.jsonl");
    let cards_md_dir = memory_dir.join("memory_cards");
    let quarantine_dir = memory_dir.join("quarantine");
    let mem_idx = memory_dir.join("memory-index");

    let exists = memory_dir.is_dir();
    let cards_jsonl_exists = cards_path.is_file();
    let cards = if cards_jsonl_exists {
        load_episode_cards(&cards_path).unwrap_or_default()
    } else {
        Vec::new()
    };

    let status_counts: BTreeMap<String, usize> =
        cards.iter().fold(BTreeMap::new(), |mut acc, card| {
            let status = card_status(card);
            if let Some(count) = acc.get_mut(status) {
                *count += 1;
            } else {
                acc.insert(status.to_owned(), 1);
            }
            acc
        });

    let md_files = count_md_files(&cards_md_dir);
    let quarantined_files = count_md_files(&quarantine_dir);
    let has_index = mem_idx.is_dir()
        && fs::read_dir(&mem_idx)
            .ok()
            .and_then(|mut it| it.next())
            .is_some();

    MemoryCheck {
        checked: true,
        memory_dir: Some(memory_dir.to_string_lossy().into_owned()),
        exists: Some(exists),
        cards_jsonl_exists: Some(cards_jsonl_exists),
        total_cards: Some(cards.len()),
        status_counts: Some(status_counts),
        rendered_md_cards: Some(md_files),
        quarantined_md_cards: Some(quarantined_files),
        gesearch_index_present: Some(has_index),
        healthy: Some(exists && cards_jsonl_exists),
    }
}

/// Inspect runtime, `git`, optional `trace-collector` and `gesearch`, and memory-index health.
pub fn run_doctor(memory_dir: Option<&Path>, gesearch_bin: Option<&Path>) -> DoctorReport {
    let git_bin = find_in_path("git");
    let gs_bin = resolve_gesearch_bin(gesearch_bin);
    let tc_bin = find_in_path("trace-collector");

    let runtime = RuntimeCheck {
        ok: true,
        kind: "native-rust".to_owned(),
        version: VERSION.to_owned(),
        os: std::env::consts::OS.to_owned(),
        arch: std::env::consts::ARCH.to_owned(),
    };

    let git = ToolCheck {
        ok: git_bin.is_some(),
        version: git_bin
            .as_deref()
            .and_then(|p| probe_version(p, &["--version"])),
        path: git_bin.map(|p| p.to_string_lossy().into_owned()),
    };

    let gesearch = GesearchCheck {
        ok: gs_bin.is_some(),
        version: gs_bin
            .as_deref()
            .and_then(|p| probe_version(p, &["--version"])),
        path: gs_bin.map(|p| p.to_string_lossy().into_owned()),
        fallback: "pure-rust-bm25+".to_owned(),
    };

    let trace_collector = ToolCheck {
        ok: tc_bin.is_some(),
        version: tc_bin
            .as_deref()
            .and_then(|p| probe_version(p, &["--version"])),
        path: tc_bin.map(|p| p.to_string_lossy().into_owned()),
    };

    let memory = check_memory_dir(memory_dir);

    let overall_ok = runtime.ok && git.ok && (!memory.checked || memory.healthy.unwrap_or(false));

    DoctorReport {
        ok: overall_ok,
        checks: DoctorChecks {
            runtime,
            git,
            gesearch,
            trace_collector,
            memory,
        },
    }
}

pub fn format_doctor_human(report: &DoctorReport) -> String {
    let c = &report.checks;
    let mut lines = vec![
        format!(
            "traceJog doctor: {}",
            if report.ok { "OK" } else { "DEGRADED" }
        ),
        format!(
            "  runtime:         {} {} ({}/{}) [ok]",
            c.runtime.kind, c.runtime.version, c.runtime.os, c.runtime.arch
        ),
        format!(
            "  git:             {} [{}]",
            c.git.path.as_deref().unwrap_or("not found"),
            if c.git.ok { "ok" } else { "MISSING" }
        ),
        format!(
            "  gesearch:        {} [{}]",
            c.gesearch
                .path
                .as_deref()
                .unwrap_or("not found (using built-in BM25+ fallback)"),
            if c.gesearch.ok { "ok" } else { "fallback" }
        ),
        format!(
            "  trace-collector: {} [{}]",
            c.trace_collector
                .path
                .as_deref()
                .unwrap_or("not found (optional)"),
            if c.trace_collector.ok {
                "ok"
            } else {
                "optional"
            }
        ),
    ];

    if c.memory.checked {
        let sc = c.memory.status_counts.as_ref();
        let fresh = sc.and_then(|m| m.get("FRESH")).copied().unwrap_or(0);
        let stale = sc
            .and_then(|m| m.get("STALE_UNVERIFIED"))
            .copied()
            .unwrap_or(0);
        let quarantined = sc.and_then(|m| m.get("QUARANTINED")).copied().unwrap_or(0);
        lines.push(format!(
            "  memory_dir:      {} (cards={}, fresh={}, stale={}, quarantined={}, gesearch_index={})",
            c.memory.memory_dir.as_deref().unwrap_or(""),
            c.memory.total_cards.unwrap_or(0),
            fresh,
            stale,
            quarantined,
            if c.memory.gesearch_index_present.unwrap_or(false) {
                "yes"
            } else {
                "no"
            }
        ));
    }

    lines.join("\n")
}
