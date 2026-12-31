//! Tests for traceJog consolidation, sub-microsecond span triage, and zero-leakage guards.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::process::Command;

use clap::Parser;
use serde_json::{Value, json};
use tempfile::TempDir;

use tracejog::cli::{Cli, run_cli};
use tracejog::consolidate::{ConsolidateOptions, consolidate_atif_files, get_git_sha};
use tracejog::schema::{
    EpisodeCard, Lifecycle, render_episode_card_md, validate_no_broad_decoy_paths,
};
use tracejog::triage::{
    DEFAULT_DECOY_PATTERNS, TriageInput, load_split_manifest, triage_span_fast,
};

fn make_traj(qid: &str, steps: Vec<Value>) -> Value {
    json!({
        "schema_version": "ATIF-v2.0",
        "session_id": format!("demo__run__{qid}"),
        "extra": { "qid": qid },
        "steps": steps,
    })
}

fn cmd_step(step_id: i64, cmd: &str, tools: &[&str], ec: i32, out: &str) -> Value {
    json!({
        "step_id": step_id,
        "source": "agent",
        "tool_calls": [
            {
                "tool_call_id": format!("call_{step_id}"),
                "function_name": tools[0],
                "arguments": {
                    "command": cmd,
                    "tools": tools,
                    "exit_code": ec,
                    "output_chars": out.chars().count(),
                },
            }
        ],
        "observation": {
            "results": [{
                "source_call_id": format!("call_{step_id}"),
                "content": out,
            }]
        },
        "extra": {
            "exit_code": ec,
            "output_chars": out.chars().count(),
            "tools": tools,
        },
    })
}

fn default_decoys() -> Vec<String> {
    DEFAULT_DECOY_PATTERNS
        .iter()
        .map(|s| (*s).to_owned())
        .collect()
}

fn git_cmd(repo: &Path, args: &[&str]) {
    let status = Command::new("git")
        .arg("-C")
        .arg(repo)
        .args(args)
        .status()
        .expect("git command should run");
    assert!(status.success(), "git {args:?} failed");
}

#[test]
fn test_zero_leakage_strict_reject_and_allowlist_filter() {
    let tmp = TempDir::new().unwrap();
    let manifest_path = tmp.path().join("split.json");
    fs::write(
        &manifest_path,
        json!({
            "train_qids": ["task_train_001"],
            "eval_qids": ["task_eval_002"],
        })
        .to_string(),
    )
    .unwrap();

    let atif = tmp.path().join("mixed.atif.jsonl");
    let traj_eval = make_traj(
        "task_eval_002",
        vec![cmd_step(
            1,
            "cat src/missing.py",
            &["cat"],
            1,
            "No such file or directory",
        )],
    );
    fs::write(&atif, format!("{traj_eval}\n")).unwrap();

    let manifest = load_split_manifest(Some(&manifest_path)).unwrap();
    let strict_opts = ConsolidateOptions {
        allow_qids: manifest.allow_qids.clone(),
        forbid_qids: manifest.forbid_qids.clone(),
        filter_allowlist: false,
        ..ConsolidateOptions::default()
    };
    let err = consolidate_atif_files(std::slice::from_ref(&atif), &strict_opts).unwrap_err();
    assert!(err.contains("LEAKAGE_DETECTED"), "unexpected error: {err}");

    let filter_opts = ConsolidateOptions {
        allow_qids: manifest.allow_qids,
        forbid_qids: manifest.forbid_qids,
        filter_allowlist: true,
        ..ConsolidateOptions::default()
    };
    let (cards, report) = consolidate_atif_files(&[atif], &filter_opts).unwrap();
    assert!(cards.is_empty());
    assert_eq!(report.ingested_trajectories, 0);
    assert_eq!(report.leakage_audit.heldout_seen, 1);
    assert_eq!(report.leakage_audit.heldout_ingested, 0);
    assert!(report.leakage_audit.zero_heldout_leakage);
}

#[test]
fn test_split_manifest_overlap_rejected() {
    let tmp = TempDir::new().unwrap();
    let manifest_path = tmp.path().join("bad_split.json");
    fs::write(
        &manifest_path,
        json!({ "train_qids": ["q1"], "eval_qids": ["q1"] }).to_string(),
    )
    .unwrap();
    let err = load_split_manifest(Some(&manifest_path)).unwrap_err();
    assert!(err.contains("overlap"), "unexpected error: {err}");
}

#[test]
fn test_broad_decoy_prefix_guard() {
    let bad_card = EpisodeCard {
        episode_id: "ep_bad".to_owned(),
        card_type: "scar".to_owned(),
        repo: "default".to_owned(),
        category: "general".to_owned(),
        source_split: "train".to_owned(),
        git_sha: "unknown".to_owned(),
        symptom: String::new(),
        avoid: String::new(),
        do_action: String::new(),
        proof: String::new(),
        decoy_paths: vec!["src/auto-reply/".to_owned()],
        missing_paths: Vec::new(),
        touched_files: Vec::new(),
        error_tags: Vec::new(),
        lifecycle: Lifecycle::default(),
        est_tokens: 0,
        extra: BTreeMap::new(),
    };
    let err = validate_no_broad_decoy_paths(&[bad_card]).unwrap_err();
    assert!(err.contains("Broad module prefix forbidden"), "err: {err}");

    let good_card = EpisodeCard {
        episode_id: "ep_good".to_owned(),
        card_type: "scar".to_owned(),
        repo: "default".to_owned(),
        category: "general".to_owned(),
        source_split: "train".to_owned(),
        git_sha: "unknown".to_owned(),
        symptom: String::new(),
        avoid: String::new(),
        do_action: String::new(),
        proof: String::new(),
        decoy_paths: vec!["src/flows/doctor-core-checks.ts".to_owned()],
        missing_paths: Vec::new(),
        touched_files: Vec::new(),
        error_tags: Vec::new(),
        lifecycle: Lifecycle::default(),
        est_tokens: 0,
        extra: BTreeMap::new(),
    };
    validate_no_broad_decoy_paths(&[good_card]).unwrap();
}

#[test]
fn test_triage_span_fast_categories() {
    let decoys = default_decoys();

    // 1. Shell error
    let s_err = triage_span_fast(&TriageInput {
        session_id: "s1",
        qid: "q1",
        step_id: 1,
        command: "billing-cli settle --currency GBP",
        tools: &["billing-cli".to_owned()],
        exit_code: 2,
        output_chars: 64,
        preview: "ERR_FX_ROUNDING: non-USD requires --rounding bankers_half_even",
        prev_search_cmds: &[],
        consecutive_searches: 0,
        decoy_patterns: &decoys,
    });
    assert_eq!(s_err.label, "shell_error");

    // 2. Empty search
    let s_empty = triage_span_fast(&TriageInput {
        session_id: "s1",
        qid: "q1",
        step_id: 2,
        command: "rg nonexistent_symbol src/",
        tools: &["rg".to_owned()],
        exit_code: 1,
        output_chars: 0,
        preview: "",
        prev_search_cmds: &[],
        consecutive_searches: 0,
        decoy_patterns: &decoys,
    });
    assert_eq!(s_empty.label, "empty_search");

    // 3. Decoy hit
    let s_decoy = triage_span_fast(&TriageInput {
        session_id: "s1",
        qid: "q1",
        step_id: 3,
        command: "rg cron src/",
        tools: &["rg".to_owned()],
        exit_code: 0,
        output_chars: 120,
        preview: "src/cron/service.test-helpers.ts:14: export function mockCron()",
        prev_search_cmds: &[],
        consecutive_searches: 0,
        decoy_patterns: &decoys,
    });
    assert_eq!(s_decoy.label, "decoy_hit");
    assert!(
        s_decoy
            .matched_paths
            .contains(&"src/cron/service.test-helpers.ts".to_owned())
    );

    // 4. Retry thrash
    let prev = vec!["rg cron service runner src/".to_owned()];
    let s_thrash = triage_span_fast(&TriageInput {
        session_id: "s1",
        qid: "q1",
        step_id: 4,
        command: "rg cron service runner src/",
        tools: &["rg".to_owned()],
        exit_code: 0,
        output_chars: 250,
        preview: "src/cron/runner.ts:10: run()",
        prev_search_cmds: &prev,
        consecutive_searches: 1,
        decoy_patterns: &decoys,
    });
    assert_eq!(s_thrash.label, "retry_thrash");

    // 5. Clean span
    let s_clean = triage_span_fast(&TriageInput {
        session_id: "s1",
        qid: "q1",
        step_id: 5,
        command: "sed -n '1,30p' src/cron/runner.ts",
        tools: &["sed".to_owned()],
        exit_code: 0,
        output_chars: 400,
        preview: "export function runCron() { return true; }",
        prev_search_cmds: &[],
        consecutive_searches: 0,
        decoy_patterns: &decoys,
    });
    assert_eq!(s_clean.label, "none");
}

#[test]
fn test_min_friction_and_cli_consolidate() {
    let tmp = TempDir::new().unwrap();
    let repo = tmp.path().join("repo");
    fs::create_dir_all(&repo).unwrap();
    git_cmd(&repo, &["init", "-q"]);
    git_cmd(&repo, &["config", "user.email", "t@example.com"]);
    git_cmd(&repo, &["config", "user.name", "Test"]);
    fs::write(repo.join("app.py"), "print('ok')\n").unwrap();
    git_cmd(&repo, &["add", "."]);
    git_cmd(&repo, &["commit", "-q", "-m", "init"]);
    let head_sha = get_git_sha(Some(&repo));

    let atif = tmp.path().join("train.atif.jsonl");
    let t1 = make_traj(
        "s1_reconcile",
        vec![
            cmd_step(
                1,
                "app reconcile",
                &["app"],
                1,
                "ERR_SNAPSHOT_MISSING: run seed-cache first",
            ),
            cmd_step(
                2,
                "app seed-cache --schema v2 && app reconcile --tz UTC",
                &["app"],
                0,
                "ok",
            ),
        ],
    );
    let t2 = make_traj(
        "s1_rollup",
        vec![
            cmd_step(
                1,
                "app rollup",
                &["app"],
                1,
                "ERR_LOCK_UNPROTECTED: pass --strict-lock",
            ),
            cmd_step(
                2,
                "app rollup --strict-lock",
                &["app"],
                1,
                "ERR_ISOLATION_GUARD: pass --isolation serializable",
            ),
            cmd_step(
                3,
                "app rollup --strict-lock --isolation serializable",
                &["app"],
                0,
                "ok",
            ),
        ],
    );
    fs::write(&atif, format!("{t1}\n{t2}\n")).unwrap();

    let out_dir = tmp.path().join("mem_out");
    let cli = Cli::parse_from([
        "tracejog",
        "consolidate",
        atif.to_str().unwrap(),
        "--out",
        out_dir.to_str().unwrap(),
        "--repo",
        repo.to_str().unwrap(),
        "--min-friction",
        "2",
        "--no-index-memory",
        "--json",
    ]);
    let mut buf = Vec::new();
    let rc = run_cli(cli, &mut buf).unwrap();
    assert_eq!(rc, 0);

    let rep: Value = serde_json::from_slice(&buf).unwrap();
    assert_eq!(rep["cards_emitted"], 1);
    assert_eq!(rep["git_sha"], head_sha);
    assert!(rep["triage_stats"]["triage_us_per_span"].as_f64().unwrap() < 500.0);
    assert!(out_dir.join("episode_cards.jsonl").is_file());
    let md_count = fs::read_dir(out_dir.join("memory_cards"))
        .unwrap()
        .filter_map(Result::ok)
        .filter(|e| e.path().extension().and_then(|x| x.to_str()) == Some("md"))
        .count();
    assert_eq!(md_count, 1);
}

#[test]
fn test_consolidate_extracts_err_codes_and_exception_classes() {
    let tmp = TempDir::new().unwrap();
    let atif = tmp.path().join("exc.atif.jsonl");
    let traj = make_traj(
        "s1_exc_case",
        vec![
            cmd_step(
                1,
                "python3 run.py",
                &["python3"],
                1,
                "Traceback (most recent call last):\n  File 'run.py', line 4\n\
                 FileNotFoundError: ERR_TZ_DRIFT missing tzdata; raised ValueError",
            ),
            cmd_step(2, "python3 run.py --tz UTC", &["python3"], 0, "ok"),
        ],
    );
    fs::write(&atif, format!("{traj}\n")).unwrap();

    let (cards, _) = consolidate_atif_files(&[atif], &ConsolidateOptions::default()).unwrap();
    assert_eq!(cards.len(), 1);
    assert_eq!(
        cards[0].error_tags,
        vec![
            "ERR_TZ_DRIFT".to_owned(),
            "FileNotFoundError".to_owned(),
            "ValueError".to_owned()
        ]
    );
}

#[test]
fn test_render_episode_card_md_exact_format() {
    let card = EpisodeCard {
        episode_id: "ep_01_wal_rollup".to_owned(),
        card_type: "scar".to_owned(),
        repo: "syncctl".to_owned(),
        category: "wal_rollup".to_owned(),
        source_split: "train_only".to_owned(),
        git_sha: "a1b2c3d4deadbeef".to_owned(),
        symptom: "wal_rollup: ERR_LOCK_UNPROTECTED".to_owned(),
        avoid: "Unconfigured/failed invocation (syncctl rollup)".to_owned(),
        do_action: "syncctl rollup --strict-lock".to_owned(),
        proof: "Distilled from 2 friction spans across 1 session(s).".to_owned(),
        decoy_paths: vec!["configs/batch.json".to_owned()],
        missing_paths: Vec::new(),
        touched_files: Vec::new(),
        error_tags: vec!["ERR_LOCK_UNPROTECTED".to_owned()],
        lifecycle: Lifecycle {
            status: "FRESH".to_owned(),
            last_verified_sha: "a1b2c3d4deadbeef".to_owned(),
            ..Lifecycle::default()
        },
        est_tokens: 0,
        extra: BTreeMap::new(),
    };
    let rendered = render_episode_card_md(&card, Some(1));
    let expected = "\
--- [M1] SCAR ep_01_wal_rollup [verified@a1b2c3d4 | FRESH] ---
SYMPTOM: wal_rollup: ERR_LOCK_UNPROTECTED
AVOID:   Unconfigured/failed invocation (syncctl rollup)
DO:      syncctl rollup --strict-lock
PROOF:   Distilled from 2 friction spans across 1 session(s).
DECOYS:  configs/batch.json
";
    assert_eq!(rendered, expected);
}
