//! Tests for `tracejog check-stale` (git diff + quarantine) and `tracejog doctor`.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;
use std::process::Command;

use clap::Parser;
use serde_json::{Value, json};
use tempfile::TempDir;

use tracejog::cli::{Cli, run_cli};
use tracejog::consolidate::get_git_sha;
use tracejog::recall::{RecallOptions, recall_memory};
use tracejog::schema::{
    EpisodeCard, Lifecycle, load_episode_cards, render_episode_card_md, save_episode_cards,
};

fn git_cmd(repo: &Path, args: &[&str]) {
    let status = Command::new("git")
        .arg("-C")
        .arg(repo)
        .args(args)
        .status()
        .expect("git command should run");
    assert!(status.success(), "git {args:?} failed");
}

fn init_git_repo(repo: &Path) -> String {
    fs::create_dir_all(repo.join("src")).unwrap();
    git_cmd(repo, &["init", "-q"]);
    git_cmd(repo, &["config", "user.email", "t@example.com"]);
    git_cmd(repo, &["config", "user.name", "Test"]);
    fs::write(repo.join("src/alpha.py"), "ALPHA = 1\n").unwrap();
    fs::write(repo.join("src/beta.py"), "BETA = 2\n").unwrap();
    git_cmd(repo, &["add", "."]);
    git_cmd(repo, &["commit", "-q", "-m", "initial"]);
    get_git_sha(Some(repo))
}

fn write_two_cards(mem_dir: &Path, sha: &str) {
    let cards = vec![
        EpisodeCard {
            episode_id: "ep_alpha".to_owned(),
            card_type: "scar".to_owned(),
            repo: "demo".to_owned(),
            category: "alpha".to_owned(),
            source_split: "train".to_owned(),
            git_sha: sha.to_owned(),
            symptom: "alpha: ERR_ALPHA_DRIFT (missing env flag)".to_owned(),
            avoid: "Calling alpha without ALPHA_STRICT=1.".to_owned(),
            do_action: "ALPHA_STRICT=1 python src/alpha.py".to_owned(),
            proof: "Verified exit=0.".to_owned(),
            decoy_paths: Vec::new(),
            missing_paths: Vec::new(),
            touched_files: vec!["src/alpha.py".to_owned()],
            error_tags: Vec::new(),
            lifecycle: Lifecycle {
                status: "FRESH".to_owned(),
                last_verified_sha: sha.to_owned(),
                ..Lifecycle::default()
            },
            est_tokens: 0,
            extra: BTreeMap::new(),
        },
        EpisodeCard {
            episode_id: "ep_beta".to_owned(),
            card_type: "scar".to_owned(),
            repo: "demo".to_owned(),
            category: "beta".to_owned(),
            source_split: "train".to_owned(),
            git_sha: sha.to_owned(),
            symptom: "beta: ERR_BETA_LOCK (missing lock flag)".to_owned(),
            avoid: "Calling beta without --lock.".to_owned(),
            do_action: "python src/beta.py --lock".to_owned(),
            proof: "Verified exit=0.".to_owned(),
            decoy_paths: Vec::new(),
            missing_paths: Vec::new(),
            touched_files: vec!["src/beta.py".to_owned()],
            error_tags: Vec::new(),
            lifecycle: Lifecycle {
                status: "FRESH".to_owned(),
                last_verified_sha: sha.to_owned(),
                ..Lifecycle::default()
            },
            est_tokens: 0,
            extra: BTreeMap::new(),
        },
    ];
    fs::create_dir_all(mem_dir).unwrap();
    save_episode_cards(&mem_dir.join("episode_cards.jsonl"), &cards).unwrap();
    let md_dir = mem_dir.join("memory_cards");
    fs::create_dir_all(&md_dir).unwrap();
    for c in &cards {
        fs::write(
            md_dir.join(format!("{}.md", c.episode_id)),
            render_episode_card_md(c, None),
        )
        .unwrap();
    }
}

#[test]
fn test_check_stale_and_quarantine_flow() {
    let tmp = TempDir::new().unwrap();
    let repo = tmp.path().join("repo");
    let sha1 = init_git_repo(&repo);
    let mem_dir = tmp.path().join("memory");
    write_two_cards(&mem_dir, &sha1);

    // 1. At base SHA, both cards are FRESH
    let cli1 = Cli::parse_from([
        "tracejog",
        "check-stale",
        repo.to_str().unwrap(),
        "--memory-dir",
        mem_dir.to_str().unwrap(),
        "--json",
    ]);
    let mut buf1 = Vec::new();
    assert_eq!(run_cli(cli1, &mut buf1).unwrap(), 0);
    let r1: Value = serde_json::from_slice(&buf1).unwrap();
    assert_eq!(r1["fresh"], 2);
    assert_eq!(r1["stale"], 0);

    // 2. Modify src/alpha.py and commit -> ep_alpha becomes stale, ep_beta stays fresh
    fs::write(repo.join("src/alpha.py"), "ALPHA = 42\n").unwrap();
    git_cmd(&repo, &["add", "src/alpha.py"]);
    git_cmd(&repo, &["commit", "-q", "-m", "update alpha"]);

    let cli2 = Cli::parse_from([
        "tracejog",
        "check-stale",
        repo.to_str().unwrap(),
        "--memory-dir",
        mem_dir.to_str().unwrap(),
        "--quarantine",
        "--json",
    ]);
    let mut buf2 = Vec::new();
    assert_eq!(run_cli(cli2, &mut buf2).unwrap(), 0);
    let r2: Value = serde_json::from_slice(&buf2).unwrap();
    assert_eq!(r2["fresh"], 1);
    assert_eq!(r2["stale"], 1);
    assert_eq!(r2["quarantined"], json!(["ep_alpha"]));

    // Verify quarantined card was moved to quarantine/ and excluded from recall
    assert!(!mem_dir.join("memory_cards/ep_alpha.md").exists());
    assert!(mem_dir.join("quarantine/ep_alpha.md").is_file());
    assert!(mem_dir.join("memory_cards/ep_beta.md").is_file());

    let persisted: HashMap<String, EpisodeCard> =
        load_episode_cards(&mem_dir.join("episode_cards.jsonl"))
            .unwrap()
            .into_iter()
            .map(|c| (c.episode_id.clone(), c))
            .collect();
    assert_eq!(persisted["ep_alpha"].lifecycle.status, "QUARANTINED");
    assert_eq!(
        persisted["ep_alpha"].lifecycle.stale_files,
        Some(vec!["src/alpha.py".to_owned()])
    );
    assert_eq!(persisted["ep_beta"].lifecycle.status, "FRESH");

    // Recall must NOT return quarantined ep_alpha, but still returns fresh ep_beta
    let rec_alpha = recall_memory(
        "ERR_ALPHA_DRIFT alpha",
        &mem_dir,
        &RecallOptions {
            backend: "bm25".to_owned(),
            min_score: 1.0,
            ..RecallOptions::default()
        },
    )
    .unwrap();
    assert!(rec_alpha.hits.is_empty());

    let rec_beta = recall_memory(
        "ERR_BETA_LOCK beta",
        &mem_dir,
        &RecallOptions {
            backend: "bm25".to_owned(),
            min_score: 1.0,
            ..RecallOptions::default()
        },
    )
    .unwrap();
    assert_eq!(rec_beta.hits.len(), 1);
    assert_eq!(rec_beta.hits[0].episode_id, "ep_beta");
}

#[test]
fn test_check_stale_include_dirty() {
    let tmp = TempDir::new().unwrap();
    let repo = tmp.path().join("repo");
    let sha1 = init_git_repo(&repo);
    let mem_dir = tmp.path().join("memory");
    write_two_cards(&mem_dir, &sha1);

    // Uncommitted edit to src/beta.py
    fs::write(repo.join("src/beta.py"), "BETA = 99\n").unwrap();

    let cli = Cli::parse_from([
        "tracejog",
        "check-stale",
        repo.to_str().unwrap(),
        "--memory-dir",
        mem_dir.to_str().unwrap(),
        "--include-dirty",
        "--json",
    ]);
    let mut buf = Vec::new();
    assert_eq!(run_cli(cli, &mut buf).unwrap(), 0);
    let res: Value = serde_json::from_slice(&buf).unwrap();
    assert_eq!(res["stale"], 1);

    let cards = res["cards"].as_array().unwrap();
    let beta = cards.iter().find(|c| c["episode_id"] == "ep_beta").unwrap();
    assert_eq!(beta["status"], "STALE_UNVERIFIED");
    assert_eq!(beta["stale_files"], json!(["src/beta.py"]));
}

#[test]
fn test_doctor_cli_human_and_json() {
    let tmp = TempDir::new().unwrap();
    let repo = tmp.path().join("repo");
    let sha1 = init_git_repo(&repo);
    let mem_dir = tmp.path().join("memory");
    write_two_cards(&mem_dir, &sha1);

    let cli_json = Cli::parse_from([
        "tracejog",
        "doctor",
        "--memory-dir",
        mem_dir.to_str().unwrap(),
        "--json",
    ]);
    let mut buf_json = Vec::new();
    assert_eq!(run_cli(cli_json, &mut buf_json).unwrap(), 0);
    let rep: Value = serde_json::from_slice(&buf_json).unwrap();
    assert_eq!(rep["ok"], true);
    assert_eq!(rep["checks"]["git"]["ok"], true);
    assert_eq!(rep["checks"]["memory"]["total_cards"], 2);
    assert_eq!(rep["checks"]["memory"]["status_counts"]["FRESH"], 2);

    let cli_human = Cli::parse_from([
        "tracejog",
        "doctor",
        "--memory-dir",
        mem_dir.to_str().unwrap(),
    ]);
    let mut buf_human = Vec::new();
    assert_eq!(run_cli(cli_human, &mut buf_human).unwrap(), 0);
    let out_human = String::from_utf8(buf_human).unwrap();
    assert!(out_human.contains("traceJog doctor: OK"));
    assert!(out_human.contains("cards=2"));
}
