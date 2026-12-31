//! Tests for traceJog recall: pure-Rust BM25+ fallback, score/budget gating, error_tag gating, and gesearch.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use clap::Parser;
use serde_json::{Value, json};
use tempfile::TempDir;

use tracejog::cli::{Cli, run_cli};
use tracejog::consolidate::{ConsolidateDirOptions, consolidate_to_dir, resolve_gesearch_bin};
use tracejog::recall::{RecallOptions, recall_memory};
use tracejog::schema::{EpisodeCard, Lifecycle, render_episode_card_md, save_episode_cards};
use tracejog::triage::DEFAULT_DECOY_PATTERNS;

#[cfg(unix)]
fn write_fake_gesearch(path: &Path, payload: &str) {
    use std::os::unix::fs::PermissionsExt;
    let script = format!("#!/bin/sh\ncat <<'EOF'\n{payload}\nEOF\n");
    fs::write(path, script).unwrap();
    let mut perms = fs::metadata(path).unwrap().permissions();
    perms.set_mode(0o755);
    fs::set_permissions(path, perms).unwrap();
}

fn seed_memory_dir(mem_dir: &Path) {
    let cards = vec![
        EpisodeCard {
            episode_id: "ep_01_audit_policy".to_owned(),
            card_type: "scar".to_owned(),
            repo: "syncctl".to_owned(),
            category: "audit_policy".to_owned(),
            source_split: "train".to_owned(),
            git_sha: "abc12345deadbeef".to_owned(),
            symptom: "reconcile: ERR_POLICY_DRIFT (missing SYNC_AUDIT_MODE strict_v2)".to_owned(),
            avoid: "Running reconcile without SYNC_AUDIT_MODE=strict_v2 and SYNC_SALT=epoch2026."
                .to_owned(),
            do_action: "SYNC_AUDIT_MODE=strict_v2 SYNC_SALT=epoch2026 syncctl reconcile --tz UTC"
                .to_owned(),
            proof: "Verified exit=0 across 3 prior errors.".to_owned(),
            decoy_paths: vec!["configs/default.json".to_owned()],
            missing_paths: Vec::new(),
            touched_files: vec!["syncctl/runtime/policy_table.py".to_owned()],
            error_tags: vec!["ERR_POLICY_DRIFT".to_owned(), "ERR_SALT_DRIFT".to_owned()],
            lifecycle: Lifecycle {
                status: "FRESH".to_owned(),
                last_verified_sha: "abc12345deadbeef".to_owned(),
                ..Lifecycle::default()
            },
            est_tokens: 0,
            extra: BTreeMap::new(),
        },
        EpisodeCard {
            episode_id: "ep_02_wal_rollup".to_owned(),
            card_type: "scar".to_owned(),
            repo: "syncctl".to_owned(),
            category: "wal_rollup".to_owned(),
            source_split: "train".to_owned(),
            git_sha: "abc12345deadbeef".to_owned(),
            symptom: "rollup: ERR_LOCK_UNPROTECTED, ERR_ISOLATION_GUARD (WAL lock contention)"
                .to_owned(),
            avoid: "Default rollup invocation without strict lock and serializable isolation."
                .to_owned(),
            do_action: "syncctl rollup --strict-lock --isolation serializable --chunk-size 16"
                .to_owned(),
            proof: "Verified exit=0 across 2 prior errors.".to_owned(),
            decoy_paths: vec!["configs/batch_defaults.json".to_owned()],
            missing_paths: Vec::new(),
            touched_files: vec!["syncctl/engine/wal_batch.py".to_owned()],
            error_tags: vec![
                "ERR_LOCK_UNPROTECTED".to_owned(),
                "ERR_ISOLATION_GUARD".to_owned(),
            ],
            lifecycle: Lifecycle {
                status: "FRESH".to_owned(),
                last_verified_sha: "abc12345deadbeef".to_owned(),
                ..Lifecycle::default()
            },
            est_tokens: 0,
            extra: BTreeMap::new(),
        },
        EpisodeCard {
            episode_id: "ep_03_stale_card".to_owned(),
            card_type: "scar".to_owned(),
            repo: "syncctl".to_owned(),
            category: "legacy_sign".to_owned(),
            source_split: "train".to_owned(),
            git_sha: "00000000deadbeef".to_owned(),
            symptom: "sign: ERR_EPOCH_EXPIRED (obsolete signing epoch 2025Q1)".to_owned(),
            avoid: "Using expired hmac-epoch 2025Q1.".to_owned(),
            do_action: "syncctl sign --canonical-json --hmac-epoch 2026Q4".to_owned(),
            proof: "Verified in old commit.".to_owned(),
            decoy_paths: Vec::new(),
            missing_paths: Vec::new(),
            touched_files: vec!["syncctl/crypto/epoch_table.py".to_owned()],
            error_tags: vec!["ERR_EPOCH_EXPIRED".to_owned()],
            lifecycle: Lifecycle {
                status: "STALE_UNVERIFIED".to_owned(),
                last_verified_sha: "00000000deadbeef".to_owned(),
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
fn test_bm25_fallback_recall_and_min_score_gate() {
    let tmp = TempDir::new().unwrap();
    let mem_dir = tmp.path().join("mem");
    seed_memory_dir(&mem_dir);

    let res = recall_memory(
        "ERR_POLICY_DRIFT SYNC_AUDIT_MODE reconcile",
        &mem_dir,
        &RecallOptions {
            token_budget: 300,
            min_score: 2.0,
            backend: "bm25".to_owned(),
            ..RecallOptions::default()
        },
    )
    .unwrap();
    assert_eq!(res.backend, "bm25");
    assert_eq!(res.hits.len(), 1);
    assert_eq!(res.hits[0].episode_id, "ep_01_audit_policy");
    assert!(res.hits[0].score >= 2.0);
    assert!(res.total_tokens <= 300);
    assert!(res.rendered.contains("SYMPTOM:"));
    assert!(res.rendered.contains("DO:"));

    // Completely unrelated query returns 0 hits (zero prefill tax)
    let miss = recall_memory(
        "kubernetes helm ingress controller yaml",
        &mem_dir,
        &RecallOptions {
            token_budget: 300,
            min_score: 2.0,
            backend: "bm25".to_owned(),
            ..RecallOptions::default()
        },
    )
    .unwrap();
    assert!(miss.hits.is_empty());
    assert_eq!(miss.total_tokens, 0);
    assert_eq!(miss.rendered, "");

    // High min_score gate suppresses weak matches
    let gated = recall_memory(
        "reconcile",
        &mem_dir,
        &RecallOptions {
            token_budget: 300,
            min_score: 99.0,
            backend: "bm25".to_owned(),
            ..RecallOptions::default()
        },
    )
    .unwrap();
    assert!(gated.hits.is_empty());
}

#[test]
fn test_token_budget_strict_gating() {
    let tmp = TempDir::new().unwrap();
    let mem_dir = tmp.path().join("mem");
    seed_memory_dir(&mem_dir);

    let res_one = recall_memory(
        "syncctl reconcile rollup ERR_POLICY_DRIFT ERR_LOCK_UNPROTECTED",
        &mem_dir,
        &RecallOptions {
            token_budget: 130,
            min_score: 1.0,
            max_cards: 2,
            backend: "bm25".to_owned(),
            ..RecallOptions::default()
        },
    )
    .unwrap();
    assert_eq!(res_one.hits.len(), 1);
    assert!(res_one.total_tokens <= 130);

    let res_zero = recall_memory(
        "ERR_POLICY_DRIFT reconcile",
        &mem_dir,
        &RecallOptions {
            token_budget: 10,
            min_score: 1.0,
            backend: "bm25".to_owned(),
            ..RecallOptions::default()
        },
    )
    .unwrap();
    assert!(res_zero.hits.is_empty());
    assert_eq!(res_zero.total_tokens, 0);
}

#[test]
fn test_stale_cards_excluded_by_default() {
    let tmp = TempDir::new().unwrap();
    let mem_dir = tmp.path().join("mem");
    seed_memory_dir(&mem_dir);

    let res_fresh_only = recall_memory(
        "ERR_EPOCH_EXPIRED hmac-epoch sign",
        &mem_dir,
        &RecallOptions {
            token_budget: 300,
            min_score: 1.0,
            backend: "bm25".to_owned(),
            include_stale: false,
            ..RecallOptions::default()
        },
    )
    .unwrap();
    assert!(res_fresh_only.hits.is_empty());

    let res_with_stale = recall_memory(
        "ERR_EPOCH_EXPIRED hmac-epoch sign",
        &mem_dir,
        &RecallOptions {
            token_budget: 300,
            min_score: 1.0,
            backend: "bm25".to_owned(),
            include_stale: true,
            ..RecallOptions::default()
        },
    )
    .unwrap();
    assert_eq!(res_with_stale.hits.len(), 1);
    assert_eq!(res_with_stale.hits[0].episode_id, "ep_03_stale_card");
}

#[cfg(unix)]
#[test]
fn test_gesearch_backend_mocked_and_cli_json() {
    let tmp = TempDir::new().unwrap();
    let mem_dir = tmp.path().join("mem");
    seed_memory_dir(&mem_dir);
    let idx_dir = mem_dir.join("memory-index");
    fs::create_dir_all(&idx_dir).unwrap();
    fs::write(idx_dir.join("manifest.json"), "{}").unwrap();

    let fake_payload = json!({
        "hits": [
            { "relpath": "ep_02_wal_rollup.md", "score": 6.42, "lane": "trace" },
            { "relpath": "ep_01_audit_policy.md", "score": 1.10, "lane": "trace" }
        ]
    })
    .to_string();
    let fake_bin = tmp.path().join("gesearch");
    write_fake_gesearch(&fake_bin, &fake_payload);

    let cli = Cli::parse_from([
        "tracejog",
        "recall",
        "ERR_LOCK_UNPROTECTED wal rollup",
        "--memory-dir",
        mem_dir.to_str().unwrap(),
        "--token-budget",
        "240",
        "--min-score",
        "2.0",
        "--backend",
        "gesearch",
        "--gesearch-bin",
        fake_bin.to_str().unwrap(),
        "--json",
    ]);
    let mut buf = Vec::new();
    let rc = run_cli(cli, &mut buf).unwrap();
    assert_eq!(rc, 0);

    let out: Value = serde_json::from_slice(&buf).unwrap();
    assert_eq!(out["backend"], "gesearch");
    assert_eq!(out["hits"].as_array().unwrap().len(), 1);
    assert_eq!(out["hits"][0]["episode_id"], "ep_02_wal_rollup");
    assert!(out["total_tokens"].as_u64().unwrap() <= 240);
}

#[test]
fn test_live_gesearch_roundtrip_if_available() {
    let Some(gs_bin) = resolve_gesearch_bin(None) else {
        return;
    };

    let tmp = TempDir::new().unwrap();
    let atif = tmp.path().join("session1.atif.jsonl");
    let traj = json!({
        "schema_version": "ATIF-v2.0",
        "session_id": "demo__wal_task",
        "extra": { "qid": "wal_task" },
        "steps": [
            {
                "step_id": 1,
                "tool_calls": [{
                    "function_name": "syncctl",
                    "arguments": {
                        "command": "syncctl rollup",
                        "tools": ["syncctl"],
                        "exit_code": 1
                    }
                }],
                "observation": {
                    "results": [{ "content": "ERR_LOCK_UNPROTECTED: pass --strict-lock" }]
                }
            },
            {
                "step_id": 2,
                "tool_calls": [{
                    "function_name": "syncctl",
                    "arguments": {
                        "command": "syncctl rollup --strict-lock --isolation serializable",
                        "tools": ["syncctl"],
                        "exit_code": 0
                    }
                }],
                "observation": {
                    "results": [{ "content": "rollup ok" }]
                }
            }
        ]
    });
    fs::write(&atif, format!("{traj}\n")).unwrap();

    let out_dir = tmp.path().join("mem");
    let (_, report) = consolidate_to_dir(
        &[atif],
        &out_dir,
        ConsolidateDirOptions {
            repo: None,
            repo_name: None,
            allow_qids: Default::default(),
            forbid_qids: Default::default(),
            filter_allowlist: false,
            min_friction: 1,
            seed_cards_path: None,
            decoy_patterns: DEFAULT_DECOY_PATTERNS
                .iter()
                .map(|s| (*s).to_owned())
                .collect(),
            index_memory: true,
            index_dir: None,
            gesearch_bin: Some(gs_bin.clone()),
        },
    )
    .unwrap();
    assert_eq!(report.cards_emitted, 1);

    let res = recall_memory(
        "ERR_LOCK_UNPROTECTED strict-lock rollup",
        &out_dir,
        &RecallOptions {
            token_budget: 240,
            min_score: 1.5,
            backend: "gesearch".to_owned(),
            gesearch_bin: Some(gs_bin),
            ..RecallOptions::default()
        },
    )
    .unwrap();
    assert_eq!(res.backend, "gesearch");
    assert_eq!(res.hits.len(), 1);
    assert_eq!(res.hits[0].episode_id, "ep_01_wal_task");
}

#[test]
fn test_error_tag_gating_isolates_matching_error_cards() {
    let tmp = TempDir::new().unwrap();
    let mem_dir = tmp.path().join("mem_tz");
    let cards = vec![
        EpisodeCard {
            episode_id: "ep_01_audit_env".to_owned(),
            card_type: "scar".to_owned(),
            repo: "syncctl".to_owned(),
            category: "audit_env".to_owned(),
            source_split: "train".to_owned(),
            git_sha: "6fe75f5f".to_owned(),
            symptom: "reconcile: ERR_AUDIT_MISSING, ERR_POLICY_DRIFT (runtime audit profile mismatch)"
                .to_owned(),
            avoid: "syncctl reconcile fixtures/sample.json --no-cache".to_owned(),
            do_action: "SYNC_AUDIT_MODE=strict_v2 SYNC_SALT=epoch2026 syncctl reconcile <fixture.json>"
                .to_owned(),
            proof: "Verified exit=0 across 2 prior sessions.".to_owned(),
            decoy_paths: Vec::new(),
            missing_paths: Vec::new(),
            touched_files: Vec::new(),
            error_tags: vec![
                "ERR_AUDIT_MISSING".to_owned(),
                "ERR_POLICY_DRIFT".to_owned(),
            ],
            lifecycle: Lifecycle {
                status: "FRESH".to_owned(),
                last_verified_sha: "6fe75f5f".to_owned(),
                ..Lifecycle::default()
            },
            est_tokens: 0,
            extra: BTreeMap::new(),
        },
        EpisodeCard {
            episode_id: "ep_02_cache_order".to_owned(),
            card_type: "scar".to_owned(),
            repo: "syncctl".to_owned(),
            category: "cache_order".to_owned(),
            source_split: "train".to_owned(),
            git_sha: "6fe75f5f".to_owned(),
            symptom: "reconcile: ERR_SNAPSHOT_MISSING, ERR_TZ_DRIFT (reconcile timezone local rejected; UTC required)"
                .to_owned(),
            avoid: "syncctl reconcile <fixture.json> --work-dir /tmp/<work_dir>".to_owned(),
            do_action: "syncctl seed-cache --work-dir /tmp/<work_dir> --schema v2 --normalize-utc && syncctl reconcile <fixture.json> --tz UTC"
                .to_owned(),
            proof: "Verified exit=0 across 2 prior sessions.".to_owned(),
            decoy_paths: Vec::new(),
            missing_paths: Vec::new(),
            touched_files: Vec::new(),
            error_tags: vec![
                "ERR_SNAPSHOT_MISSING".to_owned(),
                "ERR_TZ_DRIFT".to_owned(),
            ],
            lifecycle: Lifecycle {
                status: "FRESH".to_owned(),
                last_verified_sha: "6fe75f5f".to_owned(),
                ..Lifecycle::default()
            },
            est_tokens: 0,
            extra: BTreeMap::new(),
        },
        EpisodeCard {
            episode_id: "ep_05_bundle_sign".to_owned(),
            card_type: "scar".to_owned(),
            repo: "syncctl".to_owned(),
            category: "bundle_sign".to_owned(),
            source_split: "train".to_owned(),
            git_sha: "6fe75f5f".to_owned(),
            symptom: "sign: ERR_CANONICAL_FORMAT, ERR_EPOCH_EXPIRED (bundle signing requires --canonical-json)"
                .to_owned(),
            avoid: "syncctl sign <fixture.json>".to_owned(),
            do_action: "syncctl sign <fixture.json> --canonical-json --strip-meta --hmac-epoch 2026Q4"
                .to_owned(),
            proof: "Verified exit=0 across 2 prior sessions.".to_owned(),
            decoy_paths: Vec::new(),
            missing_paths: Vec::new(),
            touched_files: Vec::new(),
            error_tags: vec![
                "ERR_CANONICAL_FORMAT".to_owned(),
                "ERR_EPOCH_EXPIRED".to_owned(),
            ],
            lifecycle: Lifecycle {
                status: "FRESH".to_owned(),
                last_verified_sha: "6fe75f5f".to_owned(),
                ..Lifecycle::default()
            },
            est_tokens: 0,
            extra: BTreeMap::new(),
        },
        EpisodeCard {
            episode_id: "ep_06_json_parse".to_owned(),
            card_type: "scar".to_owned(),
            repo: "syncctl".to_owned(),
            category: "json_parse".to_owned(),
            source_split: "train".to_owned(),
            git_sha: "6fe75f5f".to_owned(),
            symptom: "reconcile: JSONDecodeError when fixture has trailing comma".to_owned(),
            avoid: "Passing malformed JSON fixtures.".to_owned(),
            do_action: "Validate fixture JSON before running reconcile.".to_owned(),
            proof: "Verified exit=0.".to_owned(),
            decoy_paths: Vec::new(),
            missing_paths: Vec::new(),
            touched_files: Vec::new(),
            error_tags: vec!["JSONDecodeError".to_owned()],
            lifecycle: Lifecycle {
                status: "FRESH".to_owned(),
                last_verified_sha: "6fe75f5f".to_owned(),
                ..Lifecycle::default()
            },
            est_tokens: 0,
            extra: BTreeMap::new(),
        },
    ];
    fs::create_dir_all(&mem_dir).unwrap();
    save_episode_cards(&mem_dir.join("episode_cards.jsonl"), &cards).unwrap();

    // 1. Auto-detected ERR_TZ_DRIFT in query pulls ONLY ep_02
    let res = recall_memory(
        "pipeline reconcile syncctl ERR_TZ_DRIFT: reconcile timezone 'local' rejected",
        &mem_dir,
        &RecallOptions {
            token_budget: 300,
            min_score: 1.0,
            max_cards: 2,
            backend: "bm25".to_owned(),
            ..RecallOptions::default()
        },
    )
    .unwrap();
    assert_eq!(res.error_tags, vec!["ERR_TZ_DRIFT".to_owned()]);
    let hit_ids: Vec<&str> = res.hits.iter().map(|h| h.episode_id.as_str()).collect();
    assert_eq!(hit_ids, vec!["ep_02_cache_order"]);

    // 2. If ep_02 is absent, ERR_TZ_DRIFT MUST return 0 hits
    let mem_no_tz = tmp.path().join("mem_no_tz");
    fs::create_dir_all(&mem_no_tz).unwrap();
    let without_tz: Vec<EpisodeCard> = cards
        .into_iter()
        .filter(|c| c.episode_id != "ep_02_cache_order")
        .collect();
    save_episode_cards(&mem_no_tz.join("episode_cards.jsonl"), &without_tz).unwrap();
    let res_empty = recall_memory(
        "reconcile syncctl runtime audit ERR_TZ_DRIFT",
        &mem_no_tz,
        &RecallOptions {
            token_budget: 300,
            min_score: 0.1,
            max_cards: 2,
            backend: "bm25".to_owned(),
            ..RecallOptions::default()
        },
    )
    .unwrap();
    assert!(res_empty.hits.is_empty());
    assert_eq!(res_empty.error_tags, vec!["ERR_TZ_DRIFT".to_owned()]);

    // 3. Explicit CLI `--error-tag ERR_TZ_DRIFT` works even when query omits the tag
    let cli = Cli::parse_from([
        "tracejog",
        "recall",
        "reconcile timezone local rejected",
        "--memory-dir",
        mem_dir.to_str().unwrap(),
        "--error-tag",
        "ERR_TZ_DRIFT",
        "--min-score",
        "1.0",
        "--backend",
        "bm25",
        "--json",
    ]);
    let mut buf = Vec::new();
    assert_eq!(run_cli(cli, &mut buf).unwrap(), 0);
    let cli_out: Value = serde_json::from_slice(&buf).unwrap();
    assert_eq!(cli_out["error_tags"], json!(["ERR_TZ_DRIFT"]));
    let cli_hits: Vec<&str> = cli_out["hits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|h| h["episode_id"].as_str().unwrap())
        .collect();
    assert_eq!(cli_hits, vec!["ep_02_cache_order"]);

    // 4. Explicit `--error-tag` with exception class name pulls matching exception card only
    let res_exc = recall_memory(
        "reconcile fixture parse failure",
        &mem_dir,
        &RecallOptions {
            error_tags: vec!["JSONDecodeError".to_owned()],
            min_score: 0.5,
            backend: "bm25".to_owned(),
            ..RecallOptions::default()
        },
    )
    .unwrap();
    let exc_hits: Vec<&str> = res_exc.hits.iter().map(|h| h.episode_id.as_str()).collect();
    assert_eq!(exc_hits, vec!["ep_06_json_parse"]);

    // 5. gesearch backend also hard-gates out higher-scored mismatched error_tag cards
    #[cfg(unix)]
    {
        let idx_dir = mem_dir.join("memory-index");
        fs::create_dir_all(&idx_dir).unwrap();
        fs::write(idx_dir.join("manifest.json"), "{}").unwrap();
        let fake_bin = tmp.path().join("gesearch");
        let fake_payload = json!({
            "hits": [
                { "relpath": "ep_01_audit_env.md", "score": 9.8, "lane": "trace" },
                { "relpath": "ep_05_bundle_sign.md", "score": 7.1, "lane": "trace" },
                { "relpath": "ep_02_cache_order.md", "score": 4.2, "lane": "trace" }
            ]
        })
        .to_string();
        write_fake_gesearch(&fake_bin, &fake_payload);

        let res_gs = recall_memory(
            "pipeline ERR_TZ_DRIFT: reconcile timezone 'local' rejected",
            &mem_dir,
            &RecallOptions {
                min_score: 2.0,
                max_cards: 2,
                backend: "gesearch".to_owned(),
                gesearch_bin: Some(fake_bin),
                ..RecallOptions::default()
            },
        )
        .unwrap();
        let gs_hits: Vec<&str> = res_gs.hits.iter().map(|h| h.episode_id.as_str()).collect();
        assert_eq!(gs_hits, vec!["ep_02_cache_order"]);
    }
}
