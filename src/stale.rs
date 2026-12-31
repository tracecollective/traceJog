//! Git-diff staleness detection and quarantine for Episode Cards.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde::{Deserialize, Serialize};

use crate::consolidate::{get_git_sha, index_memory_with_gesearch, resolve_gesearch_bin};
use crate::schema::{load_episode_cards, prefix_chars, save_episode_cards};

/// Options for [`check_stale_cards`].
#[derive(Debug, Clone, Default)]
pub struct CheckStaleOptions {
    pub quarantine: bool,
    pub include_dirty: bool,
    pub write_back: bool,
    pub gesearch_bin: Option<PathBuf>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StaleCardDetail {
    pub episode_id: String,
    pub base_sha: String,
    pub head_sha: String,
    pub status: String,
    pub stale_files: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StaleReport {
    pub repo: String,
    pub memory_dir: String,
    pub head_sha: String,
    pub total_cards: usize,
    pub fresh: usize,
    pub stale: usize,
    pub quarantined: Vec<String>,
    pub reindexed: bool,
    pub cards: Vec<StaleCardDetail>,
}

fn move_file(src: &Path, dst: &Path) -> Result<(), String> {
    if fs::rename(src, dst).is_ok() {
        return Ok(());
    }
    fs::copy(src, dst).map_err(|err| {
        format!(
            "Failed to copy {} to {}: {err}",
            src.display(),
            dst.display()
        )
    })?;
    fs::remove_file(src)
        .map_err(|err| format!("Failed to remove {} after copy: {err}", src.display()))
}

fn fetch_git_diff_files(repo: &Path, base_sha: &str, head_sha: &str) -> HashSet<String> {
    let mut set = HashSet::new();
    let range_arg = format!("{base_sha}..{head_sha}");
    if let Ok(output) = Command::new("git")
        .arg("-C")
        .arg(repo)
        .args(["diff", "--name-only", &range_arg])
        .output()
    {
        let stdout = String::from_utf8_lossy(&output.stdout);
        set.extend(
            stdout
                .lines()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned),
        );
    }
    set
}

fn find_anchor_hits(changed: &BTreeSet<String>, card: &crate::schema::EpisodeCard) -> Vec<String> {
    let mut hit_files: Vec<String> = Vec::new();
    for ch in changed {
        let ch_norm = ch.replace('\\', "/");
        for anc in card.touched_files.iter().chain(card.decoy_paths.iter()) {
            if anc.is_empty() {
                continue;
            }
            let anc_norm = anc.replace('\\', "/");
            if (ch_norm == anc_norm
                || ch_norm.ends_with(&anc_norm)
                || (anc_norm.ends_with('/') && ch_norm.starts_with(&anc_norm)))
                && !hit_files.contains(&ch_norm)
            {
                hit_files.push(ch_norm.clone());
            }
        }
    }
    hit_files
}

fn quarantine_card_md(eid: &str, cards_md_dir: &Path, quarantine_dir: &Path) -> Result<(), String> {
    let md_name = format!("{eid}.md");
    let src_md = cards_md_dir.join(&md_name);
    if src_md.is_file() {
        fs::create_dir_all(quarantine_dir).map_err(|err| {
            format!(
                "Failed to create quarantine directory {}: {err}",
                quarantine_dir.display()
            )
        })?;
        move_file(&src_md, &quarantine_dir.join(&md_name))?;
    }
    Ok(())
}

struct StaleEvalContext<'a> {
    repo: &'a Path,
    head_sha: &'a str,
    dirty_files: &'a HashSet<String>,
    opts: &'a CheckStaleOptions,
    cards_md_dir: &'a Path,
    quarantine_dir: &'a Path,
}

fn evaluate_card_staleness(
    card: &mut crate::schema::EpisodeCard,
    ctx: &StaleEvalContext<'_>,
    diff_cache: &mut HashMap<String, HashSet<String>>,
) -> Result<(StaleCardDetail, bool, bool), String> {
    let base_sha: &str = if !card.git_sha.is_empty() {
        card.git_sha.as_str()
    } else if !card.lifecycle.last_verified_sha.is_empty() {
        card.lifecycle.last_verified_sha.as_str()
    } else {
        ""
    };

    let mut changed: BTreeSet<String> = ctx.dirty_files.iter().cloned().collect();
    if !base_sha.is_empty()
        && base_sha != "unknown"
        && ctx.head_sha != "unknown"
        && base_sha != ctx.head_sha
    {
        if !diff_cache.contains_key(base_sha) {
            let set = fetch_git_diff_files(ctx.repo, base_sha, ctx.head_sha);
            diff_cache.insert(base_sha.to_owned(), set);
        }
        if let Some(diff_set) = diff_cache.get(base_sha) {
            changed.extend(diff_set.iter().cloned());
        }
    }

    let hit_files = find_anchor_hits(&changed, card);
    let eid = card.episode_id.clone();
    let is_fresh;
    let was_quarantined;

    if !hit_files.is_empty() {
        card.lifecycle.status = if ctx.opts.quarantine {
            "QUARANTINED".to_owned()
        } else {
            "STALE_UNVERIFIED".to_owned()
        };
        card.lifecycle.stale_files = Some(hit_files.clone());
        is_fresh = false;
        was_quarantined = ctx.opts.quarantine;
        if ctx.opts.quarantine {
            quarantine_card_md(&eid, ctx.cards_md_dir, ctx.quarantine_dir)?;
        }
    } else if card.lifecycle.status != "QUARANTINED" {
        card.lifecycle.status = "FRESH".to_owned();
        card.lifecycle.stale_files = None;
        is_fresh = true;
        was_quarantined = false;
    } else {
        is_fresh = false;
        was_quarantined = false;
    }

    let detail = StaleCardDetail {
        episode_id: eid,
        base_sha: prefix_chars(base_sha, 8).to_owned(),
        head_sha: prefix_chars(ctx.head_sha, 8).to_owned(),
        status: card.lifecycle.status.clone(),
        stale_files: hit_files,
    };
    Ok((detail, is_fresh, was_quarantined))
}

/// Check Episode Cards in `memory_dir` against `git diff <card.git_sha>..HEAD`.
pub fn check_stale_cards(
    repo: &Path,
    memory_dir: &Path,
    opts: &CheckStaleOptions,
) -> Result<StaleReport, String> {
    let cards_path = memory_dir.join("episode_cards.jsonl");
    if !cards_path.is_file() {
        return Err(format!(
            "Episode cards file not found: {}",
            cards_path.display()
        ));
    }

    let mut cards = load_episode_cards(&cards_path)?;
    let head_sha = get_git_sha(Some(repo));

    let mut dirty_files: HashSet<String> = HashSet::new();
    if opts.include_dirty
        && let Ok(output) = Command::new("git")
            .arg("-C")
            .arg(repo)
            .args(["status", "--porcelain"])
            .output()
    {
        let stdout = String::from_utf8_lossy(&output.stdout);
        dirty_files.extend(
            stdout
                .lines()
                .filter_map(|line| line.get(3..))
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty()),
        );
    }

    let mut diff_cache: HashMap<String, HashSet<String>> = HashMap::new();
    let mut fresh_count = 0_usize;
    let mut stale_count = 0_usize;
    let mut quarantined_ids: Vec<String> = Vec::new();
    let mut details: Vec<StaleCardDetail> = Vec::with_capacity(cards.len());

    let cards_md_dir = memory_dir.join("memory_cards");
    let quarantine_dir = memory_dir.join("quarantine");

    let eval_ctx = StaleEvalContext {
        repo,
        head_sha: &head_sha,
        dirty_files: &dirty_files,
        opts,
        cards_md_dir: &cards_md_dir,
        quarantine_dir: &quarantine_dir,
    };

    for card in &mut cards {
        let (detail, is_fresh, was_quarantined) =
            evaluate_card_staleness(card, &eval_ctx, &mut diff_cache)?;
        if is_fresh {
            fresh_count += 1;
        } else {
            stale_count += 1;
        }
        if was_quarantined {
            quarantined_ids.push(detail.episode_id.clone());
        }
        details.push(detail);
    }

    if opts.write_back || opts.quarantine {
        save_episode_cards(&cards_path, &cards)?;
    }

    let mut reindexed = false;
    if opts.quarantine && !quarantined_ids.is_empty() {
        let mem_idx = memory_dir.join("memory-index");
        let gs_bin = resolve_gesearch_bin(opts.gesearch_bin.as_deref());
        if let Some(bin) = gs_bin
            && mem_idx.is_dir()
            && cards_md_dir.is_dir()
        {
            let has_remaining_md = fs::read_dir(&cards_md_dir)
                .ok()
                .map(|entries| {
                    entries
                        .flatten()
                        .any(|e| e.path().extension().and_then(|x| x.to_str()) == Some("md"))
                })
                .unwrap_or(false);
            if has_remaining_md {
                index_memory_with_gesearch(&cards_md_dir, &mem_idx, &bin)?;
                reindexed = true;
            } else {
                let _ = fs::remove_dir_all(&mem_idx);
            }
        }
    }

    Ok(StaleReport {
        repo: repo.to_string_lossy().into_owned(),
        memory_dir: memory_dir.to_string_lossy().into_owned(),
        head_sha,
        total_cards: cards.len(),
        fresh: fresh_count,
        stale: stale_count,
        quarantined: quarantined_ids,
        reindexed,
        cards: details,
    })
}
