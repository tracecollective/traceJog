# traceJog (`tracejog`)

**Offline sleep-consolidation and score-gated episodic memory for coding agents — compiled as a single, zero-runtime-dependency Pure-Rust binary.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Pure Rust](https://img.shields.io/badge/rust-pure%20safe-orange.svg)](#installation)
[![Zero Runtime Dependencies](https://img.shields.io/badge/runtime-single%20binary-brightgreen.svg)](#installation)

Raw agent execution traces (ATIF v2.0) are **50–500 KB** (12k–125k tokens) — too large to put directly in an agent's context window. Unconditional static summaries waste tokens on easy tasks, and unversioned memory notes go stale as soon as the codebase changes.

**`traceJog`** turns past agent friction into compact, version-pinned memory cards that only fire when relevant:

1. **Fast Local Span Triage:** Filters routine trace noise locally in microseconds at **$0 LLM cost** (`shell_error`, `empty_search`, `decoy_hit`, `retry_thrash`).
2. **Compact Episode Cards (~90 tokens):** Distills friction-to-recovery spans into `SYMPTOM / AVOID / DO / PROOF` cards anchored to `git_sha`, `error_tags`, and exact `decoy_paths` (broad directory prefixes like `src/` are rejected fail-closed).
3. **Score- & Budget-Gated Recall (`<= 240–300 tok`):** Returns only fresh cards that clear `--min-score` and match any detected `ERR_*` error tags, strictly within `--token-budget`. Unrelated queries return `hits=0` for **zero prefill tax**.
4. **Git-Diff Staleness & Quarantine:** Runs `git diff <card.git_sha>..HEAD` to flag or quarantine cards whose anchored files changed, preventing stale-memory drift.

---

## Standalone & Ecosystem Fit

`traceJog` ships as a **single native Pure-Rust binary** (`#![forbid(unsafe_code)]`, zero Python runtime, only `git` needed for staleness/SHA checks) and works completely standalone out of the box with its built-in pure-Rust BM25+ ranker.

It also pairs seamlessly with two optional companion tools:

- **[`trace-collector`](https://github.com/tracecollective/trace-collector):** Captures coding-agent sessions as ATIF v2.0 (`.atif.jsonl`) trace logs, which `tracejog consolidate` ingests directly. You can also feed any tool's ATIF v2.0 JSONL traces.
- **[`geSearch`](https://github.com/tracecollective/geSearch):** If `gesearch` is on `PATH` (or set via `TRACEJOG_GESEARCH_BIN`), `tracejog consolidate` automatically indexes Episode Cards into `gesearch --lane memory` and `tracejog recall` queries that index natively. If `gesearch` is not installed, `traceJog` transparently uses its built-in pure-Rust BM25+ engine.

---

## 60-Second Quickstart

### 1. Install

Works natively on **macOS (Apple Silicon & Intel)** and **Linux (`x86_64` & `arm64`)**:

```bash
# Recommended one-liner (SHA-256 verified release binary)
curl -fsSL https://raw.githubusercontent.com/tracecollective/traceJog/main/install.sh | sh

# Or build from source with Cargo
cargo install --path .
```

### 2. Run the full loop on the included sample trace

```bash
# 1. Consolidate an ATIF v2.0 trace into compact ~90-token Episode Cards
tracejog consolidate examples/sample_session.atif.jsonl \
  --out .tracejog/memory \
  --repo .

# 2. Score-gated recall (uses gesearch --lane memory if installed, else built-in BM25+)
tracejog recall "ERR_LOCK_UNPROTECTED rollup" \
  --memory-dir .tracejog/memory \
  --token-budget 240 \
  --min-score 2.0

# 3. Check for cards invalidated by newer git commits and quarantine any stale ones
tracejog check-stale . \
  --memory-dir .tracejog/memory \
  --quarantine

# 4. Inspect runtime, companion tools, and memory health
tracejog doctor --memory-dir .tracejog/memory
```

---

## Episode Card Format

Each consolidated Episode Card is ~90 tokens and structured for fast scanning by both humans and coding agents:

```text
--- [M1] SCAR ep_02_wal_rollup [verified@a1b2c3d4 | FRESH] ---
SYMPTOM: wal_rollup: ERR_LOCK_UNPROTECTED, ERR_ISOLATION_GUARD (pass --strict-lock before rolling up WAL segments)
AVOID:   Unconfigured/failed invocation (syncctl rollup)
DO:      syncctl rollup --strict-lock --isolation serializable
PROOF:   Distilled from 2 friction spans across 1 session(s).
```

Cards are persisted in `.tracejog/memory/episode_cards.jsonl` (structured metadata + `git_sha`, `error_tags`, `touched_files`, `decoy_paths`, `lifecycle`) and rendered to `.tracejog/memory/memory_cards/*.md`.

---

## CLI Reference

### `tracejog consolidate`
Ingests one or more ATIF v2.0 `.atif.jsonl` trace files, runs local span triage, emits Episode Cards, and optionally indexes them into `gesearch --lane memory`.

```bash
tracejog consolidate traces/*.atif.jsonl \
  --out .tracejog/memory \
  --repo /path/to/repo \
  --min-friction 1 \
  --json
```

Key flags:
- `--out, -o <dir>`: Output directory (`episode_cards.jsonl`, `memory_cards/*.md`, `consolidation_report.json`, and optional `memory-index/`).
- `--repo <path>`: Git repository used to stamp `git_sha` on emitted cards.
- `--repo-name <name>`: Repository label stored in Episode Cards (defaults to `--repo` basename).
- `--min-friction <N>`: Minimum friction spans per category required to emit a card (default: `1`).
- `--split-manifest <json>`: Optional allow/forbid task-ID manifest (`{"train_qids": [...], "eval_qids": [...]}`) to guard against held-out leakage during evaluations (`--filter-allowlist` skips forbidden IDs instead of erroring).
- `--seed-cards <jsonl>`: Optional seed Episode Cards JSONL to enrich with triage stats and `git_sha`.
- `--decoy-pattern <suffix>`: Additional exact file path or suffix to flag as a decoy hit during triage (repeatable).
- `--no-index-memory`: Skip `gesearch` indexing (pure-Rust BM25+ recall still works immediately).

### `tracejog recall`
Retrieves fresh, score-gated Episode Cards packed strictly within `--token-budget`.

```bash
tracejog recall "ERR_LOCK_UNPROTECTED rollup" \
  --memory-dir .tracejog/memory \
  --token-budget 240 \
  --min-score 2.0 \
  --json
```

Key flags:
- `--token-budget <N>`: Maximum rendered tokens returned (default: `300`; use `240` for compact reactive nudges).
- `--min-score <float>`: Minimum BM25+ relevance threshold (default: `2.0`). Unrelated queries return `hits=0`.
- `--max-cards <N>`: Maximum cards returned per query (default: `2`).
- `--error-tag <TAG>`: Enforce exact `error_tag` match (repeatable; `ERR_*` tokens in the query are also auto-detected).
- `--backend auto|gesearch|bm25`: Uses `gesearch --lane memory` when indexed, falling back to pure-Rust BM25+.
- `--include-stale`: Include `STALE_UNVERIFIED` / `QUARANTINED` cards (excluded by default).

### `tracejog check-stale`
Runs `git diff --name-only <card.git_sha>..HEAD` in `<repo>` and flags any Episode Card whose anchored `touched_files` or `decoy_paths` changed.

```bash
tracejog check-stale /path/to/repo --memory-dir .tracejog/memory --quarantine --json
```

When `--quarantine` is passed:
- Marks affected cards `QUARANTINED` in `episode_cards.jsonl` with `stale_files`.
- Moves their `.md` files from `memory_cards/` to `quarantine/`.
- Re-indexes `memory-index/` if `gesearch` is present.
- Immediately excludes quarantined cards from `tracejog recall`.

Pass `--include-dirty` to also treat uncommitted working-tree edits as staleness triggers, or `--write-back` to persist `STALE_UNVERIFIED` statuses without quarantining.

### `tracejog doctor`
Checks native runtime, `git`, optional companion tools (`trace-collector`, `gesearch`), and optional `--memory-dir` health in human-readable or `--json` mode.

```bash
tracejog doctor --memory-dir .tracejog/memory
```

---

## Development & Contributing

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo build --release
```

Enable the repository's pre-commit hooks (runs `gitleaks protect --staged` and `./scripts/check-public-hygiene.sh`):

```bash
git config core.hooksPath .githooks
```

See [SECURITY.md](SECURITY.md) for privacy guidance on local trace files and vulnerability reporting.

## License

MIT License — see [LICENSE](LICENSE).
