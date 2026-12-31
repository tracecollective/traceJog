"""Tests for traceJog recall: pure-Python BM25+ fallback, score/budget gating, and gesearch."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest import mock

import pytest

from tracejog.cli import main
from tracejog.consolidate import consolidate_to_dir, resolve_gesearch_bin
from tracejog.recall import recall_memory
from tracejog.schema import render_episode_card_md, save_episode_cards


def _seed_memory_dir(mem_dir: Path) -> None:
    cards = [
        {
            "episode_id": "ep_01_audit_policy",
            "card_type": "scar",
            "repo": "syncctl",
            "category": "audit_policy",
            "git_sha": "abc12345deadbeef",
            "symptom": "reconcile: ERR_POLICY_DRIFT (missing SYNC_AUDIT_MODE strict_v2)",
            "avoid": "Running reconcile without SYNC_AUDIT_MODE=strict_v2 and SYNC_SALT=epoch2026.",
            "do": "SYNC_AUDIT_MODE=strict_v2 SYNC_SALT=epoch2026 syncctl reconcile --tz UTC",
            "proof": "Verified exit=0 across 3 prior errors.",
            "decoy_paths": ["configs/default.json"],
            "touched_files": ["syncctl/runtime/policy_table.py"],
            "error_tags": ["ERR_POLICY_DRIFT", "ERR_SALT_DRIFT"],
            "lifecycle": {"status": "FRESH", "last_verified_sha": "abc12345deadbeef"},
        },
        {
            "episode_id": "ep_02_wal_rollup",
            "card_type": "scar",
            "repo": "syncctl",
            "category": "wal_rollup",
            "git_sha": "abc12345deadbeef",
            "symptom": "rollup: ERR_LOCK_UNPROTECTED, ERR_ISOLATION_GUARD (WAL lock contention)",
            "avoid": "Default rollup invocation without strict lock and serializable isolation.",
            "do": "syncctl rollup --strict-lock --isolation serializable --chunk-size 16",
            "proof": "Verified exit=0 across 2 prior errors.",
            "decoy_paths": ["configs/batch_defaults.json"],
            "touched_files": ["syncctl/engine/wal_batch.py"],
            "error_tags": ["ERR_LOCK_UNPROTECTED", "ERR_ISOLATION_GUARD"],
            "lifecycle": {"status": "FRESH", "last_verified_sha": "abc12345deadbeef"},
        },
        {
            "episode_id": "ep_03_stale_card",
            "card_type": "scar",
            "repo": "syncctl",
            "category": "legacy_sign",
            "git_sha": "00000000deadbeef",
            "symptom": "sign: ERR_EPOCH_EXPIRED (obsolete signing epoch 2025Q1)",
            "avoid": "Using expired hmac-epoch 2025Q1.",
            "do": "syncctl sign --canonical-json --hmac-epoch 2026Q4",
            "proof": "Verified in old commit.",
            "decoy_paths": [],
            "touched_files": ["syncctl/crypto/epoch_table.py"],
            "error_tags": ["ERR_EPOCH_EXPIRED"],
            "lifecycle": {"status": "STALE_UNVERIFIED", "last_verified_sha": "00000000deadbeef"},
        },
    ]
    mem_dir.mkdir(parents=True, exist_ok=True)
    save_episode_cards(mem_dir / "episode_cards.jsonl", cards)
    md_dir = mem_dir / "memory_cards"
    md_dir.mkdir(parents=True, exist_ok=True)
    for c in cards:
        (md_dir / f"{c['episode_id']}.md").write_text(
            render_episode_card_md(c), encoding="utf-8"
        )


def test_bm25_fallback_recall_and_min_score_gate(tmp_path: Path) -> None:
    mem_dir = tmp_path / "mem"
    _seed_memory_dir(mem_dir)

    # Matching query clears min_score=2.0 and returns ep_01_audit_policy
    res = recall_memory(
        "ERR_POLICY_DRIFT SYNC_AUDIT_MODE reconcile",
        mem_dir,
        token_budget=300,
        min_score=2.0,
        backend="bm25",
    )
    assert res["backend"] == "bm25"
    assert len(res["hits"]) == 1
    assert res["hits"][0]["episode_id"] == "ep_01_audit_policy"
    assert res["hits"][0]["score"] >= 2.0
    assert res["total_tokens"] <= 300
    assert "SYMPTOM:" in res["rendered"]
    assert "DO:" in res["rendered"]

    # Completely unrelated query returns 0 hits (zero prefill tax)
    miss = recall_memory(
        "kubernetes helm ingress controller yaml",
        mem_dir,
        token_budget=300,
        min_score=2.0,
        backend="bm25",
    )
    assert miss["hits"] == []
    assert miss["total_tokens"] == 0
    assert miss["rendered"] == ""

    # High min_score gate suppresses weak matches
    gated = recall_memory(
        "reconcile",
        mem_dir,
        token_budget=300,
        min_score=99.0,
        backend="bm25",
    )
    assert gated["hits"] == []


def test_token_budget_strict_gating(tmp_path: Path) -> None:
    mem_dir = tmp_path / "mem"
    _seed_memory_dir(mem_dir)

    # Query matching both fresh cards, but budget allows only 1 card (~90-120 tok)
    res_one = recall_memory(
        "syncctl reconcile rollup ERR_POLICY_DRIFT ERR_LOCK_UNPROTECTED",
        mem_dir,
        token_budget=130,
        min_score=1.0,
        max_cards=2,
        backend="bm25",
    )
    assert len(res_one["hits"]) == 1
    assert res_one["total_tokens"] <= 130

    # Budget too small for any card returns 0 hits
    res_zero = recall_memory(
        "ERR_POLICY_DRIFT reconcile",
        mem_dir,
        token_budget=10,
        min_score=1.0,
        backend="bm25",
    )
    assert res_zero["hits"] == []
    assert res_zero["total_tokens"] == 0


def test_stale_cards_excluded_by_default(tmp_path: Path) -> None:
    mem_dir = tmp_path / "mem"
    _seed_memory_dir(mem_dir)

    res_fresh_only = recall_memory(
        "ERR_EPOCH_EXPIRED hmac-epoch sign",
        mem_dir,
        token_budget=300,
        min_score=1.0,
        backend="bm25",
        include_stale=False,
    )
    assert res_fresh_only["hits"] == []

    res_with_stale = recall_memory(
        "ERR_EPOCH_EXPIRED hmac-epoch sign",
        mem_dir,
        token_budget=300,
        min_score=1.0,
        backend="bm25",
        include_stale=True,
    )
    assert len(res_with_stale["hits"]) == 1
    assert res_with_stale["hits"][0]["episode_id"] == "ep_03_stale_card"


def test_gesearch_backend_mocked_and_cli_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mem_dir = tmp_path / "mem"
    _seed_memory_dir(mem_dir)
    idx_dir = mem_dir / "memory-index"
    idx_dir.mkdir()
    (idx_dir / "manifest.json").write_text("{}", encoding="utf-8")

    fake_bin = tmp_path / "gesearch"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")

    fake_payload = json.dumps(
        {
            "hits": [
                {"relpath": "ep_02_wal_rollup.md", "score": 6.42, "lane": "trace"},
                {"relpath": "ep_01_audit_policy.md", "score": 1.10, "lane": "trace"},
            ]
        }
    )

    with mock.patch("tracejog.recall.subprocess.run") as m_run:
        m_run.return_value = subprocess.CompletedProcess(
            args=["gesearch"], returncode=0, stdout=fake_payload, stderr=""
        )
        rc = main(
            [
                "recall",
                "ERR_LOCK_UNPROTECTED wal rollup",
                "--memory-dir",
                str(mem_dir),
                "--token-budget",
                "240",
                "--min-score",
                "2.0",
                "--backend",
                "gesearch",
                "--gesearch-bin",
                str(fake_bin),
                "--json",
            ]
        )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["backend"] == "gesearch"
    assert len(out["hits"]) == 1  # second hit (1.10) gated out by min_score=2.0
    assert out["hits"][0]["episode_id"] == "ep_02_wal_rollup"
    assert out["total_tokens"] <= 240


def test_live_gesearch_roundtrip_if_available(tmp_path: Path) -> None:
    gs_bin = resolve_gesearch_bin()
    if gs_bin is None:
        pytest.skip("gesearch/hysearch not available on PATH or TRACEJOG_GESEARCH_BIN")

    atif = tmp_path / "session1.atif.jsonl"
    traj = {
        "schema_version": "ATIF-v2.0",
        "session_id": "demo__wal_task",
        "extra": {"qid": "wal_task"},
        "steps": [
            {
                "step_id": 1,
                "tool_calls": [
                    {
                        "function_name": "syncctl",
                        "arguments": {
                            "command": "syncctl rollup",
                            "tools": ["syncctl"],
                            "exit_code": 1,
                        },
                    }
                ],
                "observation": {
                    "results": [{"content": "ERR_LOCK_UNPROTECTED: pass --strict-lock"}]
                },
            },
            {
                "step_id": 2,
                "tool_calls": [
                    {
                        "function_name": "syncctl",
                        "arguments": {
                            "command": "syncctl rollup --strict-lock --isolation serializable",
                            "tools": ["syncctl"],
                            "exit_code": 0,
                        },
                    }
                ],
                "observation": {"results": [{"content": "rollup ok"}]},
            },
        ],
    }
    atif.write_text(json.dumps(traj) + "\n", encoding="utf-8")
    out_dir = tmp_path / "mem"
    _, report = consolidate_to_dir([atif], out_dir, index_memory=True, gesearch_bin=gs_bin)
    assert report["cards_emitted"] == 1
    assert report["gesearch_memory_index"]["lane_counts"].get("trace") == 1

    res = recall_memory(
        "ERR_LOCK_UNPROTECTED strict-lock rollup",
        out_dir,
        token_budget=240,
        min_score=1.5,
        backend="gesearch",
        gesearch_bin=gs_bin,
    )
    assert res["backend"] == "gesearch"
    assert len(res["hits"]) == 1
    assert res["hits"][0]["episode_id"] == "ep_01_wal_task"


def test_error_tag_gating_isolates_matching_error_cards(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """ERR_TZ_DRIFT must pull only matching error_tag cards and never unrelated scars."""
    mem_dir = tmp_path / "mem_tz"
    cards = [
        {
            "episode_id": "ep_01_audit_env",
            "card_type": "scar",
            "repo": "syncctl",
            "category": "audit_env",
            "git_sha": "6fe75f5f",
            "symptom": "reconcile: ERR_AUDIT_MISSING, ERR_POLICY_DRIFT (runtime audit profile mismatch)",
            "avoid": "syncctl reconcile fixtures/sample.json --no-cache",
            "do": "SYNC_AUDIT_MODE=strict_v2 SYNC_SALT=epoch2026 syncctl reconcile <fixture.json>",
            "proof": "Verified exit=0 across 2 prior sessions.",
            "error_tags": ["ERR_AUDIT_MISSING", "ERR_POLICY_DRIFT"],
            "lifecycle": {"status": "FRESH", "last_verified_sha": "6fe75f5f"},
        },
        {
            "episode_id": "ep_02_cache_order",
            "card_type": "scar",
            "repo": "syncctl",
            "category": "cache_order",
            "git_sha": "6fe75f5f",
            "symptom": "reconcile: ERR_SNAPSHOT_MISSING, ERR_TZ_DRIFT (reconcile timezone local rejected; UTC required)",
            "avoid": "syncctl reconcile <fixture.json> --work-dir /tmp/<work_dir>",
            "do": "syncctl seed-cache --work-dir /tmp/<work_dir> --schema v2 --normalize-utc && syncctl reconcile <fixture.json> --tz UTC",
            "proof": "Verified exit=0 across 2 prior sessions.",
            "error_tags": ["ERR_SNAPSHOT_MISSING", "ERR_TZ_DRIFT"],
            "lifecycle": {"status": "FRESH", "last_verified_sha": "6fe75f5f"},
        },
        {
            "episode_id": "ep_05_bundle_sign",
            "card_type": "scar",
            "repo": "syncctl",
            "category": "bundle_sign",
            "git_sha": "6fe75f5f",
            "symptom": "sign: ERR_CANONICAL_FORMAT, ERR_EPOCH_EXPIRED (bundle signing requires --canonical-json)",
            "avoid": "syncctl sign <fixture.json>",
            "do": "syncctl sign <fixture.json> --canonical-json --strip-meta --hmac-epoch 2026Q4",
            "proof": "Verified exit=0 across 2 prior sessions.",
            "error_tags": ["ERR_CANONICAL_FORMAT", "ERR_EPOCH_EXPIRED"],
            "lifecycle": {"status": "FRESH", "last_verified_sha": "6fe75f5f"},
        },
        {
            "episode_id": "ep_06_json_parse",
            "card_type": "scar",
            "repo": "syncctl",
            "category": "json_parse",
            "git_sha": "6fe75f5f",
            "symptom": "reconcile: JSONDecodeError when fixture has trailing comma",
            "avoid": "Passing malformed JSON fixtures.",
            "do": "Validate fixture JSON before running reconcile.",
            "proof": "Verified exit=0.",
            "error_tags": ["JSONDecodeError"],
            "lifecycle": {"status": "FRESH", "last_verified_sha": "6fe75f5f"},
        },
    ]
    mem_dir.mkdir(parents=True, exist_ok=True)
    save_episode_cards(mem_dir / "episode_cards.jsonl", cards)

    # 1. Auto-detected ERR_TZ_DRIFT in query pulls ONLY ep_02, never ep_01 or ep_05
    res = recall_memory(
        "pipeline reconcile syncctl ERR_TZ_DRIFT: reconcile timezone 'local' rejected",
        mem_dir,
        token_budget=300,
        min_score=1.0,
        max_cards=2,
        backend="bm25",
    )
    assert res["error_tags"] == ["ERR_TZ_DRIFT"]
    hit_ids = [h["episode_id"] for h in res["hits"]]
    assert hit_ids == ["ep_02_cache_order"]
    assert "ep_01_audit_env" not in hit_ids
    assert "ep_05_bundle_sign" not in hit_ids

    # 2. Even if ep_02 is absent, ERR_TZ_DRIFT MUST return 0 hits rather than leaking ep_01
    mem_no_tz = tmp_path / "mem_no_tz"
    mem_no_tz.mkdir()
    save_episode_cards(
        mem_no_tz / "episode_cards.jsonl",
        [c for c in cards if c["episode_id"] != "ep_02_cache_order"],
    )
    res_empty = recall_memory(
        "reconcile syncctl runtime audit ERR_TZ_DRIFT",
        mem_no_tz,
        token_budget=300,
        min_score=0.1,
        max_cards=2,
        backend="bm25",
    )
    assert res_empty["hits"] == []
    assert res_empty["error_tags"] == ["ERR_TZ_DRIFT"]

    # 3. Explicit CLI `--error-tag ERR_TZ_DRIFT` works even when query omits the tag
    rc = main(
        [
            "recall",
            "reconcile timezone local rejected",
            "--memory-dir",
            str(mem_dir),
            "--error-tag",
            "ERR_TZ_DRIFT",
            "--min-score",
            "1.0",
            "--backend",
            "bm25",
            "--json",
        ]
    )
    assert rc == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["error_tags"] == ["ERR_TZ_DRIFT"]
    assert [h["episode_id"] for h in cli_out["hits"]] == ["ep_02_cache_order"]

    # 4. Explicit `--error-tag` with exception class name pulls matching exception card only
    res_exc = recall_memory(
        "reconcile fixture parse failure",
        mem_dir,
        error_tags=["JSONDecodeError"],
        min_score=0.5,
        backend="bm25",
    )
    assert [h["episode_id"] for h in res_exc["hits"]] == ["ep_06_json_parse"]

    # 5. gesearch backend also hard-gates out higher-scored mismatched error_tag cards
    idx_dir = mem_dir / "memory-index"
    idx_dir.mkdir()
    (idx_dir / "manifest.json").write_text("{}", encoding="utf-8")
    fake_bin = tmp_path / "gesearch"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_payload = json.dumps(
        {
            "hits": [
                {"relpath": "ep_01_audit_env.md", "score": 9.8, "lane": "trace"},
                {"relpath": "ep_05_bundle_sign.md", "score": 7.1, "lane": "trace"},
                {"relpath": "ep_02_cache_order.md", "score": 4.2, "lane": "trace"},
            ]
        }
    )
    with mock.patch("tracejog.recall.subprocess.run") as m_run:
        m_run.return_value = subprocess.CompletedProcess(
            args=["gesearch"], returncode=0, stdout=fake_payload, stderr=""
        )
        res_gs = recall_memory(
            "pipeline ERR_TZ_DRIFT: reconcile timezone 'local' rejected",
            mem_dir,
            min_score=2.0,
            max_cards=2,
            backend="gesearch",
            gesearch_bin=fake_bin,
        )
    assert [h["episode_id"] for h in res_gs["hits"]] == ["ep_02_cache_order"]
