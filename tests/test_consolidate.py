"""Tests for traceJog consolidation, sub-90us span triage, and zero-leakage guards."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from tracejog.cli import main
from tracejog.consolidate import consolidate_atif_files, consolidate_to_dir, get_git_sha
from tracejog.schema import validate_no_broad_decoy_paths
from tracejog.triage import load_split_manifest, triage_span_fast


def _make_traj(qid: str, steps: list[dict]) -> dict:
    return {
        "schema_version": "ATIF-v2.0",
        "session_id": f"demo__run__{qid}",
        "extra": {"qid": qid},
        "steps": steps,
    }


def _cmd_step(step_id: int, cmd: str, tools: list[str], ec: int, out: str) -> dict:
    return {
        "step_id": step_id,
        "source": "agent",
        "tool_calls": [
            {
                "tool_call_id": f"call_{step_id}",
                "function_name": tools[0],
                "arguments": {
                    "command": cmd,
                    "tools": tools,
                    "exit_code": ec,
                    "output_chars": len(out),
                },
            }
        ],
        "observation": {"results": [{"source_call_id": f"call_{step_id}", "content": out}]},
        "extra": {"exit_code": ec, "output_chars": len(out), "tools": tools},
    }


def test_zero_leakage_strict_reject_and_allowlist_filter(tmp_path: Path) -> None:
    manifest = tmp_path / "split.json"
    manifest.write_text(
        json.dumps(
            {
                "train_qids": ["task_train_001"],
                "eval_qids": ["task_eval_002"],
            }
        ),
        encoding="utf-8",
    )
    atif = tmp_path / "mixed.atif.jsonl"
    traj_eval = _make_traj(
        "task_eval_002",
        [_cmd_step(1, "cat src/missing.py", ["cat"], 1, "No such file or directory")],
    )
    atif.write_text(json.dumps(traj_eval) + "\n", encoding="utf-8")

    allow, forbid = load_split_manifest(manifest)
    with pytest.raises(ValueError, match="LEAKAGE_DETECTED"):
        consolidate_atif_files(
            [atif], allow_qids=allow, forbid_qids=forbid, filter_allowlist=False
        )

    cards, report = consolidate_atif_files(
        [atif], allow_qids=allow, forbid_qids=forbid, filter_allowlist=True
    )
    assert cards == []
    assert report["ingested_trajectories"] == 0
    assert report["leakage_audit"]["heldout_seen"] == 1
    assert report["leakage_audit"]["heldout_ingested"] == 0
    assert report["leakage_audit"]["zero_heldout_leakage"] is True


def test_split_manifest_overlap_rejected(tmp_path: Path) -> None:
    manifest = tmp_path / "bad_split.json"
    manifest.write_text(
        json.dumps({"train_qids": ["q1"], "eval_qids": ["q1"]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="overlap"):
        load_split_manifest(manifest)


def test_broad_decoy_prefix_guard() -> None:
    with pytest.raises(ValueError, match="Broad module prefix forbidden"):
        validate_no_broad_decoy_paths(
            [{"episode_id": "ep_bad", "decoy_paths": ["src/auto-reply/"]}]
        )
    validate_no_broad_decoy_paths(
        [{"episode_id": "ep_good", "decoy_paths": ["src/flows/doctor-core-checks.ts"]}]
    )


def test_triage_span_fast_categories() -> None:
    # 1. Shell error
    s_err = triage_span_fast(
        session_id="s1",
        qid="q1",
        step_id=1,
        command="billing-cli settle --currency GBP",
        tools=["billing-cli"],
        exit_code=2,
        output_chars=64,
        preview="ERR_FX_ROUNDING: non-USD requires --rounding bankers_half_even",
        prev_search_cmds=[],
        consecutive_searches=0,
    )
    assert s_err.label == "shell_error"

    # 2. Empty search
    s_empty = triage_span_fast(
        session_id="s1",
        qid="q1",
        step_id=2,
        command="rg nonexistent_symbol src/",
        tools=["rg"],
        exit_code=1,
        output_chars=0,
        preview="",
        prev_search_cmds=[],
        consecutive_searches=0,
    )
    assert s_empty.label == "empty_search"

    # 3. Decoy hit
    s_decoy = triage_span_fast(
        session_id="s1",
        qid="q1",
        step_id=3,
        command="rg cron src/",
        tools=["rg"],
        exit_code=0,
        output_chars=120,
        preview="src/cron/service.test-helpers.ts:14: export function mockCron()",
        prev_search_cmds=[],
        consecutive_searches=0,
    )
    assert s_decoy.label == "decoy_hit"
    assert "src/cron/service.test-helpers.ts" in s_decoy.matched_paths

    # 4. Retry thrash
    s_thrash = triage_span_fast(
        session_id="s1",
        qid="q1",
        step_id=4,
        command="rg cron service runner src/",
        tools=["rg"],
        exit_code=0,
        output_chars=250,
        preview="src/cron/runner.ts:10: run()",
        prev_search_cmds=["rg cron service runner src/"],
        consecutive_searches=1,
    )
    assert s_thrash.label == "retry_thrash"

    # 5. Clean span
    s_clean = triage_span_fast(
        session_id="s1",
        qid="q1",
        step_id=5,
        command="sed -n '1,30p' src/cron/runner.ts",
        tools=["sed"],
        exit_code=0,
        output_chars=400,
        preview="export function runCron() { return true; }",
        prev_search_cmds=[],
        consecutive_searches=0,
    )
    assert s_clean.label == "none"


def test_min_friction_and_cli_consolidate(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@example.com"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Test"], check=True)
    (repo / "app.py").write_text("print('ok')\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "init"], check=True)
    head_sha = get_git_sha(repo)

    atif = tmp_path / "train.atif.jsonl"
    t1 = _make_traj(
        "s1_reconcile",
        [
            _cmd_step(1, "app reconcile", ["app"], 1, "ERR_SNAPSHOT_MISSING: run seed-cache first"),
            _cmd_step(2, "app seed-cache --schema v2 && app reconcile --tz UTC", ["app"], 0, "ok"),
        ],
    )
    t2 = _make_traj(
        "s1_rollup",
        [
            _cmd_step(1, "app rollup", ["app"], 1, "ERR_LOCK_UNPROTECTED: pass --strict-lock"),
            _cmd_step(2, "app rollup --strict-lock", ["app"], 1, "ERR_ISOLATION_GUARD: pass --isolation serializable"),
            _cmd_step(3, "app rollup --strict-lock --isolation serializable", ["app"], 0, "ok"),
        ],
    )
    atif.write_text(json.dumps(t1) + "\n" + json.dumps(t2) + "\n", encoding="utf-8")

    out_dir = tmp_path / "mem_out"
    rc = main(
        [
            "consolidate",
            str(atif),
            "--out",
            str(out_dir),
            "--repo",
            str(repo),
            "--min-friction",
            "2",
            "--no-index-memory",
            "--json",
        ]
    )
    assert rc == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["cards_emitted"] == 1  # only s1_rollup had >= 2 friction spans
    assert rep["git_sha"] == head_sha
    assert rep["triage_stats"]["triage_us_per_span"] < 500.0
    assert (out_dir / "episode_cards.jsonl").is_file()
    assert len(list((out_dir / "memory_cards").glob("*.md"))) == 1


def test_consolidate_extracts_err_codes_and_exception_classes(tmp_path: Path) -> None:
    atif = tmp_path / "exc.atif.jsonl"
    traj = _make_traj(
        "s1_exc_case",
        [
            _cmd_step(
                1,
                "python3 run.py",
                ["python3"],
                1,
                "Traceback (most recent call last):\n  File 'run.py', line 4\n"
                "FileNotFoundError: ERR_TZ_DRIFT missing tzdata; raised ValueError",
            ),
            _cmd_step(2, "python3 run.py --tz UTC", ["python3"], 0, "ok"),
        ],
    )
    atif.write_text(json.dumps(traj) + "\n", encoding="utf-8")
    cards, _ = consolidate_atif_files([atif], min_friction=1)
    assert len(cards) == 1
    assert cards[0]["error_tags"] == ["ERR_TZ_DRIFT", "FileNotFoundError", "ValueError"]
