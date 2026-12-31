"""Tests for `tracejog check-stale` (git diff + quarantine) and `tracejog doctor`."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from tracejog.cli import main
from tracejog.consolidate import get_git_sha
from tracejog.recall import recall_memory
from tracejog.schema import load_episode_cards, render_episode_card_md, save_episode_cards


def _init_git_repo(repo: Path) -> str:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@example.com"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Test"], check=True)
    (repo / "src").mkdir()
    (repo / "src" / "alpha.py").write_text("ALPHA = 1\n", encoding="utf-8")
    (repo / "src" / "beta.py").write_text("BETA = 2\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "initial"], check=True)
    return get_git_sha(repo)


def _write_two_cards(mem_dir: Path, sha: str) -> None:
    cards = [
        {
            "episode_id": "ep_alpha",
            "card_type": "scar",
            "repo": "demo",
            "category": "alpha",
            "git_sha": sha,
            "symptom": "alpha: ERR_ALPHA_DRIFT (missing env flag)",
            "avoid": "Calling alpha without ALPHA_STRICT=1.",
            "do": "ALPHA_STRICT=1 python src/alpha.py",
            "proof": "Verified exit=0.",
            "decoy_paths": [],
            "touched_files": ["src/alpha.py"],
            "lifecycle": {"status": "FRESH", "last_verified_sha": sha},
        },
        {
            "episode_id": "ep_beta",
            "card_type": "scar",
            "repo": "demo",
            "category": "beta",
            "git_sha": sha,
            "symptom": "beta: ERR_BETA_LOCK (missing lock flag)",
            "avoid": "Calling beta without --lock.",
            "do": "python src/beta.py --lock",
            "proof": "Verified exit=0.",
            "decoy_paths": [],
            "touched_files": ["src/beta.py"],
            "lifecycle": {"status": "FRESH", "last_verified_sha": sha},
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


def test_check_stale_and_quarantine_flow(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = tmp_path / "repo"
    sha1 = _init_git_repo(repo)
    mem_dir = tmp_path / "memory"
    _write_two_cards(mem_dir, sha1)

    # 1. At base SHA, both cards are FRESH
    rc = main(["check-stale", str(repo), "--memory-dir", str(mem_dir), "--json"])
    assert rc == 0
    r1 = json.loads(capsys.readouterr().out)
    assert r1["fresh"] == 2
    assert r1["stale"] == 0

    # 2. Modify src/alpha.py and commit -> ep_alpha becomes stale, ep_beta stays fresh
    (repo / "src" / "alpha.py").write_text("ALPHA = 42\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "src/alpha.py"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "update alpha"], check=True)

    rc = main(
        [
            "check-stale",
            str(repo),
            "--memory-dir",
            str(mem_dir),
            "--quarantine",
            "--json",
        ]
    )
    assert rc == 0
    r2 = json.loads(capsys.readouterr().out)
    assert r2["fresh"] == 1
    assert r2["stale"] == 1
    assert r2["quarantined"] == ["ep_alpha"]

    # Verify quarantined card was moved to quarantine/ and excluded from recall
    assert not (mem_dir / "memory_cards" / "ep_alpha.md").exists()
    assert (mem_dir / "quarantine" / "ep_alpha.md").is_file()
    assert (mem_dir / "memory_cards" / "ep_beta.md").is_file()

    persisted = {c["episode_id"]: c for c in load_episode_cards(mem_dir / "episode_cards.jsonl")}
    assert persisted["ep_alpha"]["lifecycle"]["status"] == "QUARANTINED"
    assert persisted["ep_alpha"]["lifecycle"]["stale_files"] == ["src/alpha.py"]
    assert persisted["ep_beta"]["lifecycle"]["status"] == "FRESH"

    # Recall must NOT return quarantined ep_alpha, but still returns fresh ep_beta
    rec_alpha = recall_memory("ERR_ALPHA_DRIFT alpha", mem_dir, backend="bm25", min_score=1.0)
    assert rec_alpha["hits"] == []

    rec_beta = recall_memory("ERR_BETA_LOCK beta", mem_dir, backend="bm25", min_score=1.0)
    assert len(rec_beta["hits"]) == 1
    assert rec_beta["hits"][0]["episode_id"] == "ep_beta"


def test_check_stale_include_dirty(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = tmp_path / "repo"
    sha1 = _init_git_repo(repo)
    mem_dir = tmp_path / "memory"
    _write_two_cards(mem_dir, sha1)

    # Uncommitted edit to src/beta.py
    (repo / "src" / "beta.py").write_text("BETA = 99\n", encoding="utf-8")

    rc = main(
        [
            "check-stale",
            str(repo),
            "--memory-dir",
            str(mem_dir),
            "--include-dirty",
            "--json",
        ]
    )
    assert rc == 0
    res = json.loads(capsys.readouterr().out)
    assert res["stale"] == 1
    by_id = {c["episode_id"]: c for c in res["cards"]}
    assert by_id["ep_beta"]["status"] == "STALE_UNVERIFIED"
    assert by_id["ep_beta"]["stale_files"] == ["src/beta.py"]


def test_doctor_cli_human_and_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = tmp_path / "repo"
    sha1 = _init_git_repo(repo)
    mem_dir = tmp_path / "memory"
    _write_two_cards(mem_dir, sha1)

    rc = main(["doctor", "--memory-dir", str(mem_dir), "--json"])
    assert rc == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["ok"] is True
    assert rep["checks"]["git"]["ok"] is True
    assert rep["checks"]["memory"]["total_cards"] == 2
    assert rep["checks"]["memory"]["status_counts"]["FRESH"] == 2

    rc_human = main(["doctor", "--memory-dir", str(mem_dir)])
    assert rc_human == 0
    out_human = capsys.readouterr().out
    assert "traceJog doctor: OK" in out_human
    assert "cards=2" in out_human
