"""Episode Card schema, rendering, validation, and JSONL persistence."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Broad directory prefixes explicitly forbidden as decoy triggers (prevents over-blocking)
FORBIDDEN_BROAD_PREFIXES: frozenset[str] = frozenset(
    {
        "src/",
        "lib/",
        "pkg/",
        "app/",
        "packages/",
        "extensions/",
        "crates/",
        "tests/",
        "docs/",
    }
)

ACTIVE_STATUSES: frozenset[str] = frozenset({"FRESH", "active"})


@dataclass
class TriagedSpan:
    """Result of sub-90us deterministic/structural span triage."""

    session_id: str
    qid: str
    step_id: int
    command: str
    tools: list[str]
    exit_code: int
    output_chars: int
    preview: str
    label: str  # "none" | "shell_error" | "empty_search" | "retry_thrash" | "decoy_hit"
    rule: str
    confidence: float
    matched_paths: list[str] = field(default_factory=list)


@dataclass
class EpisodeCard:
    """Compact ~90-token SYMPTOM / AVOID / DO / PROOF episodic memory card."""

    episode_id: str
    symptom: str
    avoid: str
    do: str
    proof: str
    card_type: str = "scar"
    repo: str = "default"
    category: str = "general"
    git_sha: str = "unknown"
    decoy_paths: list[str] = field(default_factory=list)
    missing_paths: list[str] = field(default_factory=list)
    touched_files: list[str] = field(default_factory=list)
    error_tags: list[str] = field(default_factory=list)
    source_split: str = "train"
    lifecycle: dict[str, Any] = field(
        default_factory=lambda: {"status": "FRESH", "last_verified_sha": "unknown"}
    )
    est_tokens: int = 0

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "episode_id": self.episode_id,
            "card_type": self.card_type,
            "repo": self.repo,
            "category": self.category,
            "source_split": self.source_split,
            "git_sha": self.git_sha,
            "symptom": self.symptom,
            "avoid": self.avoid,
            "do": self.do,
            "proof": self.proof,
            "decoy_paths": list(self.decoy_paths),
            "missing_paths": list(self.missing_paths),
            "touched_files": list(self.touched_files),
            "error_tags": list(self.error_tags),
            "lifecycle": dict(self.lifecycle),
        }
        d["est_tokens"] = self.est_tokens or est_tokens(render_episode_card_md(d))
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EpisodeCard:
        return cls(
            episode_id=str(data["episode_id"]),
            symptom=str(data.get("symptom", "")),
            avoid=str(data.get("avoid", "")),
            do=str(data.get("do", "")),
            proof=str(data.get("proof", "")),
            card_type=str(data.get("card_type", "scar")),
            repo=str(data.get("repo", "default")),
            category=str(data.get("category", "general")),
            git_sha=str(data.get("git_sha", "unknown")),
            decoy_paths=list(data.get("decoy_paths") or []),
            missing_paths=list(data.get("missing_paths") or []),
            touched_files=list(data.get("touched_files") or []),
            error_tags=list(data.get("error_tags") or []),
            source_split=str(data.get("source_split", "train")),
            lifecycle=dict(data.get("lifecycle") or {"status": "FRESH"}),
            est_tokens=int(data.get("est_tokens") or 0),
        )


def est_tokens(text: str) -> int:
    """Fast ~4-chars/token estimator for strict token-budget packing."""
    return max(1, (len(text) + 3) // 4)


def card_status(card: dict[str, Any]) -> str:
    return str((card.get("lifecycle") or {}).get("status", "FRESH"))


def is_card_fresh(card: dict[str, Any]) -> bool:
    return card_status(card) in ACTIVE_STATUSES


def render_episode_card_md(card: dict[str, Any], *, index_num: int | None = None) -> str:
    """Render a compact ~90-token SYMPTOM / AVOID / DO / PROOF card."""
    eid = card["episode_id"]
    ctype = str(card.get("card_type") or "scar").upper()
    sha = str(card.get("git_sha") or "unknown")[:8]
    status = card_status(card)
    decoys = ", ".join(card.get("decoy_paths") or [])
    prefix = f"[M{index_num}] " if index_num is not None else ""
    lines = [
        f"--- {prefix}{ctype} {eid} [verified@{sha} | {status}] ---",
        f"SYMPTOM: {card['symptom']}",
        f"AVOID:   {card['avoid']}",
        f"DO:      {card['do']}",
        f"PROOF:   {card['proof']}",
    ]
    if decoys:
        lines.append(f"DECOYS:  {decoys}")
    return "\n".join(lines) + "\n"


def validate_no_broad_decoy_paths(cards: list[dict[str, Any]]) -> None:
    """Fail-closed guard: decoy_paths must NEVER contain broad directory prefixes."""
    for card in cards:
        eid = card.get("episode_id", "<unknown>")
        for dp in card.get("decoy_paths") or []:
            norm = dp.strip()
            if not norm:
                continue
            if norm in FORBIDDEN_BROAD_PREFIXES or (norm.endswith("/") and norm.count("/") <= 2):
                raise ValueError(
                    f"Broad module prefix forbidden in decoy_paths for {eid}: {dp!r}. "
                    "Use exact file paths or specific file suffixes instead."
                )


def load_episode_cards(path: Path) -> list[dict[str, Any]]:
    """Load Episode Cards from a JSONL file."""
    if not path.is_file():
        return []
    cards: list[dict[str, Any]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        cards.append(json.loads(line))
    return cards


def save_episode_cards(path: Path, cards: list[dict[str, Any]]) -> None:
    """Write Episode Cards to a JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "\n".join(json.dumps(c, ensure_ascii=False) for c in cards)
    path.write_text(body + ("\n" if cards else ""), encoding="utf-8")
