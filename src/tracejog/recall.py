"""Score-gated episodic memory recall (`gesearch --lane memory` + pure-Python BM25+ fallback)."""

from __future__ import annotations

import json
import math
import re
import subprocess
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from tracejog.consolidate import resolve_gesearch_bin
from tracejog.schema import (
    card_status,
    est_tokens,
    is_card_fresh,
    load_episode_cards,
    render_episode_card_md,
)
from tracejog.triage import extract_error_tags

_RE_RAW_TOK = re.compile(r"[a-zA-Z0-9_./-]+")
_RE_SUB_TOK = re.compile(r"[a-zA-Z0-9]+")
_SUB_STOP: frozenset[str] = frozenset({"err", "src", "py", "ts", "js", "rs", "md", "json"})


def tokenize_for_bm25(text: str) -> list[str]:
    """Code- and path-aware tokenizer emitting both compound tokens and sub-tokens."""
    out: list[str] = []
    for raw in _RE_RAW_TOK.findall(text.lower()):
        tok = raw.strip(".-_/")
        if len(tok) < 2:
            continue
        out.append(tok)
        parts = _RE_SUB_TOK.findall(tok)
        if len(parts) > 1:
            for p in parts:
                if len(p) >= 2 and p not in _SUB_STOP:
                    out.append(p)
    return out


class BM25PlusIndex:
    """Zero-dependency pure-Python BM25+ ranker over Episode Cards."""

    def __init__(
        self,
        docs: list[tuple[str, str]],
        *,
        k1: float = 1.2,
        b: float = 0.75,
        delta: float = 0.5,
    ) -> None:
        self.k1 = k1
        self.b = b
        self.delta = delta
        self.doc_ids: list[str] = []
        self.doc_tf: list[Counter[str]] = []
        self.doc_lens: list[int] = []
        self.df: Counter[str] = Counter()

        for doc_id, text in docs:
            toks = tokenize_for_bm25(text)
            tf = Counter(toks)
            self.doc_ids.append(doc_id)
            self.doc_tf.append(tf)
            self.doc_lens.append(len(toks))
            for term in tf:
                self.df[term] += 1

        self.n_docs = len(self.doc_ids)
        self.avgdl = (sum(self.doc_lens) / self.n_docs) if self.n_docs else 1.0

    def _idf(self, term: str) -> float:
        df = self.df.get(term, 0)
        if df == 0:
            return 0.0
        if self.n_docs == 1:
            return 0.85
        # Standard BM25+ IDF (naturally downweights ubiquitous terms where df == N)
        return math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1.0)

    def search(self, query: str, top_k: int = 8) -> list[tuple[str, float]]:
        q_toks = list(dict.fromkeys(tokenize_for_bm25(query)))
        if not q_toks or self.n_docs == 0:
            return []

        scored: list[tuple[str, float]] = []
        for idx, doc_id in enumerate(self.doc_ids):
            tf_map = self.doc_tf[idx]
            dl = self.doc_lens[idx]
            denom_norm = self.k1 * (1.0 - self.b + self.b * (dl / max(1e-9, self.avgdl)))
            score = 0.0
            matched = 0
            for term in q_toks:
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                matched += 1
                idf = self._idf(term)
                score += idf * (((tf * (self.k1 + 1.0)) / (tf + denom_norm)) + self.delta)
            if matched > 0:
                scored.append((doc_id, round(score, 4)))

        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:top_k]


def _card_search_text(card: dict[str, Any]) -> str:
    parts = [
        str(card.get("episode_id", "")),
        str(card.get("category", "")),
        str(card.get("symptom", "")),
        str(card.get("avoid", "")),
        str(card.get("do", "")),
        str(card.get("proof", "")),
        " ".join(card.get("decoy_paths") or []),
        " ".join(card.get("touched_files") or []),
        " ".join(card.get("error_tags") or []),
    ]
    return "\n".join(p for p in parts if p)


def _search_gesearch(
    query: str,
    index_dir: Path,
    gesearch_bin: Path,
    top_k: int,
) -> list[tuple[str, float]]:
    cmd = [
        str(gesearch_bin),
        "bm25",
        query,
        "--index-dir",
        str(index_dir),
        "--lane",
        "memory",
        "-n",
        str(top_k),
        "--json",
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        timeout=15,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return []
    data = json.loads(proc.stdout)
    hits = data.get("hits") or data.get("results") or []
    out: list[tuple[str, float]] = []
    for h in hits:
        rel = str(h.get("relpath") or h.get("path") or "")
        stem = Path(rel).stem if rel else str(h.get("doc_id") or "")
        if not stem:
            continue
        out.append((stem, float(h.get("score") or 0.0)))
    return out


def _normalize_error_tag(tag: str) -> str:
    cleaned = tag.strip()
    if cleaned.upper().startswith("ERR_"):
        return cleaned.upper()
    return cleaned


def _resolve_required_error_tags(
    query: str,
    explicit_error_tags: Sequence[str] | None = None,
) -> list[str]:
    """Combine explicit `--error-tag` filters with auto-detected `ERR_*` tokens in `query`."""
    out: list[str] = []
    seen: set[str] = set()
    for raw in explicit_error_tags or ():
        tag = _normalize_error_tag(str(raw))
        if tag and tag not in seen:
            seen.add(tag)
            out.append(tag)
    for tag in extract_error_tags(query, include_exceptions=False):
        norm = _normalize_error_tag(tag)
        if norm and norm not in seen:
            seen.add(norm)
            out.append(norm)
    return out


def _card_error_tags(card: dict[str, Any]) -> set[str]:
    """Return normalized error tags for a card, falling back to symptom extraction if absent."""
    raw_tags = card.get("error_tags") or []
    if raw_tags:
        return {_normalize_error_tag(str(t)) for t in raw_tags if str(t).strip()}
    inferred = extract_error_tags(str(card.get("symptom") or ""), include_exceptions=True)
    return {_normalize_error_tag(t) for t in inferred}


def recall_memory(
    query: str,
    memory_dir: Path,
    *,
    token_budget: int = 300,
    min_score: float = 2.0,
    max_cards: int = 2,
    backend: str = "auto",
    include_stale: bool = False,
    error_tags: Sequence[str] | None = None,
    index_dir: Path | None = None,
    gesearch_bin: Path | str | None = None,
) -> dict[str, Any]:
    """Retrieve score-gated, budget-packed Episode Cards from `memory_dir`.

    Uses native `gesearch --lane memory` when available and indexed, with an automatic
    zero-dependency pure-Python BM25+ fallback. When explicit `error_tags` are passed
    or structured `ERR_*` tokens appear in `query`, enforces exact `error_tag`
    intersection so unrelated error scars are never surfaced.
    """
    t0 = time.perf_counter()
    required_error_tags = _resolve_required_error_tags(query, error_tags)
    required_tag_set = set(required_error_tags)
    cards_path = memory_dir / "episode_cards.jsonl"
    all_cards = load_episode_cards(cards_path)
    eligible: dict[str, dict[str, Any]] = {}
    for card in all_cards:
        if include_stale or is_card_fresh(card):
            eligible[card["episode_id"]] = card

    search_query = query.strip()
    if error_tags:
        extra_tags = [t for t in required_error_tags if t not in search_query]
        if extra_tags:
            search_query = f"{search_query} {' '.join(extra_tags)}".strip()

    if not search_query or not eligible:
        return {
            "query": query,
            "backend": "none" if not eligible else backend,
            "min_score": min_score,
            "token_budget": token_budget,
            "error_tags": required_error_tags,
            "hits": [],
            "total_tokens": 0,
            "rendered": "",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    resolved_idx = index_dir or (memory_dir / "memory-index")
    gs_bin = resolve_gesearch_bin(gesearch_bin)
    has_gs_index = (
        gs_bin is not None
        and resolved_idx.is_dir()
        and any(resolved_idx.iterdir())
    )

    search_top_k = max(10, len(eligible)) if required_tag_set else max(4, max_cards * 2)

    used_backend: str
    raw_hits: list[tuple[str, float]]
    if backend == "gesearch":
        if not has_gs_index or gs_bin is None:
            raise RuntimeError(
                f"gesearch backend requested but binary or memory index is unavailable "
                f"(binary={gs_bin}, index_dir={resolved_idx})."
            )
        used_backend = "gesearch"
        raw_hits = _search_gesearch(search_query, resolved_idx, gs_bin, top_k=search_top_k)
    elif backend == "bm25":
        used_backend = "bm25"
        bm25 = BM25PlusIndex([(eid, _card_search_text(c)) for eid, c in eligible.items()])
        raw_hits = bm25.search(search_query, top_k=search_top_k)
    elif backend == "auto":
        if has_gs_index and gs_bin is not None:
            used_backend = "gesearch"
            raw_hits = _search_gesearch(search_query, resolved_idx, gs_bin, top_k=search_top_k)
        else:
            used_backend = "bm25"
            bm25 = BM25PlusIndex([(eid, _card_search_text(c)) for eid, c in eligible.items()])
            raw_hits = bm25.search(search_query, top_k=search_top_k)
    else:
        raise ValueError(f"Unsupported backend {backend!r}; expected 'auto', 'gesearch', or 'bm25'.")

    packed: list[dict[str, Any]] = []
    rendered_blocks: list[str] = []
    used_tokens = 0
    seen_ids: set[str] = set()

    for eid, score in raw_hits:
        if score < min_score:
            continue
        if eid in seen_ids:
            continue
        card = eligible.get(eid)
        if card is None:
            continue
        if required_tag_set and not (_card_error_tags(card) & required_tag_set):
            continue
        md = render_episode_card_md(card, index_num=len(packed) + 1).rstrip("\n")
        toks = est_tokens(md)
        if used_tokens + toks > token_budget:
            continue
        seen_ids.add(eid)
        used_tokens += toks
        rendered_blocks.append(md)
        packed.append(
            {
                "episode_id": eid,
                "score": round(score, 4),
                "est_tokens": toks,
                "status": card_status(card),
                "rendered": md,
                "card": card,
            }
        )
        if len(packed) >= max_cards:
            break

    rendered_out = "\n".join(rendered_blocks) + ("\n" if rendered_blocks else "")
    return {
        "query": query,
        "backend": used_backend,
        "min_score": min_score,
        "token_budget": token_budget,
        "error_tags": required_error_tags,
        "hits": packed,
        "total_tokens": used_tokens,
        "rendered": rendered_out,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }
