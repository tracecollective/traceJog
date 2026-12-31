"""Fast sub-90us local span-triage filter for ATIF v2.0 trajectories."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable

from tracejog.schema import TriagedSpan

# Precompiled regexes for sub-90us span triage
RE_WORD_TOK = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]{2,}")
RE_FILE_PATH = re.compile(
    r"(?:^|[\s:'\"(])([a-zA-Z0-9_./-]+\.(?:py|ts|tsx|js|jsx|rs|go|java|rb|c|cc|cpp|h|hpp|json|yaml|yml|toml|md|sh))(?::\d+)?"
)
RE_ENOENT_PATH = re.compile(
    r"(?:cannot access|No such file or directory|open|stat)[:\s'\"]*([a-zA-Z0-9_./-]+)",
    re.IGNORECASE,
)
RE_EMPTY_SEARCH_HINT = re.compile(r"\b0\s+(?:ranked\s+)?hits\b", re.IGNORECASE)
RE_TEST_FILE = re.compile(
    r"(?:\.test\.|\.spec\.|\.test-helpers\.|\.test-fixtures\.|\.cases\.|__tests__/|/tests?/)",
    re.IGNORECASE,
)
RE_ERR_TAG = re.compile(r"\b(ERR_[A-Z0-9_]+)\b(?::\s*([^\n|]+))?")
RE_EXC_CLASS = re.compile(r"\b([A-Z][A-Za-z0-9]*(?:Error|Exception|Fault))\b")


def extract_error_tags(text: str, *, include_exceptions: bool = True) -> list[str]:
    """Extract structured `ERR_*` codes and (optionally) exception class names in order."""
    if not text:
        return []
    tags: list[str] = []
    seen: set[str] = set()
    for tag, _ in RE_ERR_TAG.findall(text):
        if tag not in seen:
            seen.add(tag)
            tags.append(tag)
    if include_exceptions:
        for exc in RE_EXC_CLASS.findall(text):
            if exc not in seen:
                seen.add(exc)
                tags.append(exc)
    return tags

SEARCH_TOOLS: frozenset[str] = frozenset(
    {"rg", "grep", "egrep", "fgrep", "ag", "ack", "fd", "hsearch", "hysearch", "gesearch"}
)

HARD_ERR_SUBSTRS: tuple[str, ...] = (
    "no such file or directory",
    "enoent",
    "command not found",
    "cannot access",
    "unrecognized option",
    "syntaxerror",
    "traceback (most recent call last)",
    "unexpected argument",
    "unknown flag",
    "invalid option",
    "permission denied",
    "is a directory",
)

# Generic, repo-agnostic decoy file suffix patterns (NEVER broad directory prefixes)
DEFAULT_DECOY_PATTERNS: tuple[str, ...] = (
    ".test-helpers.ts",
    ".test-fixtures.ts",
    ".cases.ts",
    ".test-helpers.js",
    ".test-fixtures.js",
    "_test_helpers.py",
    "_fixtures.py",
)


def is_search_tool(tools: Iterable[str]) -> bool:
    return bool(set(tools) & SEARCH_TOOLS)


def _has_hard_err(preview: str) -> bool:
    if not preview:
        return False
    head = preview[:512].lower()
    for needle in HARD_ERR_SUBSTRS:
        if needle in head:
            return True
    return False


def _match_decoy_paths(preview: str, decoy_patterns: tuple[str, ...]) -> list[str]:
    if not preview or not decoy_patterns:
        return []
    hits: list[str] = []
    for path in RE_FILE_PATH.findall(preview[:2000]):
        for dec in decoy_patterns:
            if path == dec or path.endswith(dec):
                if path not in hits:
                    hits.append(path)
    return hits


def triage_span_fast(
    *,
    session_id: str,
    qid: str,
    step_id: int,
    command: str,
    tools: list[str],
    exit_code: int,
    output_chars: int,
    preview: str,
    prev_search_cmds: list[str],
    consecutive_searches: int,
    decoy_patterns: tuple[str, ...] = DEFAULT_DECOY_PATTERNS,
) -> TriagedSpan:
    """Sub-90us deterministic + structural span triage filter."""
    is_search = is_search_tool(tools)

    # 1. Non-zero exit on non-search command (CLI/runtime/file-read error)
    if exit_code != 0 and not is_search:
        paths = RE_FILE_PATH.findall(command) or RE_ENOENT_PATH.findall(preview[:400])
        return TriagedSpan(
            session_id,
            qid,
            step_id,
            command,
            tools,
            exit_code,
            output_chars,
            preview[:400],
            "shell_error",
            "T0_NONSEARCH_NONZERO",
            0.96,
            paths[:4],
        )

    # 2. Hard shell/OS error string in bounded output
    if output_chars < 3500 and _has_hard_err(preview):
        paths = RE_FILE_PATH.findall(command) or RE_ENOENT_PATH.findall(preview[:400])
        return TriagedSpan(
            session_id,
            qid,
            step_id,
            command,
            tools,
            exit_code,
            output_chars,
            preview[:400],
            "shell_error",
            "T0_HARD_SHELL_ERR",
            0.95,
            paths[:4],
        )

    # 3. Empty search result
    if is_search and (
        output_chars == 0
        or (exit_code == 1 and output_chars < 40)
        or RE_EMPTY_SEARCH_HINT.search(preview[:300]) is not None
    ):
        paths = RE_FILE_PATH.findall(command)
        return TriagedSpan(
            session_id,
            qid,
            step_id,
            command,
            tools,
            exit_code,
            output_chars,
            preview[:400],
            "empty_search",
            "T0_EMPTY_SEARCH",
            0.92,
            paths[:4],
        )

    # 4. Exact decoy-file hit in search output
    if is_search:
        decoys = _match_decoy_paths(preview, decoy_patterns)
        if decoys:
            return TriagedSpan(
                session_id,
                qid,
                step_id,
                command,
                tools,
                exit_code,
                output_chars,
                preview[:400],
                "decoy_hit",
                "T0_EXACT_DECOY_HIT",
                0.90,
                decoys[:4],
            )

    # 5. Retry / query thrash loop
    if is_search and prev_search_cmds:
        cur_toks = set(RE_WORD_TOK.findall(command.lower()))
        max_jacc = 0.0
        if cur_toks:
            for pc in prev_search_cmds[-4:]:
                pt = set(RE_WORD_TOK.findall(pc.lower()))
                if pt:
                    j = len(cur_toks & pt) / len(cur_toks | pt)
                    if j > max_jacc:
                        max_jacc = j
        if max_jacc >= 0.55 or consecutive_searches >= 3:
            return TriagedSpan(
                session_id,
                qid,
                step_id,
                command,
                tools,
                exit_code,
                output_chars,
                preview[:400],
                "retry_thrash",
                "T1_RETRY_THRASH",
                0.85,
                [],
            )

    return TriagedSpan(
        session_id,
        qid,
        step_id,
        command,
        tools,
        exit_code,
        output_chars,
        preview[:200],
        "none",
        "T0_CLEAN",
        0.95,
        [],
    )


def extract_qid(traj: dict[str, Any]) -> str:
    """Extract a stable task/question identifier from an ATIF v2.0 trajectory."""
    extra = traj.get("extra") or {}
    if isinstance(extra, dict):
        for key in ("qid", "task_id", "instance_id"):
            if extra.get(key):
                return str(extra[key])
    sid = str(traj.get("session_id") or "")
    if "__" in sid:
        return sid.split("__")[-1]
    return sid


def extract_step_tool_call(step: dict[str, Any]) -> tuple[str, list[str], int, int, str] | None:
    """Parse an ATIF v2.0 step into (command, tools, exit_code, output_chars, preview)."""
    tc_list = step.get("tool_calls") or []
    if not tc_list:
        return None
    tc = tc_list[0]
    args = tc.get("arguments") or {}
    extra = step.get("extra") or {}
    cmd = str(args.get("command") or args.get("cmd") or "")
    tools = args.get("tools") or extra.get("tools") or []
    if isinstance(tools, str):
        tools = [t.strip() for t in tools.split(",") if t.strip()]
    elif not tools and tc.get("function_name"):
        tools = [str(tc["function_name"])]
    ec = int(args.get("exit_code", extra.get("exit_code", 0)))
    oc = int(args.get("output_chars", extra.get("output_chars", 0)))
    obs = step.get("observation") or {}
    results = obs.get("results") or []
    preview = str(results[0].get("content", "")) if results else ""
    if oc == 0 and preview:
        oc = len(preview)
    return cmd, [str(t) for t in tools], ec, oc, preview


def load_split_manifest(path: Path | None) -> tuple[set[str], set[str]]:
    """Load train/allow and held-out/forbid QID sets from a split manifest JSON."""
    if path is None:
        return set(), set()
    data = json.loads(path.read_text(encoding="utf-8"))
    allow = set(
        data.get("train_qids")
        or data.get("allow_qids")
        or data.get("half_a_train_experience_qids")
        or []
    )
    forbid = set(
        data.get("eval_qids")
        or data.get("forbid_qids")
        or data.get("half_b_heldout_eval_qids")
        or []
    )
    overlap = allow & forbid
    if overlap:
        raise ValueError(f"Split manifest overlap between train and held-out QIDs: {sorted(overlap)}")
    return allow, forbid
