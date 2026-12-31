#!/usr/bin/env bash
set -euo pipefail

# Public repository hygiene check for traceJog.
# Fails if personal paths, private keys, secret tokens, or internal jargon appear.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

FAIL=0

check_pattern() {
  local label="$1"
  local pattern="$2"
  local matches=""
  if command -v git >/dev/null 2>&1 && git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    matches="$(git grep -nI -E "$pattern" -- . ':!scripts/check-public-hygiene.sh' ':!.gitleaks.toml' || true)"
  else
    matches="$(grep -rnI -E "$pattern" \
      --exclude-dir=.git \
      --exclude-dir=.venv \
      --exclude-dir=.pytest_cache \
      --exclude-dir=__pycache__ \
      --exclude-dir=dist \
      --exclude-dir=build \
      --exclude=check-public-hygiene.sh \
      --exclude=.gitleaks.toml \
      . || true)"
  fi

  if [[ -n "$matches" ]]; then
    echo "FAIL [$label]:" >&2
    echo "$matches" >&2
    FAIL=1
  fi
}

check_pattern "hardcoded-home-path" '(/home/[a-zA-Z0-9._-]+/|/Users/[a-zA-Z0-9._-]+/)'
check_pattern "internal-thread-id" '\bthr_[a-z0-9]{8,}\b'
check_pattern "internal-research-jargon" '(StudyBench-CL|LedgerFlow|L1_v1)'
check_pattern "private-key-header" 'BEGIN (RSA |EC |OPENSSH |DSA )?PRIVATE KEY'
check_pattern "common-api-tokens" '(ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})'

if [[ "$FAIL" -ne 0 ]]; then
  echo "Public hygiene check FAILED." >&2
  exit 1
fi

echo "Public hygiene check PASSED."
