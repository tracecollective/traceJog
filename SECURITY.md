# Security & Privacy Policy

## Local-Only Execution

`traceJog` runs **100% locally** using Python's standard library and `git`. It makes zero outbound network requests and sends no telemetry.

## Privacy Note for Trace Files

ATIF v2.0 trace files (`.atif.jsonl`) record shell commands and tool outputs from coding-agent sessions. They may contain sensitive environment variables, internal hostnames, or API tokens if those appeared in terminal output.

- **Never commit** raw `.atif.jsonl` session logs or `.tracejog/` memory directories to a public repository (`.tracejog/` is ignored in `.gitignore` by default).
- Use `gitleaks` and the bundled `.githooks/pre-commit` hook (`git config core.hooksPath .githooks`) to guard against accidental secret commits.

## Reporting a Vulnerability

If you discover a security vulnerability in `traceJog`, please report it privately via the repository's security advisory channel rather than opening a public issue. Include a minimal reproduction and the affected version (`tracejog --version`).
