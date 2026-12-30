# Changelog

## 0.1.0 (2026-12-30)

- Estimate of time and tokens for a prompt, from similar past Claude Code requests, with an 80% range.
- `eolma check`: time-ordered test against plain medians. The plain median is used where similar requests do not beat it.
- `eolma log`, `eolma index`, `--json`.
- `eolma connect`: a UserPromptSubmit hook that shows one line to the person.
