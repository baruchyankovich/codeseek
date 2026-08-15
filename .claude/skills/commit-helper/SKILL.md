---
name: commit-helper
description: Write commit messages for CodeSeek in Conventional Commits format. Use when asked to write or improve a commit message.
---

# Commit Helper

When asked for a commit message, follow these rules:

- Format: `type(scope): description`
- `type` is one of: feat, fix, docs, refactor, test, chore, perf.
- `scope` is a short area, e.g. `loop`, `index`, `tools`, `evals`, `cli`.
- The subject line is imperative, in English, and <= 50 characters.
- Add a body only when the change needs explaining (what and why, not how).

Good:
- `feat(index): re-embed only changed files on sync`
- `fix(loop): stop after N consecutive tool failures`
- `test(tools): cover read_file workspace sandbox`

Bad:
- `fixed some stuff`
- `updated indexer.py`
