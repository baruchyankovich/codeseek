# AGENTS.md — context for coding agents working on CodeSeek

This is the cross-tool context file (the same idea as a system prompt, kept in the repo).
Claude Code reads `CLAUDE.md`; Codex/Antigravity read `AGENTS.md`. Keep it short — every
line here is loaded into context on each session.

## Commands
- Install:   `uv sync`
- Run agent: `uv run python main.py --task "your question"`
- Build index only: `uv run python main.py --index`
- Tests:     `uv run pytest` (offline; no API key needed)
- Evals:     `uv run python evals/run_evals.py` (needs an API key)
- Demo UI:   `uv run streamlit run app.py`
- MCP server:`uv run python mcp_server.py`

## Layout
- `src/codeseek/loop.py` — the agent loop (the core; ~40 lines).
- `src/codeseek/tools/` — the 6 tools + JSON schemas + dispatcher (run_command is
  read-only; run_tests runs a fixed operator command).
- `src/codeseek/indexer.py` — the incremental, persistent semantic index.
- `src/codeseek/{config,providers,llm}.py` — provider-agnostic LLM plumbing.
- `evals/` — behavior-based eval harness. `sample_repo/` — the default target codebase.

## Conventions
- Python 3.13, managed with `uv`. English for all code, comments, and commit messages.
- Secrets live in `.env` (gitignored); never hard-code or commit a key.
- Tools return clear error strings — they must never raise into the loop.
- Add a test in `tests/` for any new loop/index/tool behavior; keep tests offline.
- Keep tool descriptions specific about *when* to use each tool (avoid overlap).
