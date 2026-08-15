# 🔎 CodeSeek — a fast codebase Q&A AI agent

> Ask a question about a codebase in plain language. CodeSeek's LLM **decides** what to do,
> **calls tools** you can read below, **sees** the results, and **loops** until it can answer —
> grounded in the actual code, with citations. It's a mini coding agent, and the tools it
> uses are exactly the primitives real coding agents (Claude Code, Codex) are built from.

> **בקצרה (עברית):** סוכן AI ששואלים אותו שאלות על בסיס קוד. ה‑LLM מחליט לבד אילו כלים
> להפעיל (קריאת קבצים, חיפוש טקסטואלי, חיפוש סמנטי, הרצת טסטים), רואה תוצאות, וממשיך בלולאה
> עד תשובה — עם ציטוטים מהקוד. הפיצ'ר המרכזי: **אינדקס קוד מצטבר** שמתעדכן רק על קבצים
> שהשתנו, כך שהכלי מהיר ולא עובד על קוד שהוא לא צריך.

---

## What makes it stand out: an incremental, self-maintaining index

Naive RAG re-embeds the **whole** codebase on every run — slow and wasteful. CodeSeek keeps a
**persistent** vector index plus a **manifest** (`file → content hash`) and, on every run, does
the minimum work:

```
unchanged file  → skip   (not even hashed — an mtime/size fast path)
added file      → chunk + embed
changed file    → delete stale chunks, re-embed ONLY this file
deleted file    → drop its chunks
```

This is ordinary cache-invalidation engineering (what a build system does), applied to
embeddings. Run #1 builds the index; run #2+ is near-instant. Measured on `sample_repo/`:

```
1st  index build : 6 files embedded
2nd  index (no changes) : =6 unchanged, 0 embedded   → 0.00s
edit one file, re-index : ~1 changed, =5 unchanged   → 0.39s   (only that file re-embedded)
```

At **query** time it's efficient too: `semantic_search` returns *pointers* (path + line range +
snippet), and the agent reads only the ranges it actually needs — no dumping top-k chunks into
context (which degrades recall).

---

## Architecture

```
                       ┌──────────────────────────────────────────┐
   user question ─────▶│  Guardrails (prompt-injection screen)     │
                       └───────────────────┬──────────────────────┘
                                           ▼
                    ┌────────────────── Agent loop ──────────────────┐
                    │  send history + tool schemas ──▶  LLM (brain)   │
                    │            ▲                         │          │
                    │   observe result                tool call?      │
                    │            │                         ▼          │
                    │   ┌──────── dispatch (our code runs the tool) ─┐ │
                    │   │ list_files · read_file · grep_search       │ │
                    │   │ semantic_search(index) · run_command(HITL) │ │
                    │   └────────────────────────────────────────────┘ │
                    │  brakes: max_steps + max_consecutive_failures    │
                    └───────────────────┬──────────────────────────────┘
                                        ▼
                        final answer + provenance (files cited)
                                        │
                    observability: step log · token/cost · latency

  Incremental index:  workspace ──sync()──▶  [manifest: file→hash] + [Chroma vectors]
                      only changed files are re-embedded
```

Three roles, cleanly separated: the **LLM is the brain** (decides), **tools are the hands**
(our plain Python functions), and the **loop is the wiring**. The model never runs anything
itself — it only *asks*; our code decides whether and how to run it. That boundary is the
safety and control point.

---

## Provider (free)

Default is **Groq** (fast, free, reliable tool-calling). Every provider is OpenAI-compatible, so
switching is one line in `.env` — that's the whole point of `providers.py`:

| Provider | Free? | Set in `.env` |
|---|---|---|
| **Groq** (default) | yes, no card | `PROVIDER=groq`, `GROQ_API_KEY=…` |
| Google Gemini | yes, generous | `PROVIDER=gemini`, `GEMINI_API_KEY=…` |
| OpenRouter | free models | `PROVIDER=openrouter`, `OPENROUTER_API_KEY=…` |
| Ollama (local) | 100% free, no key | `PROVIDER=ollama` |

---

## Install & run (uv, Python 3.13)

```bash
uv sync                                  # create the env, install everything
cp .env.example .env                     # then put a free key in .env (2 minutes)

# one-shot question:
uv run python main.py --task "Where is the order total calculated, and is there a bug?"

# interactive REPL:
uv run python main.py

# just (re)build the incremental index and see what changed (needs no API key):
uv run python main.py --index

# point it at any repo:
uv run python main.py --workspace /path/to/repo --task "how does routing work?"
```

Useful flags: `--verbose` (show every step), `--no-rag` (grep only), `--yes` (auto-approve
`run_command`), `--provider` / `--model` (override `.env`).

---

## The tools

The model picks a tool from its **description**, so each says *when* to use it, and the
grep-vs-semantic boundary is stated explicitly (overlapping tools with no rule is the classic
reason a model picks wrong).

| Tool | What it does | Real work |
|---|---|---|
| `list_files` | Bounded, filtered directory listing (not a raw dump) | reads the filesystem |
| `read_file` | Reads a file / line range, **sandboxed** to the workspace | reads real files |
| `grep_search` | Exact string/regex → `file:line` + context | scans real files |
| `semantic_search` | Concept search via the vector index → pointers | real embeddings (RAG) |
| `run_command` | Safe, read-only shell (e.g. `pytest`) — **allowlisted + human-approved** | runs real commands |

---

## Three example runs

> **Illustrative** runs against `sample_repo/` showing the shape of a session and the step
> log (provider: Groq / llama-3.3-70b). The agent is non-deterministic and token/latency
> numbers depend on your provider — regenerate them with `--verbose` and your own key for
> your submission. The tool-call sequences shown are the expected paths for these questions.

### 1) Locating logic (semantic search → read)
```
$ uv run python main.py --task "Where is the grand total for an order calculated?"

step 1 -> semantic_search(query='calculate order grand total')
step 2 -> read_file(file_path='store/pricing.py', start_line=36, end_line=44)

Answer: The grand total is computed in calculate_total() in store/pricing.py (lines 36-44).
It sums the line items (calculate_subtotal), optionally applies a discount, then adds VAT
via calculate_tax.
Sources consulted: store/pricing.py
Run metrics: 2 LLM steps · 2 tool calls · ~1,900 tokens · 0.00 USD · 2.6s
```

### 2) A tool call that runs code (`run_command` + HITL)
```
$ uv run python main.py --yes --task "Run the tests and tell me which one fails."

step 1 -> run_command(command='pytest -q')          # human-approved (or --yes)
step 2 -> read_file(file_path='store/pricing.py')

Answer: test_apply_discount fails. apply_discount() returns the discount *amount* (20)
instead of the price after discount (80); it should `return price - discount`.
Sources consulted: store/pricing.py
Run metrics: 2 LLM steps · 2 tool calls · ~2,300 tokens · 0.00 USD · 3.4s
```

### 3) Exact lookup (grep)
```
$ uv run python main.py --task "What is the default VAT rate and where is it defined?"

step 1 -> grep_search(regex_pattern='DEFAULT_TAX_RATE')

Answer: The default VAT rate is 0.17 (17%), defined as DEFAULT_TAX_RATE in store/pricing.py:8.
Run metrics: 1 LLM step · 1 tool call · ~1,200 tokens · 0.00 USD · 1.3s
```

---

## Evals & metrics

Behavior-based (never exact-string) so a non-deterministic agent can be graded honestly. Each
case asserts on **substrings**, **which tool was used**, and — for open-ended answers — an
**LLM-as-a-judge** score. Assertions are logged **per type**, so you see *which* capability is
weak, not just an overall number.

```bash
uv run python evals/run_evals.py            # runs 6 cases, prints the tables below
uv run python evals/run_evals.py --no-judge # skip the judge (cheaper/faster)
```

**Offline, measured (no API key needed):**

| Check | Result |
|---|---|
| Unit tests (`uv run pytest`) | **29 passed** |
| Incremental re-sync, no changes | 0.00s (0 files re-embedded) |
| Re-sync after editing 1 file | 0.39s (only that file re-embedded) |

**Agent quality (fill by running `evals/run_evals.py` with your key):**

| Metric | Result |
|---|---|
| Eval cases passed | `_ / 6` |
| Avg steps / task | `_` |
| Avg tokens / task | `_` |
| Avg latency / task | `_` |
| Judge overhead (tokens) | `_` |
| Provider / model | groq / llama-3.3-70b-versatile |

> **LLM-as-a-judge caveats** (worth knowing in an interview): judges favor longer answers and
> answers they wrote themselves. Mitigations here: a fixed rubric, `temperature=0`, constrained
> JSON output, and a "when unsure, score lower" instruction (over-flagging is cheaper than a
> silent pass). A judge adds accuracy at the cost of extra tokens + latency — reported above.

---

## How agents fail (and how CodeSeek guards against it)

| Failure mode | Guard |
|---|---|
| Runaway loop burning the rate limit | two brakes: `max_steps` **and** `max_consecutive_failures` |
| Rate limits on the free tier | retry with **exponential backoff** (1/2/4/8s) |
| Hallucinating about unread code | system-prompt **grounding rule** + provenance (cite files read) |
| Picking the wrong tool | explicit **when-to-use** descriptions + grep-vs-semantic rule |
| Prompt injection ("ignore instructions…") | input **guardrail** screen (HE + EN) |
| A tool crashing the whole run | tools **return error strings**, never raise into the loop |
| Escaping the workspace (`../../etc/passwd`) | `read_file` is **path-sandboxed** (impossible, not discouraged) |
| Dangerous shell commands | `run_command` **allowlist** + **human-in-the-loop** approval |

---

## Bonuses included

- **RAG** — persistent, **incremental** Chroma index (the headline feature).
- **MCP server** — `uv run python mcp_server.py` publishes the read-only tools over the Model
  Context Protocol; wire it into a client via `.mcp.json`.
- **LLM-as-a-judge** — for open-ended eval cases (`src/codeseek/judge.py`).
- **Guardrails** — prompt-injection screen + command allowlist.
- **Human-in-the-loop** — `run_command` asks before executing.
- **Live demo** — Streamlit UI: `uv run streamlit run app.py` (deployable free to Streamlit
  Community Cloud; set the API key as a secret).
- **Context files & skills** — `AGENTS.md`, `CLAUDE.md`, `.claude/commands/`, `.claude/skills/`.

### MCP quick config (`.mcp.json`)
```json
{ "mcpServers": { "codeseek": { "command": "uv", "args": ["run", "python", "mcp_server.py"] } } }
```

---

## Secrets

`.env` (gitignored) holds the key; `.env.example` documents the names; `.env` is in
`.gitignore`. No key ever touches the code or the repo.

## Project layout

```
src/codeseek/  loop.py · indexer.py · tools/ · config.py · providers.py · llm.py ·
               prompts.py · guardrails.py · judge.py · observability.py · agent.py · cli.py
evals/         cases.yaml · run_evals.py         sample_repo/  (default target codebase)
tests/         offline: loop mechanics + incremental indexer + guardrails (29 tests)
main.py  app.py  mcp_server.py  AGENTS.md  CLAUDE.md  .claude/
```

## License

MIT — see [LICENSE](LICENSE).
