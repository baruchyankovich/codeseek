"""Tool registry: JSON Schemas (what the model sees) + dispatch (how we run them).

The schemas are written like prompts: each description says *when* to use the tool, what
to pass, and what comes back -- because the model chooses a tool from its description, not
its implementation. The grep-vs-semantic boundary is stated explicitly in both.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Callable

from .base import ToolContext, ToolError
from .filesystem import list_files, read_file, repo_map
from .search import grep_search, semantic_search
from .shell import run_command, run_tests

log = logging.getLogger("codeseek")

# name -> callable(ctx, **args) -> str
REGISTRY: dict[str, Callable[..., str]] = {
    "list_files": list_files,
    "read_file": read_file,
    "grep_search": grep_search,
    "semantic_search": semantic_search,
    "run_command": run_command,
    "run_tests": run_tests,
}

# OpenAI-style function schemas advertised to the model.
TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": (
                "List files and folders in the repository to get your bearings. "
                "Use this first when you don't yet know the project layout. "
                "Returns relative paths; noise dirs (.git, .venv, __pycache__) are excluded."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Subdirectory to list, relative to the repo root. Default '.'."},
                    "glob": {"type": "string", "description": "Filename glob filter, e.g. '*.py'. Default '*'."},
                    "max_depth": {"type": "integer", "description": "How many directory levels deep to list. Default 2."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": (
                "Read the actual contents of a file (with line numbers). Use this to inspect "
                "code after a search points you at a file. Prefer passing start_line/end_line "
                "when you already know the region -- it is cheaper than reading the whole file."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string", "description": "Path to the file, relative to the repo root."},
                    "start_line": {"type": "integer", "description": "First line to read (1-based). Optional."},
                    "end_line": {"type": "integer", "description": "Last line to read (inclusive). Optional."},
                },
                "required": ["file_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep_search",
            "description": (
                "Search the repo for an EXACT string or regex. Use this when you know the "
                "literal text -- a function name, variable, import, or error message. Returns "
                "file:line + the matching line. If you're looking for a CONCEPT and don't know "
                "the exact word, use semantic_search instead."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "regex_pattern": {"type": "string", "description": "Python regular expression to search for."},
                    "path": {"type": "string", "description": "Subdirectory to search, relative to the repo root. Default '.'."},
                },
                "required": ["regex_pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "semantic_search",
            "description": (
                "Search the repo by MEANING using the vector index. Use this for conceptual "
                "questions when you do NOT know the exact term, e.g. 'where is pricing "
                "calculated?' or 'how does authentication work?'. Returns ranked pointers "
                "(path + line range + snippet); then read_file the ones that look relevant."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Natural-language description of what you're looking for."},
                    "k": {"type": "integer", "description": "How many results to return. Default 5."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": (
                "Run a safe, READ-ONLY inspection command inside the repo, e.g. "
                "'git log --oneline', 'git diff', 'wc -l store/pricing.py'. It CANNOT "
                "execute code, install packages, or write/delete files -- only listing, "
                "viewing, searching, and read-only git. To run the test suite, use "
                "run_tests instead. A human must approve before it runs."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "A single read-only command (no pipes, redirects, or chaining)."},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": (
                "Run the project's test suite (a fixed, preconfigured command such as "
                "'python -m pytest') and return the pass/fail output. Use this to verify "
                "behavior or find which test fails. You cannot choose the command -- it is "
                "set by the operator. A human must approve before it runs."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
]


def dispatch(name: str, args: dict[str, Any], ctx: ToolContext) -> str:
    """Run a tool by name and always return a string observation (never raise)."""
    fn = REGISTRY.get(name)
    if fn is None:
        return f"Error: unknown tool {name!r}. Available: {', '.join(REGISTRY)}."
    try:
        return fn(ctx, **args)
    except ToolError as exc:
        return f"Error: {exc}"
    except TypeError as exc:
        # Wrong / missing arguments -- tell the model exactly what the tool expects.
        return f"Error: bad arguments for {name!r}: {exc}"
    except Exception as exc:  # noqa: BLE001 -- a tool failure must not crash the loop
        log.exception("unexpected error in tool %s", name)
        return f"Error: tool {name!r} failed unexpectedly: {exc}"


def parse_arguments(raw: str | None) -> dict[str, Any]:
    """Parse the JSON arguments string a model returns, tolerating empty/whitespace."""
    if not raw or not raw.strip():
        return {}
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {}


__all__ = ["TOOLS", "REGISTRY", "dispatch", "parse_arguments", "ToolContext", "repo_map"]
