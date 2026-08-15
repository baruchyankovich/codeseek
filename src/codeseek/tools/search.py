"""Search tools: grep_search (exact) and semantic_search (meaning).

The two are deliberately distinct and the descriptions state when to use each -- overlapping
tools with no disambiguation rule are the classic reason a model picks the wrong one.
"""

from __future__ import annotations

import re

from ..indexer import _INDEXABLE_SUFFIXES, _SKIP_DIRS
from .base import ToolContext, ToolError, safe_path, truncate

_MAX_MATCHES = 50


def grep_search(ctx: ToolContext, regex_pattern: str, path: str = ".") -> str:
    """Find exact matches of a regular expression across the repo. Returns file:line + text."""
    try:
        pattern = re.compile(regex_pattern)
    except re.error as exc:
        raise ToolError(f"invalid regular expression {regex_pattern!r}: {exc}") from exc

    root = safe_path(ctx.workspace, path)
    files = [root] if root.is_file() else _walk(root)

    matches: list[str] = []
    for file in files:
        try:
            text = file.read_text("utf-8", errors="replace")
        except OSError:
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            if pattern.search(line):
                rel = file.relative_to(ctx.workspace)
                matches.append(f"{rel}:{lineno}: {line.strip()}")
                if len(matches) >= _MAX_MATCHES:
                    break
        if len(matches) >= _MAX_MATCHES:
            break

    if not matches:
        return (
            f"No matches for pattern {regex_pattern!r} under {path!r}. "
            "Try a broader pattern, check the spelling/case, or use semantic_search "
            "if you're looking for a concept rather than an exact string."
        )
    header = f"{len(matches)} match(es)" + (" (truncated to 50)" if len(matches) >= _MAX_MATCHES else "")
    return truncate(f"{header}:\n" + "\n".join(matches), ctx.max_output_chars)


def semantic_search(ctx: ToolContext, query: str, k: int = 5) -> str:
    """Find code by meaning using the vector index. Returns pointers (path + line range)."""
    if ctx.index is None:
        raise ToolError(
            "semantic_search is unavailable (index disabled). Use grep_search for exact "
            "strings, or list_files + read_file to explore."
        )
    hits = ctx.index.search(query, k=k)
    if not hits:
        return (
            f"No semantically relevant code found for {query!r}. The index may be empty; "
            "try grep_search for an exact term instead."
        )
    lines = [
        "Ranked pointers (read the ones that look relevant with read_file):",
        *[f"  {h.as_line()}" for h in hits],
    ]
    return truncate("\n".join(lines), ctx.max_output_chars)


def _walk(root):
    for entry in sorted(root.rglob("*")):
        if not entry.is_file():
            continue
        if any(part in _SKIP_DIRS for part in entry.parts):
            continue
        if entry.suffix.lower() in _INDEXABLE_SUFFIXES:
            yield entry
