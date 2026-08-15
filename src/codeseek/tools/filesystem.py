"""Filesystem tools: list_files and read_file.

Both are sandboxed to the workspace via :func:`safe_path`. ``read_file`` returns a line
range with an explicit truncation marker so the model never silently loses context.
"""

from __future__ import annotations

import fnmatch

from ..indexer import _SKIP_DIRS
from .base import ToolContext, ToolError, safe_path, truncate

_MAX_LINES_DEFAULT = 200


def list_files(ctx: ToolContext, path: str = ".", glob: str = "*", max_depth: int = 2) -> str:
    """List files/dirs under ``path`` (relative to the repo), filtered by ``glob``."""
    root = safe_path(ctx.workspace, path)
    if not root.exists():
        raise ToolError(f"path {path!r} does not exist in the repository.")
    if root.is_file():
        return f"{path} is a file, not a directory. Use read_file to read it."

    base_depth = len(root.resolve().parts)
    lines: list[str] = []
    for entry in sorted(root.rglob("*")):
        rel_parts = entry.resolve().parts
        depth = len(rel_parts) - base_depth
        if depth > max_depth:
            continue
        if any(part in _SKIP_DIRS for part in entry.relative_to(root).parts):
            continue
        rel = entry.relative_to(ctx.workspace)
        if entry.is_dir():
            lines.append(f"{rel}/")
        elif fnmatch.fnmatch(entry.name, glob):
            lines.append(str(rel))

    if not lines:
        return (
            f"No entries under {path!r} matching glob {glob!r} (depth <= {max_depth}). "
            "Try a broader glob like '*' or a larger max_depth."
        )
    return truncate("\n".join(lines), ctx.max_output_chars)


def read_file(
    ctx: ToolContext,
    file_path: str,
    start_line: int | None = None,
    end_line: int | None = None,
) -> str:
    """Read ``file_path`` (relative to the repo), optionally only lines start..end."""
    target = safe_path(ctx.workspace, file_path)
    if not target.exists():
        raise ToolError(f"file {file_path!r} does not exist. Use list_files to see what exists.")
    if target.is_dir():
        raise ToolError(f"{file_path!r} is a directory. Use list_files to list its contents.")

    try:
        data = target.read_bytes()
    except OSError as exc:
        raise ToolError(f"could not read {file_path!r}: {exc}") from exc
    if b"\x00" in data:
        raise ToolError(f"{file_path!r} looks like a binary file and cannot be read as text.")

    all_lines = data.decode("utf-8", errors="replace").splitlines()
    total = len(all_lines)

    # Default: show the first chunk of the file with a marker if there is more.
    if start_line is None and end_line is None:
        shown = all_lines[:_MAX_LINES_DEFAULT]
        body = _number(shown, 1)
        header = f"{file_path} ({total} lines)"
        if total > _MAX_LINES_DEFAULT:
            body += (
                f"\n... [showing lines 1-{_MAX_LINES_DEFAULT} of {total}; "
                f"call read_file with start_line/end_line to see more]"
            )
        return truncate(f"{header}\n{body}", ctx.max_output_chars)

    start = max(1, start_line or 1)
    end = min(total, end_line or total)
    if start > total:
        raise ToolError(f"start_line {start} is past end of file ({total} lines).")
    shown = all_lines[start - 1 : end]
    header = f"{file_path} (lines {start}-{end} of {total})"
    return truncate(f"{header}\n{_number(shown, start)}", ctx.max_output_chars)


def _number(lines: list[str], start: int) -> str:
    """Render lines with 1-based line numbers, like an editor gutter."""
    width = len(str(start + len(lines)))
    return "\n".join(f"{start + i:>{width}}  {ln}" for i, ln in enumerate(lines))


def repo_map(workspace, max_depth: int = 2, limit: int = 60) -> str:
    """A shallow directory listing used to preload the system prompt's repository map."""
    from pathlib import Path

    workspace = Path(workspace).resolve()
    base_depth = len(workspace.parts)
    out: list[str] = []
    for entry in sorted(workspace.rglob("*")):
        depth = len(entry.resolve().parts) - base_depth
        if depth > max_depth:
            continue
        if any(part in _SKIP_DIRS for part in entry.relative_to(workspace).parts):
            continue
        rel = entry.relative_to(workspace)
        out.append(f"{rel}/" if entry.is_dir() else str(rel))
        if len(out) >= limit:
            out.append("... (truncated)")
            break
    return "\n".join(out)
