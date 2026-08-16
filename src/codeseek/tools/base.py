"""Shared plumbing for tools: the execution context and a path sandbox.

Every tool receives a :class:`ToolContext` (workspace root, optional semantic index,
optional human-approval callback). Tools return plain strings -- the observation the
model reads next. They must never raise for ordinary failures; instead they return a
clear, actionable error string the model can recover from.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from ..indexer import CodeIndex

# A human-in-the-loop confirmation callback: given (tool_name, args), return True to run.
ConfirmFn = Callable[[str, dict], bool]


@dataclass
class ToolContext:
    """Everything a tool needs to do its job, injected by the caller."""

    workspace: Path
    index: CodeIndex | None = None
    confirm: ConfirmFn | None = None
    max_output_chars: int = 4000
    # Fixed command run by the run_tests tool (set by the operator, not the model).
    test_command: str = "python -m pytest -q"


class ToolError(Exception):
    """Raised inside a tool; the dispatcher converts it into an observation string."""


def safe_path(workspace: Path, rel: str) -> Path:
    """Resolve ``rel`` inside ``workspace`` or refuse.

    This is a *poka-yoke*: rather than telling the model "please stay in the repo", the
    interface makes escaping impossible. Any path that resolves outside the workspace
    (via ``..`` or an absolute path) is rejected before any file is touched.
    """
    workspace = workspace.resolve()
    candidate = (workspace / rel).resolve()
    if candidate != workspace and workspace not in candidate.parents:
        raise ToolError(
            f"path {rel!r} is outside the workspace and cannot be accessed. "
            "Use a path relative to the repository root."
        )
    return candidate


def truncate(text: str, limit: int) -> str:
    """Cap tool output with an explicit marker (silent truncation hides bugs)."""
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated, {len(text) - limit} more characters]"
