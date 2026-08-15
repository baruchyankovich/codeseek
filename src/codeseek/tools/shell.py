"""run_command: the only tool that can execute anything -- so it is the most guarded.

Three layers of defense, in order:
1. Allowlist (guardrails.is_command_allowed): only safe, read-only base commands; no
   shell metacharacters, no chaining/redirection.
2. Human-in-the-loop: a confirmation callback must approve before anything runs.
3. Sandboxed execution: run with shell=False (no shell interpretation), inside the
   workspace, with a timeout and captured/truncated output.
"""

from __future__ import annotations

import shlex
import subprocess

from ..guardrails import is_command_allowed
from .base import ToolContext, ToolError, truncate

_TIMEOUT_SECONDS = 30


def run_command(ctx: ToolContext, command: str) -> str:
    """Run a safe, read-only shell command (e.g. `pytest`) in the repo. Asks for approval."""
    allowed, reason = is_command_allowed(command)
    if not allowed:
        raise ToolError(reason)

    # Human-in-the-loop: for a hard-to-reverse capability, a human decides.
    if ctx.confirm is None or not ctx.confirm("run_command", {"command": command}):
        return "Command not run: a human declined to approve it. Continue without it."

    try:
        proc = subprocess.run(  # noqa: S603 (args are allowlisted and shell=False)
            shlex.split(command),
            cwd=str(ctx.workspace),
            capture_output=True,
            text=True,
            timeout=_TIMEOUT_SECONDS,
            shell=False,
        )
    except FileNotFoundError:
        raise ToolError(f"command not found: {shlex.split(command)[0]!r}") from None
    except subprocess.TimeoutExpired:
        raise ToolError(f"command timed out after {_TIMEOUT_SECONDS}s: {command!r}") from None

    parts = [f"exit code: {proc.returncode}"]
    if proc.stdout.strip():
        parts.append("stdout:\n" + proc.stdout.rstrip())
    if proc.stderr.strip():
        parts.append("stderr:\n" + proc.stderr.rstrip())
    return truncate("\n".join(parts), ctx.max_output_chars)
