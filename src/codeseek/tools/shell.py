"""Commands that touch a shell -- the tools that need the tightest guarding.

Two tools, both human-approved and run with ``shell=False`` (no shell interpretation),
inside the workspace, with a timeout and truncated output:

- ``run_command`` -- a GENUINELY read-only inspection command (git log, wc, diff...).
  The allowlist (guardrails.is_command_allowed) excludes anything that can execute code
  or write files, so a model cannot compose ``python -c "os.remove(...)"`` or ``find
  -delete``. This is what makes the "read-only" claim actually true.
- ``run_tests`` -- runs a FIXED, operator-configured command (default ``python -m
  pytest``). The model calls it with no arguments, so it cannot inject anything; the only
  code that runs is the repository's own test suite, which the operator already trusts.
"""

from __future__ import annotations

import shlex
import subprocess

from ..guardrails import is_command_allowed
from .base import ToolContext, ToolError, truncate

_TIMEOUT_SECONDS = 30


def _run_and_format(argv: list[str], ctx: ToolContext) -> str:
    """Execute an argv list (no shell) in the workspace and format the result."""
    try:
        proc = subprocess.run(  # noqa: S603 (argv is validated/fixed and shell=False)
            argv,
            cwd=str(ctx.workspace),
            capture_output=True,
            text=True,
            timeout=_TIMEOUT_SECONDS,
            shell=False,
        )
    except FileNotFoundError:
        raise ToolError(f"command not found: {argv[0]!r}") from None
    except subprocess.TimeoutExpired:
        raise ToolError(f"command timed out after {_TIMEOUT_SECONDS}s: {' '.join(argv)!r}") from None

    parts = [f"exit code: {proc.returncode}"]
    if proc.stdout.strip():
        parts.append("stdout:\n" + proc.stdout.rstrip())
    if proc.stderr.strip():
        parts.append("stderr:\n" + proc.stderr.rstrip())
    return truncate("\n".join(parts), ctx.max_output_chars)


def run_command(ctx: ToolContext, command: str) -> str:
    """Run a safe, read-only inspection command (e.g. `git log`) in the repo. Asks for approval."""
    allowed, reason = is_command_allowed(command)
    if not allowed:
        raise ToolError(reason)

    # Human-in-the-loop: even read-only commands go through an approval gate.
    if ctx.confirm is None or not ctx.confirm("run_command", {"command": command}):
        return "Command not run: a human declined to approve it. Continue without it."

    return _run_and_format(shlex.split(command), ctx)


def run_tests(ctx: ToolContext) -> str:
    """Run the project's test suite (a fixed, operator-set command). Asks for approval."""
    if ctx.confirm is None or not ctx.confirm("run_tests", {"command": ctx.test_command}):
        return "Tests not run: a human declined to approve it. Continue without it."

    return _run_and_format(shlex.split(ctx.test_command), ctx)
