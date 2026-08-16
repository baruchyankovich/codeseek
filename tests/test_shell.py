"""Offline tests for the shell tools: HITL gating and the read-only guarantee."""

from __future__ import annotations

from pathlib import Path

from codeseek.tools import ToolContext, dispatch

SAMPLE_REPO = Path(__file__).resolve().parents[1] / "sample_repo"


def _ctx(**kw) -> ToolContext:
    return ToolContext(workspace=SAMPLE_REPO, **kw)


def test_run_tests_requires_approval():
    # No confirm callback -> nothing runs.
    out = dispatch("run_tests", {}, _ctx(test_command="echo should-not-run"))
    assert "declined" in out


def test_run_tests_runs_the_fixed_command_when_approved():
    ctx = _ctx(test_command="echo tests-ran", confirm=lambda name, args: True)
    out = dispatch("run_tests", {}, ctx)
    assert "tests-ran" in out
    assert "exit code: 0" in out


def test_run_command_rejects_code_execution():
    # python is no longer on the allowlist -- run_command must refuse it.
    ctx = _ctx(confirm=lambda name, args: True)
    out = dispatch("run_command", {"command": "python wipe.py"}, ctx)
    assert out.startswith("Error:")
    assert "allowlist" in out


def test_run_command_allows_readonly_git():
    ctx = _ctx(confirm=lambda name, args: True)
    out = dispatch("run_command", {"command": "git status"}, ctx)
    # It must not be rejected by the guardrail (read-only git is allowed).
    assert "not on the allowlist" not in out
    assert "not read-only" not in out
