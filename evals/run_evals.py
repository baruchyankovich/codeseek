"""Offline-shaped eval harness for CodeSeek.

Runs every case in cases.yaml against the agent, checks behavior-based assertions
(substrings, tool usage, and an optional LLM-as-a-judge score), and prints:

  * a per-case table (pass/fail, steps, tokens, latency, failure reason)
  * a per-assertion-type pass rate (which capability is weak, not just an overall number)
  * aggregate metrics (avg steps/tokens/latency, cost) tagged with provider + model

Needs an API key (this actually drives the LLM). Usage:

    uv run python evals/run_evals.py                 # all cases, with judge
    uv run python evals/run_evals.py --no-judge      # skip the LLM-as-a-judge
    uv run python evals/run_evals.py --limit 3
"""

from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

import yaml

# Make the package importable when run as a script (robust to non-ASCII project paths).
_SRC = Path(__file__).resolve().parent.parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from rich.console import Console  # noqa: E402
from rich.table import Table  # noqa: E402

from codeseek.agent import Agent  # noqa: E402
from codeseek.config import ConfigError, load_settings  # noqa: E402
from codeseek.judge import llm_as_judge  # noqa: E402
from codeseek.observability import TokenUsage, setup_logging  # noqa: E402

console = Console()
CASES_FILE = Path(__file__).resolve().parent / "cases.yaml"
JUDGE_PASS = 4  # minimum judge score (out of 5) to count as a pass
SAMPLE_REPO = Path(__file__).resolve().parent.parent / "sample_repo"


def _auto_approve(tool_name: str, args: dict) -> bool:
    """Evals run non-interactively; approve tool calls (the allowlist still gates safety)."""
    return True


def _check_case(case, result, agent, use_judge, judge_usage):
    """Evaluate one case -> (passed, list_of_(assertion_type, ok), failure_reason)."""
    answer = result.answer or ""
    called_tools = {s.tool_name for s in result.trace.steps if s.kind == "tool"}
    assertions: list[tuple[str, bool]] = []

    for needle in case.get("must_contain", []):
        assertions.append((f"contains:{needle}", needle.lower() in answer.lower()))

    expected = case.get("expect_tool_any")
    if expected:
        assertions.append((f"tool_any:{'/'.join(expected)}", bool(called_tools & set(expected))))

    if use_judge and case.get("judge"):
        j = llm_as_judge(agent.client, agent.settings.model, case["question"], answer, usage=judge_usage)
        assertions.append((f"judge>={JUDGE_PASS} (got {j.score})", j.score >= JUDGE_PASS))

    passed = all(ok for _, ok in assertions)
    failure_reason = next((name for name, ok in assertions if not ok), "")
    return passed, assertions, failure_reason


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CodeSeek evals.")
    parser.add_argument("--no-judge", action="store_true", help="Skip the LLM-as-a-judge scoring.")
    parser.add_argument("--limit", type=int, help="Run only the first N cases.")
    parser.add_argument("--provider", help="Override provider.")
    parser.add_argument("--model", help="Override model.")
    args = parser.parse_args()

    setup_logging(verbose=False)
    try:
        settings = load_settings(
            workspace=SAMPLE_REPO, provider=args.provider, model=args.model, require_key=True
        )
    except (ConfigError, ValueError) as exc:
        console.print(f"[red]Cannot run evals:[/red] {exc}")
        sys.exit(1)

    cases = yaml.safe_load(CASES_FILE.read_text("utf-8"))
    if args.limit:
        cases = cases[: args.limit]

    console.print(f"[cyan]Running {len(cases)} eval cases[/cyan] "
                  f"({settings.provider_name} / {settings.model})\n")
    agent = Agent(settings, confirm=_auto_approve)
    judge_usage = TokenUsage()

    table = Table(title="Eval results", header_style="bold")
    for col in ("case", "result", "steps", "tokens", "latency", "failing assertion"):
        table.add_column(col)

    results = []
    assertion_tally: dict[str, list[bool]] = {}
    for case in cases:
        result = agent.ask(case["question"])
        passed, assertions, reason = _check_case(case, result, agent, not args.no_judge, judge_usage)
        results.append((case, result, passed))
        for name, ok in assertions:
            assertion_tally.setdefault(name.split(":")[0].split(">")[0], []).append(ok)
        table.add_row(
            case["id"],
            "[green]PASS[/green]" if passed else "[red]FAIL[/red]",
            str(result.trace.num_steps),
            str(result.trace.usage.total_tokens),
            f"{result.trace.latency_s:.1f}s",
            "" if passed else f"[red]{reason}[/red]",
        )

    console.print(table)

    # Per-assertion-type pass rate: which capability is weak?
    kinds = Table(title="Pass rate by assertion type", show_header=True, header_style="bold")
    kinds.add_column("assertion type")
    kinds.add_column("passed", justify="right")
    for name, oks in sorted(assertion_tally.items()):
        kinds.add_row(name, f"{sum(oks)}/{len(oks)}")
    console.print(kinds)

    # Aggregate metrics.
    passed_n = sum(1 for _, _, ok in results if ok)
    steps = [r.trace.num_steps for _, r, _ in results]
    tokens = [r.trace.usage.total_tokens for _, r, _ in results]
    lats = [r.trace.latency_s for _, r, _ in results]

    summary = Table(title="Aggregate metrics", show_header=False)
    summary.add_column("metric", style="dim")
    summary.add_column("value", justify="right")
    summary.add_row("cases passed", f"{passed_n}/{len(results)}")
    summary.add_row("avg steps / task", f"{statistics.mean(steps):.1f}")
    summary.add_row("avg tokens / task", f"{statistics.mean(tokens):,.0f}")
    summary.add_row("avg latency / task", f"{statistics.mean(lats):.1f}s")
    if not args.no_judge and judge_usage.total_tokens:
        summary.add_row("judge overhead (tokens)", f"{judge_usage.total_tokens:,}")
    summary.add_row("provider / model", f"{settings.provider_name} / {settings.model}")
    console.print(summary)

    console.print(f"\n[bold]{'PASSED' if passed_n == len(results) else 'SOME FAILURES'}[/bold]: "
                  f"{passed_n}/{len(results)} cases passed.")
    sys.exit(0 if passed_n == len(results) else 1)


if __name__ == "__main__":
    main()
