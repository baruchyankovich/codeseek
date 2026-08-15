"""Command-line interface for CodeSeek.

    codeseek --task "where is the total price calculated?"     # one-shot
    codeseek                                                    # interactive REPL
    codeseek --index                                            # just (re)build the index
"""

from __future__ import annotations

import argparse
import sys

from rich.console import Console
from rich.panel import Panel

from .agent import Agent
from .config import ConfigError, load_settings
from .observability import setup_logging

out = Console()  # stdout, for answers (logging goes to stderr)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="codeseek",
        description="Ask questions about a codebase. The agent reads, searches, and runs "
        "tools in a loop until it can answer.",
    )
    p.add_argument("--task", "-t", help="Ask one question and exit (otherwise: interactive).")
    p.add_argument("--workspace", "-w", help="Directory to analyze (default: $WORKSPACE or sample_repo).")
    p.add_argument("--provider", help="Override provider: groq | gemini | openrouter | ollama.")
    p.add_argument("--model", help="Override the model id.")
    p.add_argument("--no-rag", action="store_true", help="Disable the semantic index (grep only).")
    p.add_argument("--index", action="store_true", help="Build/refresh the index, print stats, and exit.")
    p.add_argument("--yes", "-y", action="store_true", help="Auto-approve run_command (non-interactive).")
    p.add_argument("--verbose", "-v", action="store_true", help="Show each step the agent takes.")
    return p


def _make_confirm(auto_yes: bool):
    """Human-in-the-loop approval for run_command."""

    def confirm(tool_name: str, args: dict) -> bool:
        if auto_yes:
            out.print(f"[dim]auto-approving {tool_name}: {args.get('command')}[/dim]")
            return True
        out.print(
            Panel(
                f"[bold]{args.get('command')}[/bold]",
                title=f"[yellow]The agent wants to run {tool_name}[/yellow]",
                border_style="yellow",
            )
        )
        try:
            return input("Approve? [y/N] ").strip().lower() in {"y", "yes"}
        except EOFError:
            return False

    return confirm


def _print_result(result) -> None:
    out.print()
    out.print(Panel(result.answer or "(no answer)", title="Answer", border_style="green"))
    if result.sources:
        out.print(f"[dim]Sources consulted:[/dim] {', '.join(result.sources)}")
    out.print(result.trace.render_summary())


def _run_once(agent: Agent, question: str) -> None:
    result = agent.ask(question)
    _print_result(result)


def _run_repl(agent: Agent) -> None:
    out.print("[dim]Interactive mode. Ask about the codebase; Ctrl-D or 'exit' to quit.[/dim]")
    while True:
        try:
            question = input("\ncodeseek> ").strip()
        except (EOFError, KeyboardInterrupt):
            out.print("\n[dim]bye[/dim]")
            return
        if question.lower() in {"exit", "quit", ":q"}:
            return
        if not question:
            continue
        result = agent.ask(question)
        _print_result(result)


def main() -> None:
    args = _build_parser().parse_args()
    log = setup_logging(verbose=args.verbose)

    try:
        settings = load_settings(
            workspace=args.workspace,
            provider=args.provider,
            model=args.model,
            enable_rag=not args.no_rag,
            # --index needs no key; a plain query does.
            require_key=not args.index,
        )
    except (ConfigError, ValueError) as exc:
        out.print(f"[red]Configuration error:[/red] {exc}")
        sys.exit(1)

    if not settings.workspace.exists():
        out.print(f"[red]Workspace does not exist:[/red] {settings.workspace}")
        sys.exit(1)

    # --index: exercise the incremental indexer alone and report what it did.
    if args.index:
        from .indexer import CodeIndex

        idx = CodeIndex(settings.workspace, settings.index_dir)
        stats = idx.sync()
        out.print(Panel(stats.summary(), title="Index sync", border_style="cyan"))
        if stats.reindexed:
            out.print(f"[dim]re-embedded:[/dim] {', '.join(stats.reindexed)}")
        return

    out.print(
        Panel(
            f"provider [bold]{settings.provider_name}[/bold] · model [bold]{settings.model}[/bold]\n"
            f"workspace [bold]{settings.workspace}[/bold] · "
            f"rag [bold]{'on' if settings.enable_rag else 'off'}[/bold]",
            title="CodeSeek",
            border_style="cyan",
        )
    )

    agent = Agent(settings, confirm=_make_confirm(args.yes))
    if agent.sync_stats:
        log.info(agent.sync_stats.summary())

    if args.task:
        _run_once(agent, args.task)
    else:
        _run_repl(agent)


if __name__ == "__main__":
    main()
