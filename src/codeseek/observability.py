"""Observability: step logging, token/cost accounting, and latency.

You cannot debug an agent by "running it again" -- a non-deterministic system can pass
by luck and hide the bug. The only reliable way is to record every step. This module is
that record: which tools were called, with which arguments, what came back, how long it
took, and how many tokens it burned.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table

console = Console(stderr=True)


def setup_logging(verbose: bool = False) -> logging.Logger:
    """Configure a single rich-formatted logger for the whole agent."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(console=console, show_path=False, rich_tracebacks=True)],
        force=True,
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("chromadb").setLevel(logging.WARNING)
    return logging.getLogger("codeseek")


# Approximate USD price per 1M tokens (input, output). Free tiers cost $0, but we keep a
# table so the metric is real when someone plugs in a paid model. Unknown models -> free.
PRICE_PER_MTOK: dict[str, tuple[float, float]] = {
    "llama-3.3-70b-versatile": (0.0, 0.0),  # Groq free tier
    "gemini-2.0-flash": (0.0, 0.0),  # Gemini free tier
    "gpt-4o-mini": (0.15, 0.60),  # reference paid model, for illustration
    "gpt-4o": (2.50, 10.0),
}


@dataclass
class TokenUsage:
    """Running token totals across a whole task (history re-sent each step adds up)."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    llm_calls: int = 0

    def add(self, usage: Any) -> None:
        """Accumulate one response's ``usage`` object (tolerant of missing fields)."""
        if usage is None:
            return
        self.prompt_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
        self.completion_tokens += int(getattr(usage, "completion_tokens", 0) or 0)
        self.total_tokens += int(getattr(usage, "total_tokens", 0) or 0)
        self.llm_calls += 1

    def cost_usd(self, model: str) -> float:
        in_price, out_price = PRICE_PER_MTOK.get(model, (0.0, 0.0))
        return (self.prompt_tokens * in_price + self.completion_tokens * out_price) / 1_000_000


@dataclass
class StepRecord:
    """One step in the loop: either an LLM turn or a tool execution."""

    index: int
    kind: str  # "llm" | "tool"
    duration_s: float
    tool_name: str | None = None
    tool_args: dict[str, Any] | None = None
    output_preview: str | None = None
    ok: bool = True


@dataclass
class Trace:
    """The full record of a single task run -- the artifact you show in a portfolio."""

    provider: str
    model: str
    usage: TokenUsage = field(default_factory=TokenUsage)
    steps: list[StepRecord] = field(default_factory=list)
    tool_calls: int = 0
    llm_turns: int = 0
    started_at: float = field(default_factory=time.perf_counter)
    ended_at: float | None = None

    def add_step(self, step: StepRecord) -> None:
        self.steps.append(step)
        if step.kind == "tool":
            self.tool_calls += 1

    def finish(self) -> None:
        self.ended_at = time.perf_counter()

    @property
    def latency_s(self) -> float:
        end = self.ended_at if self.ended_at is not None else time.perf_counter()
        return end - self.started_at

    @property
    def num_steps(self) -> int:
        """Number of LLM turns (the challenge's 'steps' metric).

        Counted directly in the loop, so it stays correct even if a provider omits
        the ``usage`` object on a response.
        """
        return self.llm_turns

    def as_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "steps": self.num_steps,
            "tool_calls": self.tool_calls,
            "prompt_tokens": self.usage.prompt_tokens,
            "completion_tokens": self.usage.completion_tokens,
            "total_tokens": self.usage.total_tokens,
            "cost_usd": round(self.usage.cost_usd(self.model), 6),
            "latency_s": round(self.latency_s, 3),
        }

    def render_summary(self) -> Table:
        """A compact rich table with the numbers recruiters actually ask about."""
        table = Table(title="Run metrics", show_header=False, title_style="bold cyan")
        table.add_column("metric", style="dim")
        table.add_column("value", justify="right")
        table.add_row("provider / model", f"{self.provider} / {self.model}")
        table.add_row("LLM steps", str(self.num_steps))
        table.add_row("tool calls", str(self.tool_calls))
        table.add_row("prompt tokens", f"{self.usage.prompt_tokens:,}")
        table.add_row("completion tokens", f"{self.usage.completion_tokens:,}")
        table.add_row("total tokens", f"{self.usage.total_tokens:,}")
        table.add_row("est. cost (USD)", f"${self.usage.cost_usd(self.model):.6f}")
        table.add_row("latency", f"{self.latency_s:.2f}s")
        return table
