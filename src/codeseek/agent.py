"""High-level orchestration: assemble the client, index, tools, and prompt into one Agent.

This is the single entry point every front end uses (CLI, Streamlit, MCP, evals), so they
all behave identically. Building the semantic index is best-effort: if embeddings can't be
loaded (e.g. fully offline first run), the agent degrades to grep-only rather than failing.
"""

from __future__ import annotations

import logging

from .config import Settings
from .indexer import CodeIndex, SyncStats
from .llm import build_client
from .loop import AgentResult, StepCallback, run_agent
from .prompts import build_system_prompt
from .tools import ToolContext, repo_map
from .tools.base import ConfirmFn

log = logging.getLogger("codeseek")


class Agent:
    """A ready-to-query codebase agent for a single workspace."""

    def __init__(self, settings: Settings, confirm: ConfirmFn | None = None) -> None:
        self.settings = settings
        self.client = build_client(settings)
        self.index: CodeIndex | None = None
        self.sync_stats: SyncStats | None = None

        if settings.enable_rag:
            try:
                self.index = CodeIndex(settings.workspace, settings.index_dir)
                self.sync_stats = self.index.sync()
                log.info(self.sync_stats.summary())
            except Exception as exc:  # noqa: BLE001 -- RAG is a bonus; never block the agent
                log.warning("semantic index unavailable (%s); continuing with grep only", exc)
                self.index = None

        self.ctx = ToolContext(
            workspace=settings.workspace,
            index=self.index,
            confirm=confirm,
            test_command=settings.test_command,
        )
        self.system_prompt = build_system_prompt(
            str(settings.workspace), repo_map(settings.workspace)
        )

    def ask(self, question: str, on_step: StepCallback | None = None) -> AgentResult:
        """Answer one question about the codebase and return the full result + trace."""
        return run_agent(
            question,
            client=self.client,
            settings=self.settings,
            ctx=self.ctx,
            system_prompt=self.system_prompt,
            on_step=on_step,
        )
