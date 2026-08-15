"""A stub LLM client that duck-types the OpenAI client, for offline loop tests.

It plays a *scripted* sequence of turns, so we can prove the loop mechanics
(request -> execute tool -> observe -> answer) with zero network and no API key.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


# ---- Minimal shapes matching what the loop reads off a real response ------------------
@dataclass
class _Function:
    name: str
    arguments: str


@dataclass
class _ToolCall:
    id: str
    function: _Function
    type: str = "function"


@dataclass
class _Message:
    content: str | None = None
    tool_calls: list[_ToolCall] | None = None


@dataclass
class _Choice:
    message: _Message


@dataclass
class _Usage:
    prompt_tokens: int = 10
    completion_tokens: int = 5
    total_tokens: int = 15


@dataclass
class _Response:
    choices: list[_Choice]
    usage: _Usage = field(default_factory=_Usage)


def tool_turn(call_id: str, name: str, arguments: str) -> _Message:
    """A scripted assistant turn that requests one tool call."""
    return _Message(content=None, tool_calls=[_ToolCall(id=call_id, function=_Function(name, arguments))])


def final_turn(text: str) -> _Message:
    """A scripted assistant turn that returns a final answer (no tool calls)."""
    return _Message(content=text)


class StubClient:
    """Replays a list of scripted messages, one per chat.completions.create call."""

    def __init__(self, script: list[_Message]) -> None:
        self._script = list(script)
        self.calls: list[dict[str, Any]] = []
        self.chat = self._Chat(self)

    class _Chat:
        def __init__(self, outer: "StubClient") -> None:
            self.completions = outer._Completions(outer)

    class _Completions:
        def __init__(self, outer: "StubClient") -> None:
            self._outer = outer

        def create(self, **kwargs: Any) -> _Response:
            self._outer.calls.append(kwargs)
            if not self._outer._script:
                # Safety: if the script runs dry, end the conversation.
                return _Response(choices=[_Choice(_Message(content="(script exhausted)"))])
            msg = self._outer._script.pop(0)
            return _Response(choices=[_Choice(msg)])
