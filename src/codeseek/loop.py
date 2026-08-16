"""The agent loop -- the ~40 lines that make this an agent and not a chatbot.

    think  ->  act (call a tool)  ->  observe the result  ->  repeat  ->  answer

The LLM never runs a tool itself; it only *asks* to. Our code runs it and feeds the real
result back. Two brakes keep it safe: a hard step ceiling, and a separate
consecutive-failure ceiling (a model stuck retrying a broken call fails differently from
one making slow progress).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Callable

from .config import Settings
from .guardrails import screen_user_input
from .llm import chat_with_retry
from .observability import StepRecord, Trace
from .tools import TOOLS, ToolContext, dispatch, parse_arguments

log = logging.getLogger("codeseek")

# Optional callback fired after each step, for live UIs (e.g. Streamlit).
StepCallback = Callable[[StepRecord], None]


@dataclass
class AgentResult:
    """The outcome of one task: the answer plus the full, inspectable trace."""

    answer: str
    trace: Trace
    messages: list[dict[str, Any]]
    stopped_reason: str | None = None
    sources: list[str] = field(default_factory=list)


def _assistant_to_dict(msg: Any) -> dict[str, Any]:
    """Normalize an assistant message (real SDK object or test stub) into a re-sendable dict.

    Real SDK messages are round-tripped via ``model_dump`` so provider-specific fields
    survive -- notably Gemini 3's ``tool_calls[].extra_content.google.thought_signature``,
    which the API *requires* echoed back on later turns or it rejects the request.
    """
    dump = getattr(msg, "model_dump", None)
    if callable(dump):
        data = dump(exclude_none=True)
        data.setdefault("role", "assistant")
        if not data.get("tool_calls"):
            data.setdefault("content", "")
        return data

    # Test stubs (plain dataclasses) have no model_dump -- reconstruct by hand.
    tool_calls = getattr(msg, "tool_calls", None)
    if not tool_calls:
        return {"role": "assistant", "content": msg.content or ""}
    return {
        "role": "assistant",
        "content": msg.content or "",
        "tool_calls": [
            {
                "id": c.id,
                "type": "function",
                "function": {"name": c.function.name, "arguments": c.function.arguments},
            }
            for c in tool_calls
        ],
    }


def run_agent(
    user_message: str,
    *,
    client: Any,
    settings: Settings,
    ctx: ToolContext,
    system_prompt: str,
    screen_input: bool = True,
    on_step: StepCallback | None = None,
) -> AgentResult:
    """Run the ReAct loop until the model gives a final answer or a brake trips."""
    trace = Trace(provider=settings.provider_name, model=settings.model)

    # Guardrail: screen the user input before we ever call the model.
    if screen_input:
        blocked = screen_user_input(user_message)
        if blocked:
            trace.finish()
            return AgentResult(answer=blocked, trace=trace, messages=[], stopped_reason="blocked")

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message},
    ]
    sources: list[str] = []
    consecutive_failures = 0

    for step in range(1, settings.max_steps + 1):
        response = chat_with_retry(
            client,
            model=settings.model,
            messages=messages,
            tools=TOOLS,
            temperature=settings.temperature,
        )
        trace.llm_turns += 1
        trace.usage.add(getattr(response, "usage", None))
        msg = response.choices[0].message
        messages.append(_assistant_to_dict(msg))

        tool_calls = getattr(msg, "tool_calls", None)
        if not tool_calls:
            # No tool requested -> this is the final answer.
            trace.finish()
            log.info("done in %d step(s), %d tokens", trace.num_steps, trace.usage.total_tokens)
            return AgentResult(
                answer=msg.content or "",
                trace=trace,
                messages=messages,
                sources=_dedupe(sources),
            )

        step_failed = False
        for call in tool_calls:
            name = call.function.name
            args = parse_arguments(call.function.arguments)
            log.info("step %d -> %s(%s)", step, name, _fmt_args(args))

            t0 = perf_counter()
            result = dispatch(name, args, ctx)
            duration = perf_counter() - t0

            ok = not result.startswith("Error:")
            step_failed = step_failed or not ok
            _track_sources(sources, name, args)

            record = StepRecord(
                index=step,
                kind="tool",
                tool_name=name,
                tool_args=args,
                output_preview=result[:200],
                duration_s=duration,
                ok=ok,
            )
            trace.add_step(record)
            if on_step is not None:
                on_step(record)
            log.debug("   <- %s", result[:200].replace("\n", " "))

            messages.append(
                {"role": "tool", "tool_call_id": call.id, "name": name, "content": result}
            )

        # Second brake: stop if the model is stuck failing over and over.
        if step_failed:
            consecutive_failures += 1
            if consecutive_failures >= settings.max_consecutive_failures:
                trace.finish()
                note = (
                    f"Stopped after {consecutive_failures} consecutive failing steps "
                    "(consecutive-failure brake). The last tool errors are in the trace."
                )
                log.warning(note)
                return AgentResult(
                    answer=note,
                    trace=trace,
                    messages=messages,
                    stopped_reason="consecutive_failures",
                    sources=_dedupe(sources),
                )
        else:
            consecutive_failures = 0

    # First brake: hit the step ceiling without a final answer.
    trace.finish()
    note = (
        f"Reached the maximum of {settings.max_steps} steps without a final answer "
        "(max-steps brake)."
    )
    log.warning(note)
    return AgentResult(
        answer=note,
        trace=trace,
        messages=messages,
        stopped_reason="max_steps",
        sources=_dedupe(sources),
    )


def _track_sources(sources: list[str], name: str, args: dict[str, Any]) -> None:
    """Record which files the agent actually consulted (for the provenance footer)."""
    if name == "read_file" and "file_path" in args:
        sources.append(str(args["file_path"]))


def _dedupe(items: list[str]) -> list[str]:
    seen: dict[str, None] = {}
    for item in items:
        seen.setdefault(item, None)
    return list(seen)


def _fmt_args(args: dict[str, Any]) -> str:
    return ", ".join(f"{k}={v!r}" for k, v in args.items())
