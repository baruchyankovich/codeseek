"""LLM-as-a-judge: score an open-ended answer with a second model call.

Used for eval cases where there is no single correct string (e.g. "explain how the total
is computed"). The judge is deliberately calibrated to be strict -- over-flagging a weak
answer is cheaper than silently passing a wrong one. Known biases (a judge favors longer
answers and answers it wrote itself) are mitigated by a fixed rubric, temperature 0, and
a constrained JSON output; they are also called out in the README.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any

from .llm import chat_with_retry

log = logging.getLogger("codeseek")

_JUDGE_PROMPT = """\
You are a strict grader for a codebase question-answering assistant.
Score the ANSWER to the QUESTION from 1 to 5 on accuracy, relevance, and whether it is
grounded in the actual code (not vague or invented).

Guidance:
- 5 = fully correct, specific, and grounded (names the right file/function).
- 3 = partially correct or too vague.
- 1 = wrong, irrelevant, or hallucinated.
Be aggressive: if you are unsure, score lower. A confident but unverifiable answer is
worse than an honest "I could not find it".

QUESTION:
{question}

ANSWER:
{answer}

Reply with ONLY a JSON object: {{"score": <int 1-5>, "reason": "<one short sentence>"}}"""


@dataclass
class Judgement:
    score: int
    reason: str


def llm_as_judge(
    client: Any,
    model: str,
    question: str,
    answer: str,
    usage: Any | None = None,
) -> Judgement:
    """Return a 1-5 :class:`Judgement` for ``answer``. Falls back to score 1 on parse error.

    If a ``usage`` accumulator (observability.TokenUsage) is passed, the judge's own token
    cost is added to it -- so the eval report can show the judge's cost/latency overhead.
    """
    response = chat_with_retry(
        client,
        model=model,
        messages=[{"role": "user", "content": _JUDGE_PROMPT.format(question=question, answer=answer)}],
        temperature=0,  # a judge must be consistent, not creative
    )
    if usage is not None:
        usage.add(getattr(response, "usage", None))
    content = response.choices[0].message.content or ""
    return _parse(content)


def _parse(content: str) -> Judgement:
    """Extract {"score", "reason"} from the model's reply, tolerating extra prose."""
    match = re.search(r"\{.*\}", content, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            score = int(data.get("score", 1))
            return Judgement(score=max(1, min(5, score)), reason=str(data.get("reason", "")))
        except (json.JSONDecodeError, ValueError, TypeError):
            pass
    log.warning("judge returned unparseable output; defaulting to score 1")
    return Judgement(score=1, reason="could not parse judge output")
