"""Classify a request into a task type so it can be routed.

Rules are cheap and run on every request: no extra model call, no extra cost.
Callers can always override with an explicit task.
"""

from __future__ import annotations

import re

TASKS = ("chat", "summarization", "extraction", "code", "reasoning")

_RULES: list[tuple[str, re.Pattern]] = [
    ("code", re.compile(r"```|\b(def|class|function|import|SELECT|regex|stack ?trace|bug|refactor|compile|python|javascript|typescript|sql|unit test)\b", re.I)),
    ("extraction", re.compile(r"\b(extract|parse|as json|in json|json object|fields?|structured|key[- ]value|table of)\b", re.I)),
    ("summarization", re.compile(r"\b(summari[sz]e|summary|tl;?dr|key points|condense|shorten)\b", re.I)),
    ("reasoning", re.compile(r"\b(prove|step[- ]by[- ]step|why does|derive|calculate|plan|trade-?offs?|compare and|analy[sz]e)\b", re.I)),
]


def classify(messages: list[dict]) -> str:
    text = " ".join(m.get("content", "") for m in messages if m.get("role") in ("user", "system"))
    scores = {task: len(rx.findall(text)) for task, rx in _RULES}
    best = max(scores, key=scores.get)
    if scores[best] == 0:
        # Long inputs with no other signal are usually "summarise/answer from this document"
        return "summarization" if len(text) > 4000 else "chat"
    return best
