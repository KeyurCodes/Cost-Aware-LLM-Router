"""Verifiers decide whether an answer is acceptable before it is returned.

A rejected answer is treated like low confidence: the router escalates to the next model.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Callable

from .providers.base import Completion, Provider


@dataclass
class Verdict:
    ok: bool
    reason: str = ""


def _strip_fences(text: str) -> str:
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    return m.group(1) if m else text


def verify_json(_messages: list[dict], c: Completion) -> Verdict:
    try:
        json.loads(_strip_fences(c.text).strip())
        return Verdict(True)
    except json.JSONDecodeError as e:
        return Verdict(False, f"invalid JSON: {e.msg}")


def verify_nonempty(_messages: list[dict], c: Completion) -> Verdict:
    return Verdict(bool(c.text.strip()), "" if c.text.strip() else "empty answer")


def make_llm_verifier(judge: Provider) -> Callable[[list[dict], Completion], Verdict]:
    """LLM-as-judge: a (usually cheap) model checks whether the answer addresses the request."""

    def verify(messages: list[dict], c: Completion) -> Verdict:
        question = next((m["content"] for m in reversed(messages) if m.get("role") == "user"), "")
        prompt = (
            "Does the ANSWER correctly and completely respond to the REQUEST? "
            'Reply with JSON {"ok": true|false, "reason": "..."}.\n\n'
            f"REQUEST:\n{question[:4000]}\n\nANSWER:\n{c.text[:4000]}"
        )
        out = judge.complete([{"role": "user", "content": prompt}], max_tokens=100, json_mode=True)
        try:
            d = json.loads(_strip_fences(out.text))
            return Verdict(bool(d.get("ok")), str(d.get("reason", "")))
        except (json.JSONDecodeError, AttributeError):
            return Verdict(True, "judge output unreadable; accepted")

    return verify


BUILTIN = {"json": verify_json, "nonempty": verify_nonempty}
