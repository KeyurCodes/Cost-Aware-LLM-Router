"""Scriptable provider for tests and the offline demo."""

from __future__ import annotations

from collections import deque
from typing import Callable

from .base import Completion, ProviderError


def _approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


class MockProvider:
    def __init__(self, name: str, script: list | None = None, default: Callable[[list[dict]], Completion] | None = None):
        """`script` items are consumed in order: a Completion, a str (wrapped into one) or an Exception (raised)."""
        self.name = name
        self.script = deque(script or [])
        self.default = default
        self.calls = 0

    def complete(self, messages, *, max_tokens=1024, temperature=0.0, json_mode=False) -> Completion:
        self.calls += 1
        prompt = " ".join(m.get("content", "") for m in messages)
        item = self.script.popleft() if self.script else None  # None in the script = use default
        if item is None:
            if self.default:
                return self.default(messages)
            item = f"[{self.name}] answer"
        if isinstance(item, Exception):
            raise item
        if isinstance(item, Completion):
            return item
        return Completion(text=item, prompt_tokens=_approx_tokens(prompt), completion_tokens=_approx_tokens(item), mean_logprob=-0.1)


__all__ = ["MockProvider", "ProviderError"]
