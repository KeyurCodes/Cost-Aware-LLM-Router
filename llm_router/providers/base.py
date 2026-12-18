from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass
class Completion:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float = 0.0
    mean_logprob: float | None = None  # average token log-probability, if the provider returns it
    finish_reason: str = "stop"


class ProviderError(Exception):
    def __init__(self, message: str, transient: bool = True):
        super().__init__(message)
        self.transient = transient  # True: worth retrying (timeout, 429, 5xx)


class Provider(Protocol):
    def complete(self, messages: list[dict], *, max_tokens: int = 1024, temperature: float = 0.0, json_mode: bool = False) -> Completion: ...
