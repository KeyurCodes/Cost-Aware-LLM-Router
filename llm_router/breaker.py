"""Circuit breaker: skip a model that keeps failing, then let one request probe it after a cooldown."""

from __future__ import annotations

import threading
import time


class CircuitBreaker:
    def __init__(self, threshold: int = 3, cooldown_s: float = 30.0, clock=time.monotonic):
        self.threshold = threshold
        self.cooldown_s = cooldown_s
        self.clock = clock
        self._failures: dict[str, int] = {}
        self._opened_at: dict[str, float] = {}
        self._lock = threading.Lock()

    def available(self, model: str) -> bool:
        with self._lock:
            opened = self._opened_at.get(model)
            if opened is None:
                return True
            if self.clock() - opened >= self.cooldown_s:
                # half-open: allow a probe; one more failure re-opens immediately
                del self._opened_at[model]
                self._failures[model] = self.threshold - 1
                return True
            return False

    def success(self, model: str) -> None:
        with self._lock:
            self._failures.pop(model, None)
            self._opened_at.pop(model, None)

    def failure(self, model: str) -> None:
        with self._lock:
            n = self._failures.get(model, 0) + 1
            self._failures[model] = n
            if n >= self.threshold:
                self._opened_at[model] = self.clock()

    def state(self) -> dict[str, str]:
        with self._lock:
            return {m: "open" for m in self._opened_at}
