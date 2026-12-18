"""The router: classify → try the cheapest model → check confidence and verifier → escalate or return.

For each model in the route's chain (cheapest first):
  1. Skip it if its circuit breaker is open.
  2. Call it, retrying transient errors up to `max_retries` times.
     A model that still fails is skipped (failover) and the breaker records the failure.
  3. Score the answer's confidence and run the route's verifier.
  4. If the answer is good enough, return it. Otherwise escalate to the next model.
If every model is exhausted, return the best answer seen so far. Raise only if no model answered.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Callable

from . import confidence as conf
from .breaker import CircuitBreaker
from .classifier import classify
from .config import RouterConfig
from .ledger import CallRecord, Ledger
from .providers import Completion, Provider, ProviderError, build_provider
from .verifier import BUILTIN, Verdict, make_llm_verifier

Verifier = Callable[[list[dict], Completion], Verdict]


class AllModelsFailed(Exception):
    pass


@dataclass
class Attempt:
    model: str
    outcome: str  # accepted | escalated | error | skipped
    confidence: float | None = None
    reason: str = ""
    cost_usd: float = 0.0


@dataclass
class RouteResult:
    request_id: str
    task: str
    model: str
    text: str
    confidence: float
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float  # total across every attempt, not just the one returned
    latency_ms: float
    attempts: list[Attempt] = field(default_factory=list)
    degraded: bool = False  # True if no model met the bar and the best answer was returned anyway


class Router:
    def __init__(self, config: RouterConfig, providers: dict[str, Provider] | None = None, ledger: Ledger | None = None,
                 breaker: CircuitBreaker | None = None, sleep=time.sleep):
        self.config = config
        self.providers = providers or {name: build_provider(m) for name, m in config.models.items()}
        self.ledger = ledger or Ledger(config.ledger)
        fb = config.fallback
        self.breaker = breaker or CircuitBreaker(fb.breaker_threshold, fb.breaker_cooldown_s)
        self.sleep = sleep
        self.verifiers: dict[str, Verifier] = dict(BUILTIN)
        if config.judge:
            self.verifiers["llm"] = make_llm_verifier(self.providers[config.judge])

    def _call_with_retries(self, model: str, messages, **kw) -> Completion:
        last: ProviderError | None = None
        for i in range(self.config.fallback.max_retries + 1):
            try:
                return self.providers[model].complete(messages, **kw)
            except ProviderError as e:
                last = e
                if not e.transient:
                    break
                if i < self.config.fallback.max_retries:
                    self.sleep(min(0.25 * 2**i, 2.0))
        assert last is not None
        raise last

    def route(self, messages: list[dict], *, task: str | None = None, max_tokens: int = 1024,
              temperature: float = 0.0, min_confidence: float | None = None) -> RouteResult:
        request_id = uuid.uuid4().hex[:12]
        task = task or classify(messages)
        if task not in self.config.routes:
            task = "chat"
        route = self.config.routes[task]
        threshold = route.min_confidence if min_confidence is None else min_confidence
        verifier = self.verifiers.get(route.verify) if route.verify else None
        json_mode = route.verify == "json"

        attempts: list[Attempt] = []
        best: tuple[float, str, Completion] | None = None
        total_cost = total_latency = 0.0
        t0 = time.perf_counter()

        for idx, model in enumerate(route.chain):
            mcfg = self.config.models[model]
            if not self.breaker.available(model):
                attempts.append(Attempt(model, "skipped", reason="circuit open"))
                continue
            try:
                c = self._call_with_retries(model, messages, max_tokens=max_tokens, temperature=temperature, json_mode=json_mode)
            except ProviderError as e:
                self.breaker.failure(model)
                attempts.append(Attempt(model, "error", reason=str(e)))
                self.ledger.record(CallRecord(request_id, task, model, idx, "error", detail=str(e)[:500]))
                continue
            self.breaker.success(model)

            cost = mcfg.cost(c.prompt_tokens, c.completion_tokens)
            total_cost += cost
            total_latency += c.latency_ms
            score = conf.score(c)
            reason = ""
            ok = score >= threshold
            if not ok:
                reason = f"confidence {score:.2f} < {threshold:.2f}"
            elif verifier:
                v = verifier(messages, c)
                ok, reason = v.ok, v.reason
            is_last = idx == len(route.chain) - 1
            outcome = "accepted" if ok else ("escalated" if not is_last else "rejected")
            attempts.append(Attempt(model, outcome, score, reason, cost))
            self.ledger.record(CallRecord(request_id, task, model, idx, outcome, c.prompt_tokens, c.completion_tokens,
                                          cost, c.latency_ms, score, reason))
            # verifier-passed answers rank above rejected ones when picking a fallback
            rank = score + (1.0 if ok else 0.0)
            if best is None or rank > best[0]:
                best = (rank, model, c)
            if ok:
                return self._result(request_id, task, model, c, score, total_cost, t0, attempts, degraded=False)

        if best is None:
            raise AllModelsFailed(f"no model in route '{task}' produced an answer: " +
                                  "; ".join(f"{a.model}: {a.reason}" for a in attempts))
        _, model, c = best
        return self._result(request_id, task, model, c, conf.score(c), total_cost, t0, attempts, degraded=True)

    @staticmethod
    def _result(request_id, task, model, c, score, cost, t0, attempts, degraded) -> RouteResult:
        return RouteResult(request_id, task, model, c.text, score, c.prompt_tokens, c.completion_tokens, cost,
                           (time.perf_counter() - t0) * 1000, attempts, degraded)
