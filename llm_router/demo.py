"""Offline demo: the full router with simulated models, so it runs without Ollama or an API key.

The simulated local model is cheap but unsure on hard prompts and occasionally returns bad JSON;
the hosted models are confident; hosted-medium goes down partway through to show failover
and the circuit breaker.
"""

from __future__ import annotations

import json
import random

from .breaker import CircuitBreaker
from .config import RouterConfig
from .ledger import Ledger
from .providers import Completion, MockProvider, ProviderError
from .router import Router

CONFIG = {
    "models": {
        "local-small": {"provider": "mock", "model": "llama3.2:3b", "input_price": 0, "output_price": 0},
        "hosted-medium": {"provider": "mock", "model": "llama-v3p1-8b", "input_price": 0.20, "output_price": 0.20},
        "hosted-large": {"provider": "mock", "model": "llama-v3p1-70b", "input_price": 0.90, "output_price": 0.90},
    },
    "routes": {
        "chat": {"chain": ["local-small", "hosted-medium"], "min_confidence": 0.5},
        "summarization": {"chain": ["local-small", "hosted-medium"], "min_confidence": 0.6},
        "extraction": {"chain": ["local-small", "hosted-medium", "hosted-large"], "min_confidence": 0.6, "verify": "json"},
        "code": {"chain": ["hosted-medium", "hosted-large"], "min_confidence": 0.7},
        "reasoning": {"chain": ["hosted-large"], "min_confidence": 0.0},
    },
    "fallback": {"max_retries": 0, "breaker_threshold": 2, "breaker_cooldown_s": 3600},
}

PROMPTS = [
    "Hi! What's a good name for a cat?",
    "Summarize this: The deploy failed because the migration locked the users table for 4 minutes.",
    "Extract the name and city as JSON: 'Asha moved to Pune in 2021.'",
    "Write a Python function that reverses a linked list.",
    "Compare and analyze the trade-offs of SQL vs NoSQL step by step.",
    "What's the capital of France?",
    "Extract the fields order_id and total as JSON from: order 991 cost $40.",
    "Fix this bug in my JavaScript: arr.lenght is undefined",
    "Summarize the key points of our meeting notes: ship v2 Friday, Asha owns QA.",
    "Tell me a fun fact about octopuses.",
    "Write a SQL query for the top 5 customers by revenue.",
    "Refactor this Python class to use dataclasses.",
]


def _tokens(s: str) -> int:
    return max(1, len(s) // 4)


def build_demo_router(seed: int = 7) -> Router:
    rng = random.Random(seed)
    json_calls = {"n": 0}

    def local(messages):
        prompt = messages[-1]["content"]
        if "JSON" in prompt:
            json_calls["n"] += 1
        if "JSON" in prompt and json_calls["n"] == 1:
            text = "Sure! name: Asha, city: Pune"  # not valid JSON -> verifier escalates
        elif any(w in prompt.lower() for w in ("trade-off", "analyze", "summarize the key")):
            text = "I'm not sure, it might be possibly about several things."
        else:
            text = json.dumps({"answer": "ok"}) if "JSON" in prompt else "Here you go: a short, direct answer."
        return Completion(text, _tokens(prompt), _tokens(text), latency_ms=rng.uniform(80, 200), mean_logprob=-0.2)

    def hosted(name, lp):
        def f(messages):
            prompt = messages[-1]["content"]
            text = json.dumps({"answer": "ok"}) if "JSON" in prompt else f"A complete answer from {name}."
            return Completion(text, _tokens(prompt) + 20, _tokens(text) + 150, latency_ms=rng.uniform(300, 900), mean_logprob=lp)
        return f

    # hosted-medium goes down after its 3rd call, to show failover and the circuit breaker
    outage = [None] * 3 + [ProviderError("HTTP 503 from provider", transient=True)] * 50
    medium = MockProvider("hosted-medium", default=hosted("hosted-medium", -0.15))
    medium.script.extend(x for x in outage)
    providers = {
        "local-small": MockProvider("local-small", default=local),
        "hosted-medium": medium,
        "hosted-large": MockProvider("hosted-large", default=hosted("hosted-large", -0.05)),
    }
    cfg = RouterConfig.from_dict(CONFIG)
    return Router(cfg, providers, Ledger(), CircuitBreaker(2, 3600), sleep=lambda _: None)


def run() -> None:
    router = build_demo_router()
    print(f"{'task':<14}{'answered by':<15}{'conf':>5}  {'cost $':>10}  path")
    for p in PROMPTS:
        r = router.route([{"role": "user", "content": p}])
        path = " → ".join(f"{a.model}:{a.outcome}" for a in r.attempts)
        flag = "  (degraded: best answer returned)" if r.degraded else ""
        print(f"{r.task:<14}{r.model:<15}{r.confidence:>5.2f}  {r.cost_usd:>10.6f}  {path}{flag}")
    print("\nSpend by model:")
    for row in router.ledger.spend("model"):
        print(f"  {row['model']:<15} calls={row['calls']:<3} tokens={row['prompt_tokens'] + row['completion_tokens']:<6} ${row['cost_usd']:.6f}")
    print("\nSpend by task:")
    for row in router.ledger.spend("task"):
        print(f"  {row['task']:<15} calls={row['calls']:<3} ${row['cost_usd']:.6f}")
    print("\nSpend by outcome (escalated = the price of trying a cheaper model first):")
    for row in router.ledger.spend("outcome"):
        print(f"  {row['outcome']:<15} calls={row['calls']:<3} ${row['cost_usd']:.6f}")
