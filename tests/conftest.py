import pytest

from llm_router.breaker import CircuitBreaker
from llm_router.config import RouterConfig
from llm_router.ledger import Ledger
from llm_router.providers import Completion, MockProvider
from llm_router.router import Router

BASE = {
    "models": {
        "cheap": {"provider": "mock", "model": "cheap-m", "input_price": 0.0, "output_price": 0.0},
        "mid": {"provider": "mock", "model": "mid-m", "input_price": 1.0, "output_price": 2.0},
        "big": {"provider": "mock", "model": "big-m", "input_price": 10.0, "output_price": 20.0},
    },
    "routes": {
        "chat": {"chain": ["cheap", "mid", "big"], "min_confidence": 0.6},
        "extraction": {"chain": ["cheap", "mid"], "min_confidence": 0.5, "verify": "json"},
    },
    "fallback": {"max_retries": 1, "breaker_threshold": 2, "breaker_cooldown_s": 60},
}


def good(text="fine answer", lp=-0.05, pt=100, ct=50):
    return Completion(text, pt, ct, mean_logprob=lp)


@pytest.fixture
def make_router():
    def _make(scripts: dict, config: dict | None = None, clock=None):
        cfg = RouterConfig.from_dict(config or BASE)
        providers = {name: MockProvider(name, list(scripts.get(name, []))) for name in cfg.models}
        breaker = CircuitBreaker(cfg.fallback.breaker_threshold, cfg.fallback.breaker_cooldown_s,
                                 **({"clock": clock} if clock else {}))
        return Router(cfg, providers, Ledger(), breaker, sleep=lambda _: None), providers

    return _make
