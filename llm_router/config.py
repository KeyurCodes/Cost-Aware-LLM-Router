from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class ModelConfig:
    name: str
    provider: str
    model: str
    base_url: str = ""
    api_key_env: str | None = None
    input_price: float = 0.0  # USD per 1M tokens
    output_price: float = 0.0

    def cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (prompt_tokens * self.input_price + completion_tokens * self.output_price) / 1_000_000


@dataclass
class RouteConfig:
    chain: list[str]
    min_confidence: float = 0.5
    verify: str | None = None  # "json" | "llm" | None


@dataclass
class FallbackConfig:
    max_retries: int = 1
    breaker_threshold: int = 3
    breaker_cooldown_s: float = 30.0


@dataclass
class RouterConfig:
    models: dict[str, ModelConfig]
    routes: dict[str, RouteConfig]
    fallback: FallbackConfig = field(default_factory=FallbackConfig)
    ledger: str = ":memory:"
    judge: str | None = None  # model used by `verify: llm`

    def validate(self) -> None:
        if "chat" not in self.routes:
            raise ValueError("config must define a 'chat' route (used as the default)")
        for task, route in self.routes.items():
            if not route.chain:
                raise ValueError(f"route '{task}' has an empty chain")
            for m in route.chain:
                if m not in self.models:
                    raise ValueError(f"route '{task}' references unknown model '{m}'")
            if route.verify == "llm" and not self.judge:
                raise ValueError(f"route '{task}' uses verify: llm but no top-level 'judge' model is set")
        if self.judge and self.judge not in self.models:
            raise ValueError(f"judge references unknown model '{self.judge}'")

    @classmethod
    def from_dict(cls, d: dict) -> "RouterConfig":
        cfg = cls(
            models={name: ModelConfig(name=name, **m) for name, m in d["models"].items()},
            routes={task: RouteConfig(**r) for task, r in d["routes"].items()},
            fallback=FallbackConfig(**d.get("fallback", {})),
            ledger=d.get("ledger", ":memory:"),
            judge=d.get("judge"),
        )
        cfg.validate()
        return cfg

    @classmethod
    def load(cls, path: str | Path) -> "RouterConfig":
        return cls.from_dict(yaml.safe_load(Path(path).read_text()))
