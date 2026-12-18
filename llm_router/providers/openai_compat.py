"""Ollama, Fireworks AI, OpenAI and LiteLLM all expose the OpenAI chat-completions API."""

from __future__ import annotations

import json
import socket
import time
import urllib.error
import urllib.request

from .base import Completion, ProviderError


class OpenAICompatibleProvider:
    def __init__(self, base_url: str, model: str, api_key: str | None = None, timeout: float = 60.0, logprobs: bool = True):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.logprobs = logprobs

    def complete(self, messages, *, max_tokens=1024, temperature=0.0, json_mode=False) -> Completion:
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature}
        if self.logprobs:
            body["logprobs"] = True
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(f"{self.base_url}/chat/completions", data=json.dumps(body).encode(), headers=headers)
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.load(resp)
        except urllib.error.HTTPError as e:
            transient = e.code == 429 or e.code >= 500
            raise ProviderError(f"HTTP {e.code} from {self.base_url}: {e.read()[:200]!r}", transient=transient) from e
        except (urllib.error.URLError, socket.timeout, ConnectionError) as e:
            raise ProviderError(f"cannot reach {self.base_url}: {e}", transient=True) from e
        latency = (time.perf_counter() - t0) * 1000

        choice = data["choices"][0]
        usage = data.get("usage") or {}
        mean_lp = None
        content_lps = ((choice.get("logprobs") or {}).get("content")) or []
        if content_lps:
            vals = [t["logprob"] for t in content_lps if t.get("logprob") is not None]
            mean_lp = sum(vals) / len(vals) if vals else None
        return Completion(
            text=choice["message"].get("content") or "",
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            latency_ms=latency,
            mean_logprob=mean_lp,
            finish_reason=choice.get("finish_reason") or "stop",
        )
