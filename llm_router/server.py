"""OpenAI-compatible HTTP gateway (standard library only).

    POST /v1/chat/completions   route a chat request; existing OpenAI clients work by changing base_url
    GET  /v1/spend?by=model     spend grouped by model, task or outcome
    GET  /v1/requests/<id>      every attempt made for one request
    GET  /healthz               liveness plus circuit-breaker state

Extra request fields: "task" (skip classification), "min_confidence" (override the route).
The model field is ignored unless it names a task ("router/code"), since the router picks the model.
Routing details are returned in the "x_router" field and the X-Router-* response headers.
"""

from __future__ import annotations

import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from .router import AllModelsFailed, Router


def make_handler(router: Router):
    class Handler(BaseHTTPRequestHandler):
        server_version = "llm-router/0.1"

        def _send(self, code: int, body: dict, headers: dict | None = None) -> None:
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, fmt, *args):  # quieter default logging
            pass

        def do_GET(self):
            url = urlparse(self.path)
            if url.path == "/healthz":
                return self._send(200, {"status": "ok", "breakers": router.breaker.state()})
            if url.path == "/v1/spend":
                by = parse_qs(url.query).get("by", ["model"])[0]
                try:
                    return self._send(200, {"by": by, "rows": router.ledger.spend(by)})
                except ValueError as e:
                    return self._send(400, {"error": {"message": str(e)}})
            if url.path.startswith("/v1/requests/"):
                return self._send(200, {"calls": router.ledger.request(url.path.rsplit("/", 1)[-1])})
            self._send(404, {"error": {"message": "not found"}})

        def do_POST(self):
            if urlparse(self.path).path != "/v1/chat/completions":
                return self._send(404, {"error": {"message": "not found"}})
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                messages = body["messages"]
            except (json.JSONDecodeError, KeyError):
                return self._send(400, {"error": {"message": "body must be JSON with a 'messages' list"}})
            if body.get("stream"):
                return self._send(400, {"error": {"message": "streaming is not supported"}})
            task = body.get("task")
            model = body.get("model", "")
            if not task and model.startswith("router/"):
                task = model.split("/", 1)[1]
            if task == "auto":
                task = None  # classify
            try:
                r = router.route(messages, task=task, max_tokens=body.get("max_tokens", 1024),
                                 temperature=body.get("temperature", 0.0), min_confidence=body.get("min_confidence"))
            except AllModelsFailed as e:
                return self._send(503, {"error": {"message": str(e), "type": "all_models_failed"}})
            self._send(
                200,
                {
                    "id": f"chatcmpl-{r.request_id}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": router.config.models[r.model].model,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": r.text}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": r.prompt_tokens, "completion_tokens": r.completion_tokens,
                              "total_tokens": r.prompt_tokens + r.completion_tokens},
                    "x_router": {
                        "request_id": r.request_id, "task": r.task, "route_model": r.model,
                        "confidence": round(r.confidence, 3), "cost_usd": round(r.cost_usd, 8),
                        "degraded": r.degraded, "attempts": [a.__dict__ for a in r.attempts],
                    },
                },
                {"X-Router-Model": r.model, "X-Router-Task": r.task, "X-Router-Cost-USD": f"{r.cost_usd:.8f}"},
            )

    return Handler


def serve(router: Router, host: str = "127.0.0.1", port: int = 8080) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(router))
