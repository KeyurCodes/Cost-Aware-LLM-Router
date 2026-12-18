import json
import threading
import urllib.request

from llm_router.server import serve

from .conftest import good


def _post(port, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        return json.load(r), dict(r.headers)


def test_openai_compatible_endpoint(make_router):
    router, _ = make_router({"cheap": [good(lp=-2.0)], "mid": [good("hi from mid")]})
    httpd = serve(router, port=0)
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        body, headers = _post(port, {"model": "router/chat", "messages": [{"role": "user", "content": "hi"}]})
        assert body["choices"][0]["message"]["content"] == "hi from mid"
        assert body["x_router"]["route_model"] == "mid"
        assert headers["X-Router-Model"] == "mid"
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/spend?by=model") as r:
            rows = json.load(r)["rows"]
        assert {row["model"] for row in rows} == {"cheap", "mid"}
        body, _ = _post(port, {"model": "router/auto", "messages": [{"role": "user", "content": "Extract the total as JSON"}]})
        assert body["x_router"]["task"] == "extraction"
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz") as r:
            assert json.load(r)["status"] == "ok"
    finally:
        httpd.shutdown()
