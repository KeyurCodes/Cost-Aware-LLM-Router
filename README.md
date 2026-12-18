# Cost-Aware LLM Router

A gateway that sends each LLM request to the cheapest model that can handle it. A request goes to a **local** model (Ollama) or a **hosted** one (Fireworks AI, or any OpenAI-compatible API) based on its task type. If the answer's confidence is low or a verifier rejects it, the request escalates to a stronger model. If a provider is down, it fails over to the next one. Every call's tokens and cost are written to a ledger, so spend can be broken down by model and by task.

```
request ─► classify task ─► route chain (cheapest first)
                              │
              ┌───────────────▼───────────────┐
              │ breaker open? ── yes ─► skip   │
              │ call model (retry transient)   │── error ─► fail over to next model
              │ confidence ≥ threshold?        │── no ──► escalate
              │ verifier passes?               │── no ──► escalate
              └───────────────┬───────────────┘
                              ▼ yes
                     answer + ledger row per call
```

## Features

- **Task-based routing.** Rules classify each request as `chat`, `summarization`, `extraction`, `code` or `reasoning`, with no extra model call. Each task has its own model chain and confidence threshold in `router.yaml`. Callers can name the task themselves.
- **Confidence-based escalation.** The confidence score uses token log-probabilities when the provider returns them. It goes down for hedging, refusals, truncated output and empty answers. Below the route's threshold, the request moves up the chain.
- **Verifier layer.** `verify: json` checks that structured output parses. `verify: llm` uses a cheap judge model (LLM-as-judge). A rejected answer escalates the same way as a low-confidence one.
- **Failover.** Transient errors (timeouts, 429, 5xx) are retried with backoff. Permanent errors such as 401 fail over at once. A per-model circuit breaker skips a provider after repeated failures and probes it again after a cooldown.
- **Graceful degradation.** If no model meets the bar, the best answer seen is returned with `degraded: true` instead of an error.
- **Per-request token accounting.** Every call goes into a SQLite ledger, including escalated and failed ones. It records tokens, cost, latency, confidence and outcome. Spend can be grouped by `model`, `task` or `outcome`, which shows how much escalation costs.
- **OpenAI-compatible gateway.** Existing OpenAI SDK clients work by changing `base_url`.
- **Light dependencies.** Only PyYAML. The HTTP client and server use the standard library.

## Quick start

```bash
pip install -e ".[dev]"
llm-router demo      # offline: simulated local + hosted models, no keys needed
```

Sample demo output:

```
task          answered by     conf      cost $  path
chat          local-small     0.82    0.000000  local-small:accepted
extraction    hosted-medium   0.86    0.000038  local-small:escalated → hosted-medium:accepted
reasoning     hosted-large    0.95    0.000176  hosted-large:accepted
summarization local-small     0.50    0.000000  local-small:escalated → hosted-medium:error  (degraded: best answer returned)
code          hosted-large    0.95    0.000173  hosted-medium:error → hosted-large:accepted
code          hosted-large    0.95    0.000171  hosted-medium:skipped → hosted-large:accepted
```

The demo models are simulated. The numbers show how the router behaves, not how real models perform.

### With real models

```bash
ollama pull llama3.2:3b               # local model
export FIREWORKS_API_KEY=...          # hosted models

llm-router ask "Write a SQL query for the top 5 customers by revenue"
llm-router serve --port 8080          # OpenAI-compatible gateway
llm-router spend --by task
```

Change the models, prices, chains and thresholds in [`router.yaml`](router.yaml). Prices are USD per 1M tokens. Check your provider's current prices before relying on the cost numbers.

## Gateway API

| Endpoint | Description |
|---|---|
| `POST /v1/chat/completions` | OpenAI-compatible. Optional extra fields: `task` and `min_confidence`. Set `model` to `router/<task>` to skip classification. |
| `GET /v1/spend?by=model\|task\|outcome` | Spend report |
| `GET /v1/requests/<id>` | Every attempt made for one request |
| `GET /healthz` | Liveness and circuit-breaker state |

Responses add an `x_router` field (answering model, confidence, cost, attempts) and `X-Router-Model`, `X-Router-Task` and `X-Router-Cost-USD` headers.

```bash
curl -s localhost:8080/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"router/auto","messages":[{"role":"user","content":"Summarize: ..."}]}'
```

See [`examples/openai_client.py`](examples/openai_client.py) to use it from the OpenAI SDK.

## Using it as a library

```python
from llm_router import Router
from llm_router.config import RouterConfig

router = Router(RouterConfig.load("router.yaml"))
r = router.route([{"role": "user", "content": "Extract the date as JSON: shipped on 3 May"}])
print(r.text, r.model, r.confidence, r.cost_usd, r.attempts)
print(router.ledger.spend(by="model"))
```

## Project layout

```
llm_router/
  classifier.py   task classification rules
  config.py       router.yaml schema + validation
  confidence.py   logprob / hedging / truncation scoring
  verifier.py     JSON and LLM-as-judge verifiers
  breaker.py      per-model circuit breaker
  ledger.py       SQLite token + cost ledger
  router.py       escalation and failover logic
  server.py       OpenAI-compatible HTTP gateway
  providers/      OpenAI-compatible (Ollama, Fireworks, OpenAI, LiteLLM) + mock
  demo.py, cli.py
tests/            router behaviour, classifier, config, HTTP server
```

## Tests

```bash
pytest -q
```

## Docker

```bash
docker build -t llm-router .
docker run --rm -p 8080:8080 -e FIREWORKS_API_KEY llm-router
```

To reach Ollama on the host from inside the container, set `base_url` to `http://host.docker.internal:11434/v1`.
