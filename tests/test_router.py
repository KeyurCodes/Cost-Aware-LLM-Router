import pytest

from llm_router.providers import Completion, ProviderError
from llm_router.router import AllModelsFailed

from .conftest import good

MSG = [{"role": "user", "content": "hello there"}]


def test_cheapest_confident_model_wins(make_router):
    router, providers = make_router({"cheap": [good()]})
    r = router.route(MSG, task="chat")
    assert r.model == "cheap" and r.cost_usd == 0 and not r.degraded
    assert providers["mid"].calls == 0


def test_low_confidence_escalates(make_router):
    router, _ = make_router({"cheap": [good(lp=-2.0)], "mid": [good()]})
    r = router.route(MSG, task="chat")
    assert r.model == "mid"
    assert [a.outcome for a in r.attempts] == ["escalated", "accepted"]
    assert r.cost_usd == pytest.approx((100 * 1.0 + 50 * 2.0) / 1e6)


def test_hedging_lowers_confidence(make_router):
    router, _ = make_router({"cheap": [good("I'm not sure, it might be possibly X. I think.", lp=-0.1)], "mid": [good()]})
    assert router.route(MSG, task="chat").model == "mid"


def test_verifier_rejects_invalid_json(make_router):
    router, _ = make_router({"cheap": [good("name: Asha")], "mid": [good('```json\n{"name": "Asha"}\n```')]})
    r = router.route(MSG, task="extraction")
    assert r.model == "mid"
    assert "invalid JSON" in r.attempts[0].reason


def test_transient_error_is_retried_on_same_model(make_router):
    router, providers = make_router({"cheap": [ProviderError("503"), good()]})
    r = router.route(MSG, task="chat")
    assert r.model == "cheap" and providers["cheap"].calls == 2


def test_permanent_error_fails_over_without_retry(make_router):
    router, providers = make_router({"cheap": [ProviderError("401", transient=False)], "mid": [good()]})
    r = router.route(MSG, task="chat")
    assert r.model == "mid" and providers["cheap"].calls == 1
    assert r.attempts[0].outcome == "error"


def test_circuit_breaker_skips_failing_model_then_recovers(make_router):
    now = [0.0]
    err = ProviderError("down", transient=False)
    router, providers = make_router({"cheap": [err, err], "mid": [good()] * 4}, clock=lambda: now[0])
    router.route(MSG, task="chat")
    router.route(MSG, task="chat")  # second failure opens the breaker
    r = router.route(MSG, task="chat")
    assert r.attempts[0].outcome == "skipped" and providers["cheap"].calls == 2
    now[0] = 61  # cooldown passed: cheap is probed again (and now succeeds by default)
    r = router.route(MSG, task="chat")
    assert r.model == "cheap"


def test_returns_best_answer_when_nothing_meets_bar(make_router):
    router, _ = make_router({"cheap": [good(lp=-3)], "mid": [good(lp=-1.0)], "big": [good(lp=-2)]})
    r = router.route(MSG, task="chat")
    assert r.degraded and r.model == "mid"
    assert [a.outcome for a in r.attempts] == ["escalated", "escalated", "rejected"]


def test_all_models_failing_raises(make_router):
    e = ProviderError("down", transient=False)
    router, _ = make_router({"cheap": [e], "mid": [e], "big": [e]})
    with pytest.raises(AllModelsFailed):
        router.route(MSG, task="chat")


def test_ledger_attributes_spend_by_model_and_task(make_router):
    router, _ = make_router({"cheap": [good(lp=-2.0), good()], "mid": [good()]})
    r1 = router.route(MSG, task="chat")
    router.route(MSG, task="chat")
    by_model = {row["model"]: row for row in router.ledger.spend("model")}
    assert by_model["mid"]["calls"] == 1 and by_model["cheap"]["calls"] == 2
    assert by_model["mid"]["cost_usd"] == pytest.approx(0.0002)
    assert router.ledger.spend("task")[0]["task"] == "chat"
    assert [c["outcome"] for c in router.ledger.request(r1.request_id)] == ["escalated", "accepted"]


def test_unknown_task_falls_back_to_chat(make_router):
    router, _ = make_router({})
    assert router.route(MSG, task="poetry").task == "chat"


def test_truncated_and_empty_answers_escalate(make_router):
    router, _ = make_router({"cheap": [Completion("", 10, 0)], "mid": [Completion("long...", 10, 50, mean_logprob=-0.05, finish_reason="length")]})
    r = router.route(MSG, task="chat")
    assert r.model == "big"
