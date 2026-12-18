import pytest

from llm_router.classifier import classify
from llm_router.config import RouterConfig

from .conftest import BASE


@pytest.mark.parametrize(
    "prompt,task",
    [
        ("Write a Python function to merge two lists", "code"),
        ("Extract the invoice number and total as JSON", "extraction"),
        ("Summarize this article in three bullet points", "summarization"),
        ("Compare and analyze the trade-offs step by step", "reasoning"),
        ("hey, how's it going?", "chat"),
    ],
)
def test_classify(prompt, task):
    assert classify([{"role": "user", "content": prompt}]) == task


def test_long_unlabelled_input_is_summarization():
    assert classify([{"role": "user", "content": "lorem ipsum " * 500}]) == "summarization"


def test_config_rejects_unknown_model():
    bad = {**BASE, "routes": {"chat": {"chain": ["nope"]}}}
    with pytest.raises(ValueError, match="unknown model"):
        RouterConfig.from_dict(bad)


def test_config_requires_judge_for_llm_verifier():
    bad = {**BASE, "routes": {"chat": {"chain": ["cheap"], "verify": "llm"}}}
    with pytest.raises(ValueError, match="judge"):
        RouterConfig.from_dict(bad)


def test_shipped_config_loads():
    from pathlib import Path

    cfg = RouterConfig.load(Path(__file__).resolve().parent.parent / "router.yaml")
    assert cfg.routes["extraction"].verify == "json"
    assert cfg.models["local-small"].cost(1_000_000, 1_000_000) == 0
