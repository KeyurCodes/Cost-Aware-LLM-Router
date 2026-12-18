"""Estimate how much to trust an answer, without another model call.

Signals, combined into a score in [0, 1]:
* token log-probabilities (exp of the mean), when the provider returns them;
* hedging or refusal phrases in the text;
* truncation (finish_reason == "length") and empty answers.
"""

from __future__ import annotations

import math
import re

from .providers.base import Completion

_HEDGE = re.compile(r"\b(i('m| am) not sure|i don't know|i cannot be certain|might be|possibly|unclear|i think)\b", re.I)
_REFUSAL = re.compile(r"\b(i can('|no)t (help|assist|answer)|as an ai|i'm unable to|i am unable to)\b", re.I)


def score(c: Completion) -> float:
    text = c.text.strip()
    if not text:
        return 0.0
    base = math.exp(c.mean_logprob) if c.mean_logprob is not None else 0.75
    if c.finish_reason == "length":
        base *= 0.5
    if _REFUSAL.search(text):
        base *= 0.2
    hedges = len(_HEDGE.findall(text))
    base *= 0.85**hedges
    return max(0.0, min(1.0, base))
