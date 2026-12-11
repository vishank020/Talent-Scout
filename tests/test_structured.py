"""Tests for call_structured's same-model retry -- a second layer of
robustness alongside the cross-model fallback in llm.py's get_model() (see
DECISIONS.md D-014/D-016): some providers return None on malformed
structured output instead of raising, which the fallback mechanism alone
wouldn't catch. This retry does."""

from __future__ import annotations

import pytest
from pydantic import BaseModel

import talent_scout.structured as structured_module
from talent_scout.structured import MAX_STRUCTURED_ATTEMPTS, call_structured


class _Schema(BaseModel):
    value: str


class _FakeStructuredRunnable:
    def __init__(self, outcomes):
        self._outcomes = list(outcomes)
        self.calls = 0

    def invoke(self, prompt):
        self.calls += 1
        outcome = self._outcomes[self.calls - 1]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class _FakeModel:
    def __init__(self, outcomes):
        self._structured = _FakeStructuredRunnable(outcomes)

    def with_structured_output(self, schema):
        return self._structured


def test_succeeds_on_first_attempt(monkeypatch):
    fake = _FakeModel([_Schema(value="ok")])
    monkeypatch.setattr(structured_module, "get_model", lambda: fake)

    result = call_structured("prompt", _Schema)

    assert result == _Schema(value="ok")
    assert fake._structured.calls == 1


def test_retries_once_after_a_failure_then_succeeds(monkeypatch):
    fake = _FakeModel([ValueError("malformed output"), _Schema(value="ok")])
    monkeypatch.setattr(structured_module, "get_model", lambda: fake)

    result = call_structured("prompt", _Schema)

    assert result == _Schema(value="ok")
    assert fake._structured.calls == 2


def test_raises_the_last_error_once_attempts_are_exhausted(monkeypatch):
    fake = _FakeModel([ValueError("first failure"), ValueError("second failure")])
    monkeypatch.setattr(structured_module, "get_model", lambda: fake)

    with pytest.raises(ValueError, match="second failure"):
        call_structured("prompt", _Schema)

    assert fake._structured.calls == MAX_STRUCTURED_ATTEMPTS
