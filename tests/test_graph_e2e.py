"""End-to-end graph tests, fully offline: `call_structured`, `bind_tools` and
the Adzuna client are all faked, so no API key and no network access is
needed. These exercise exactly the two scenarios the PDF asks for as sample
runs:

  1. A clear request ("Data Analyst, Bangalore") that goes straight through.
  2. An ambiguous request ("Engineer, Texas") that triggers the clarify pause
     and resumes correctly on the same thread.
"""

from __future__ import annotations

import uuid

from langgraph.types import Command

import talent_scout.graph as graph_module
import talent_scout.tools as tools_module
from tests.helpers import FakeToolCallingModel, final_message, make_posting, tool_call_message
from talent_scout.graph import build_app
from talent_scout.models import ClarityCheck, HiringRequest, SearchPlan


def _fake_search_adzuna(**kwargs) -> dict:
    postings = [
        make_posting("p1", title="Data Analyst", salary_min=600000, salary_max=900000),
        make_posting("p2", title="Business Data Analyst"),
        make_posting("p3", title="Data Analyst II", salary_min=700000),
    ]
    return {"ok": True, "count": len(postings), "postings": postings, "error": None}


def _install_fake_tool_calling_model(monkeypatch, tool_args: dict):
    fake_model = FakeToolCallingModel(
        [
            tool_call_message("search_jobs", tool_args, "call_1"),
            final_message("Found enough postings."),
        ]
    )
    monkeypatch.setattr(graph_module, "bind_tools", lambda tools: fake_model)
    return fake_model


def _thread_config():
    return {"configurable": {"thread_id": str(uuid.uuid4())}}


def test_clear_request_goes_straight_through(monkeypatch):
    def fake_call_structured(prompt, schema):
        if schema is ClarityCheck:
            return ClarityCheck(is_clear=True, questions=[], reasoning="Role and city are specific.")
        if schema is SearchPlan:
            return SearchPlan(
                title_variants=["Data Analyst"],
                country="in",
                location_query="Bangalore",
                max_days_old=30,
                target_postings=2,
            )
        raise AssertionError(f"unexpected schema in clear-request test: {schema}")

    monkeypatch.setattr(graph_module, "call_structured", fake_call_structured)
    monkeypatch.setattr(tools_module, "search_adzuna", _fake_search_adzuna)
    _install_fake_tool_calling_model(
        monkeypatch,
        {"title": "Data Analyst", "country": "in", "where": "Bangalore", "max_days_old": 30, "page": 1},
    )

    app = build_app()
    request = HiringRequest(raw_text="Data Analyst, Bangalore", role="Data Analyst", location="Bangalore")
    result = app.invoke({"request": request}, config=_thread_config())

    assert "__interrupt__" not in result
    assert result["qa_log"] == []
    brief = result["brief"]
    assert brief.run_notes.postings_fetched == 3
    assert brief.run_notes.broaden_attempts == 0


def test_ambiguous_request_pauses_then_resumes(monkeypatch):
    clarity_calls = {"n": 0}

    def fake_call_structured(prompt, schema):
        if schema is ClarityCheck:
            clarity_calls["n"] += 1
            if clarity_calls["n"] == 1:
                return ClarityCheck(
                    is_clear=False,
                    questions=[
                        "Which engineering discipline (software, mechanical, civil, ...)?",
                        "Which city in Texas, or statewide?",
                    ],
                    reasoning="Engineer and Texas are both too broad to search.",
                )
            return ClarityCheck(is_clear=True, questions=[], reasoning="Clarified by the user's answer.")
        if schema is SearchPlan:
            return SearchPlan(
                title_variants=["Software Engineer"],
                country="us",
                location_query="Austin, TX",
                max_days_old=30,
                target_postings=2,
            )
        raise AssertionError(f"unexpected schema in ambiguous-request test: {schema}")

    monkeypatch.setattr(graph_module, "call_structured", fake_call_structured)
    monkeypatch.setattr(tools_module, "search_adzuna", _fake_search_adzuna)
    _install_fake_tool_calling_model(
        monkeypatch,
        {"title": "Software Engineer", "country": "us", "where": "Austin, TX", "max_days_old": 30, "page": 1},
    )

    app = build_app()
    config = _thread_config()
    request = HiringRequest(raw_text="Engineer, Texas", role="Engineer", location="Texas")

    first = app.invoke({"request": request}, config=config)

    assert "__interrupt__" in first
    questions = first["__interrupt__"][0].value["questions"]
    assert len(questions) == 2
    assert "discipline" in questions[0].lower()

    answers = ["Software engineer", "Austin only"]
    second = app.invoke(Command(resume=answers), config=config)

    assert "__interrupt__" not in second
    assert [qa.answer for qa in second["qa_log"]] == answers
    assert second["clarification_rounds"] == 1
    brief = second["brief"]
    assert brief.run_notes.postings_fetched == 3
    assert len(second["qa_log"]) == 2


def test_fetch_loop_respects_round_cap_without_the_model_stopping(monkeypatch):
    """If the model never stops calling tools, fetch_rounds must still cap
    the loop so the graph doesn't hang (our own robustness guarantee)."""

    def fake_call_structured(prompt, schema):
        if schema is ClarityCheck:
            return ClarityCheck(is_clear=True, questions=[])
        if schema is SearchPlan:
            return SearchPlan(
                title_variants=["Data Analyst"],
                country="in",
                location_query="Bangalore",
                max_days_old=30,
                target_postings=1000,  # unreachable, so the model "keeps trying"
            )
        raise AssertionError(schema)

    monkeypatch.setattr(graph_module, "call_structured", fake_call_structured)
    monkeypatch.setattr(tools_module, "search_adzuna", _fake_search_adzuna)

    always_calls_tool = FakeToolCallingModel(
        [
            tool_call_message(
                "search_jobs",
                {"title": "Data Analyst", "country": "in", "where": "Bangalore", "max_days_old": 30, "page": i},
                f"call_{i}",
            )
            for i in range(1, 20)  # far more than MAX_FETCH_ROUNDS
        ]
    )
    monkeypatch.setattr(graph_module, "bind_tools", lambda tools: always_calls_tool)

    app = build_app()
    result = app.invoke(
        {"request": HiringRequest(raw_text="x", role="Data Analyst", location="Bangalore")},
        config=_thread_config(),
    )

    assert "brief" in result
    # Each broaden attempt (capped at MAX_BROADEN_RETRIES) adds exactly one
    # more fetch_agent call after the tool-call cap is first hit, because
    # broaden -> fetch_agent is unconditional and only re-checked by
    # route_fetch afterwards. So the true bound is the two caps combined.
    assert result["fetch_rounds"] <= graph_module.MAX_FETCH_ROUNDS + graph_module.MAX_BROADEN_RETRIES
    assert result["retries"] == graph_module.MAX_BROADEN_RETRIES
