"""Good-to-have (PLAN.md stretch list, item 4): long-term `Store` memory for
currency. Fully offline, same fake-LLM/fake-Adzuna pattern as
tests/test_graph_e2e.py -- these just reuse the same `build_app()` instance
across two separate requests (two thread_ids) to prove the preference
survives past the first request's thread, unlike the checkpointer.
"""

from __future__ import annotations

import re
import uuid

from langgraph.types import Command

import talent_scout.analysis as analysis_module
import talent_scout.graph as graph_module
import talent_scout.tools as tools_module
from tests.helpers import FakeToolCallingModel, final_message, make_posting, tool_call_message
from talent_scout.graph import build_app
from talent_scout.models import (
    BatchAnalysis,
    BriefDraft,
    ClarityCheck,
    HiringRequest,
    InsightDraft,
    PostingAnnotation,
    SearchPlan,
)


def _fake_search_adzuna(**kwargs) -> dict:
    postings = [make_posting("p1"), make_posting("p2"), make_posting("p3")]
    return {"ok": True, "count": len(postings), "postings": postings, "error": None}


def _thread_config():
    return {"configurable": {"thread_id": str(uuid.uuid4())}}


def _auto_approve_plan(app, result, config):
    """Resumes past the plan-approval interrupt (D-028) with a blank
    response, approving the plan as-is -- unrelated to what this file tests."""
    if "__interrupt__" in result and result["__interrupt__"][0].value.get("type") == "plan_approval":
        result = app.invoke(Command(resume=""), config=config)
    return result


def _install_fakes(monkeypatch):
    plan = SearchPlan(
        title_variants=["Data Analyst"], country="in", location_query="Bangalore", max_days_old=30, target_postings=2
    )

    def fake_call_structured(prompt, schema):
        if schema is ClarityCheck:
            return ClarityCheck(is_clear=True, questions=[])
        if schema is SearchPlan:
            return plan
        if schema is BatchAnalysis:
            ids_in_prompt = re.findall(r"id=(\S+) \|", prompt)
            return BatchAnalysis(
                annotations=[
                    PostingAnnotation(posting_id=pid, is_relevant=True, skills=["SQL"]) for pid in ids_in_prompt
                ]
            )
        if schema is BriefDraft:
            return BriefDraft(
                summary="A fake but valid market summary.",
                insights=[InsightDraft(text="Demand looks steady.", fact_ids=["F1"])],
                outlook_reason="Based on the facts provided.",
            )
        raise AssertionError(f"unexpected schema: {schema}")

    monkeypatch.setattr(graph_module, "call_structured", fake_call_structured)
    monkeypatch.setattr(analysis_module, "call_structured", fake_call_structured)
    monkeypatch.setattr(tools_module, "search_adzuna", _fake_search_adzuna)
    monkeypatch.setattr(
        graph_module,
        "bind_tools",
        lambda tools: FakeToolCallingModel(
            [
                tool_call_message(
                    "search_jobs",
                    {"title": "Data Analyst", "country": "in", "where": "Bangalore", "max_days_old": 30, "page": 1},
                    "call_1",
                ),
                final_message("Found enough postings."),
            ]
        ),
    )


def test_currency_preference_is_remembered_across_requests(monkeypatch):
    _install_fakes(monkeypatch)
    app = build_app()  # one app instance -> one Store, shared across both requests below

    config1 = _thread_config()
    first = app.invoke(
        {"request": HiringRequest(raw_text="x", role="Data Analyst", location="Bangalore", currency="USD")},
        config=config1,
    )
    first = _auto_approve_plan(app, first, config1)
    assert first["request"].currency == "USD"
    assert not any("remembered" in a for a in first["brief"].run_notes.assumptions)

    # A second, separate request (new thread_id -- a fresh checkpointer
    # thread) from the same user, with no currency stated this time.
    config2 = _thread_config()
    second = app.invoke(
        {"request": HiringRequest(raw_text="y", role="Data Analyst", location="Bangalore")},
        config=config2,
    )
    second = _auto_approve_plan(app, second, config2)
    assert second["request"].currency == "USD"
    assert any("remembered" in a and "USD" in a for a in second["brief"].run_notes.assumptions)


def test_fresh_app_instance_has_no_memory(monkeypatch):
    """A brand-new `build_app()` call gets its own in-memory Store (same
    process-lifetime scope as `_default_checkpointer`), so it must not see a
    preference set through a different app instance."""
    _install_fakes(monkeypatch)
    app_one = build_app()
    config_one = _thread_config()
    result_one = app_one.invoke(
        {"request": HiringRequest(raw_text="x", role="Data Analyst", location="Bangalore", currency="GBP")},
        config=config_one,
    )
    _auto_approve_plan(app_one, result_one, config_one)

    app_two = build_app()
    config_two = _thread_config()
    result = app_two.invoke(
        {"request": HiringRequest(raw_text="y", role="Data Analyst", location="Bangalore")},
        config=config_two,
    )
    result = _auto_approve_plan(app_two, result, config_two)
    assert result["request"].currency is None
    assert not any("remembered" in a for a in result["brief"].run_notes.assumptions)
