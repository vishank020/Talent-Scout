"""Wave 4 stretch good-to-have (PLAN.md), D-028: the second `interrupt()`,
pausing after `plan` but before any real jobs-API call so the caller can
approve the search plan or ask for changes. Fully offline, same
fake-LLM/fake-Adzuna pattern as tests/test_graph_e2e.py.

test_graph_e2e.py, test_edge_cases.py and test_currency_memory.py all
auto-approve this pause with a blank response via their own
`_auto_approve_plan` helper, since they're testing something else. This
file is the dedicated coverage for the pause itself: what the interrupt
shows, approving as-is, and asking for changes.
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


def _thread_config():
    return {"configurable": {"thread_id": str(uuid.uuid4())}}


def _fake_search_adzuna(**kwargs) -> dict:
    # Distinct (title, company, location) per posting -- `add_postings`
    # dedupes on that normalised key, and three postings that only differ by
    # id would collapse to one, falsely triggering a broaden round.
    postings = [
        make_posting("p1", company="Acme"),
        make_posting("p2", company="Globex"),
        make_posting("p3", company="Initech"),
    ]
    return {"ok": True, "count": len(postings), "postings": postings, "error": None}


def _install_common_fakes(monkeypatch, *, plan_dispatch):
    def fake_call_structured(prompt, schema):
        if schema is ClarityCheck:
            return ClarityCheck(is_clear=True, questions=[])
        if schema is SearchPlan:
            return plan_dispatch(prompt)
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
    fake_model = FakeToolCallingModel(
        [
            tool_call_message(
                "search_jobs",
                {"title": "Data Analyst", "country": "in", "where": "Bangalore", "max_days_old": 30, "page": 1},
                "call_1",
            ),
            final_message("Found enough postings."),
        ]
    )
    monkeypatch.setattr(graph_module, "bind_tools", lambda tools: fake_model)


def test_plan_approval_interrupt_shows_the_drafted_plan(monkeypatch):
    plan = SearchPlan(
        title_variants=["Data Analyst"], country="in", location_query="Bangalore", max_days_old=30, target_postings=2
    )
    _install_common_fakes(monkeypatch, plan_dispatch=lambda prompt: plan)

    app = build_app()
    result = app.invoke(
        {"request": HiringRequest(raw_text="x", role="Data Analyst", location="Bangalore")},
        config=_thread_config(),
    )

    assert "__interrupt__" in result
    payload = result["__interrupt__"][0].value
    assert payload["type"] == "plan_approval"
    assert payload["plan"] == plan.model_dump()
    assert "message" in payload


def test_blank_response_approves_the_plan_as_is(monkeypatch):
    plan = SearchPlan(
        title_variants=["Data Analyst"], country="in", location_query="Bangalore", max_days_old=30, target_postings=2
    )
    _install_common_fakes(monkeypatch, plan_dispatch=lambda prompt: plan)

    app = build_app()
    config = _thread_config()
    first = app.invoke(
        {"request": HiringRequest(raw_text="x", role="Data Analyst", location="Bangalore")}, config=config
    )
    second = app.invoke(Command(resume=""), config=config)

    assert "__interrupt__" not in second
    assert second["plan"] == plan
    assert "Search plan approved as-is before searching." in second["brief"].run_notes.assumptions


def test_change_request_revises_the_plan_before_fetching(monkeypatch):
    """A non-blank resume must trigger exactly one extra SearchPlan call
    (the revision), and the *revised* plan -- not the original -- is what
    ends up in state and (by construction, since `fetch_agent` only ever
    reads `state['plan']`) what the fetch loop would search with."""
    original_plan = SearchPlan(
        title_variants=["Data Analyst"], country="in", location_query="Bangalore", max_days_old=30, target_postings=2
    )
    revised_plan = SearchPlan(
        title_variants=["Data Analyst", "Data Scientist"],
        country="in",
        location_query="Bangalore",
        max_days_old=60,
        target_postings=2,
    )
    plan_calls: list[str] = []

    def plan_dispatch(prompt: str) -> SearchPlan:
        plan_calls.append(prompt)
        if "Requested changes" in prompt:
            assert "Also look for Data Scientist roles" in prompt
            return revised_plan
        return original_plan

    _install_common_fakes(monkeypatch, plan_dispatch=plan_dispatch)

    app = build_app()
    config = _thread_config()
    first = app.invoke(
        {"request": HiringRequest(raw_text="x", role="Data Analyst", location="Bangalore")}, config=config
    )
    assert first["__interrupt__"][0].value["plan"] == original_plan.model_dump()
    assert len(plan_calls) == 1  # only plan()'s own call so far -- no duplicate from re-running approve_plan

    second = app.invoke(Command(resume="Also look for Data Scientist roles, and widen to 60 days"), config=config)

    assert "__interrupt__" not in second
    assert len(plan_calls) == 2  # exactly one revision call, made only after resume
    assert second["plan"] == revised_plan
    assumptions = second["brief"].run_notes.assumptions
    assert any("revised per user request" in a and "Data Scientist" in a for a in assumptions)
