"""Smoke tests for the Wave 4 Streamlit UI, using Streamlit's own
`AppTest` harness -- fully offline, same fake-LLM/fake-Adzuna pattern as
tests/test_graph_e2e.py, just driving the browser-facing script instead of
calling `build_app()` directly."""

from __future__ import annotations

import json
import re
from pathlib import Path

from streamlit.testing.v1 import AppTest

import talent_scout.analysis as analysis_module
import talent_scout.graph as graph_module
import talent_scout.tools as tools_module
from tests.helpers import FakeToolCallingModel, final_message, make_posting, tool_call_message
from talent_scout.models import (
    BatchAnalysis,
    BriefDraft,
    ClarityCheck,
    HiringRequest,
    InsightDraft,
    PostingAnnotation,
    SearchPlan,
)

APP_PATH = str(Path(__file__).resolve().parent.parent / "talent_scout" / "streamlit_app.py")


def _install_fake_llm(monkeypatch, *, plan: SearchPlan, clarity_queue: list[ClarityCheck] | None = None):
    clarity_queue = list(clarity_queue or [ClarityCheck(is_clear=True, questions=[])])

    def fake_call_structured(prompt, schema):
        if schema is HiringRequest:
            raw_text = re.search(r"Request: '(.+)'$", prompt).group(1)
            role, _, location = raw_text.partition(",")
            return HiringRequest(raw_text=raw_text, role=role.strip(), location=location.strip() or None)
        if schema is ClarityCheck:
            return clarity_queue.pop(0) if len(clarity_queue) > 1 else clarity_queue[0]
        if schema is SearchPlan:
            return plan
        if schema is BatchAnalysis:
            ids_in_prompt = re.findall(r"id=(\S+) \|", prompt)
            return BatchAnalysis(
                annotations=[PostingAnnotation(posting_id=pid, is_relevant=True, skills=["SQL"]) for pid in ids_in_prompt]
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


def _fake_search_adzuna(**kwargs) -> dict:
    postings = [make_posting("p1"), make_posting("p2", company="Globex"), make_posting("p3", company="Initech")]
    return {"ok": True, "count": len(postings), "postings": postings, "error": None}


def _install_single_fetch_round(monkeypatch, tool_args: dict):
    fake_model = FakeToolCallingModel(
        [tool_call_message("search_jobs", tool_args, "call_1"), final_message("Found enough postings.")]
    )
    monkeypatch.setattr(graph_module, "bind_tools", lambda tools: fake_model)


def test_clear_request_renders_a_brief(monkeypatch):
    plan = SearchPlan(
        title_variants=["Data Analyst"], country="in", location_query="Bangalore", max_days_old=30, target_postings=2
    )
    _install_fake_llm(monkeypatch, plan=plan)
    monkeypatch.setattr(tools_module, "search_adzuna", _fake_search_adzuna)
    _install_single_fetch_round(
        monkeypatch, {"title": "Data Analyst", "country": "in", "where": "Bangalore", "max_days_old": 30, "page": 1}
    )

    at = AppTest.from_file(APP_PATH)
    at.run()
    assert not at.exception

    at.text_input(key="raw_text").input("Data Analyst, Bangalore").run()
    at.button[0].click().run()  # "Search"

    # No clarifying questions needed, but the plan-approval pause (D-028)
    # always happens -- approve it as-is (blank change request).
    assert not at.exception
    assert json.loads(at.json[0].value) == plan.model_dump()
    at.form_submit_button[0].click().run()  # "Continue"

    assert not at.exception
    markdown_text = "\n".join(m.value for m in at.markdown)
    assert "Talent Market Brief" in markdown_text
    assert "A fake but valid market summary." in markdown_text
    assert "Jobs by [Adzuna]" in markdown_text


def test_ambiguous_request_shows_a_question_form(monkeypatch):
    plan = SearchPlan(
        title_variants=["Software Engineer"],
        country="us",
        location_query="Austin, TX",
        max_days_old=30,
        target_postings=2,
    )
    _install_fake_llm(
        monkeypatch,
        plan=plan,
        clarity_queue=[
            ClarityCheck(is_clear=False, questions=["Which engineering discipline?", "Which city?"]),
            ClarityCheck(is_clear=True, questions=[]),
        ],
    )
    monkeypatch.setattr(tools_module, "search_adzuna", _fake_search_adzuna)
    _install_single_fetch_round(
        monkeypatch, {"title": "Software Engineer", "country": "us", "where": "Austin, TX", "max_days_old": 30, "page": 1}
    )

    at = AppTest.from_file(APP_PATH)
    at.run()

    at.text_input(key="raw_text").input("Engineer, Texas").run()
    at.button[0].click().run()

    assert not at.exception
    info_text = "\n".join(i.value for i in at.info)
    assert "needs a bit more detail" in info_text
    # One text_input per question, inside the clarify form (plus the raw_text box).
    question_inputs = [ti for ti in at.text_input if ti.key and ti.key.startswith("answer_")]
    assert len(question_inputs) == 2

    question_inputs[0].input("Software engineer")
    question_inputs[1].input("Austin only")
    at.form_submit_button[0].click()
    at.run()

    # Clarified -> the plan-approval pause (D-028) comes next; approve as-is.
    assert not at.exception
    at.form_submit_button[0].click().run()  # "Continue"

    assert not at.exception
    markdown_text = "\n".join(m.value for m in at.markdown)
    assert "Talent Market Brief" in markdown_text


def test_second_clarify_round_does_not_leak_the_first_rounds_answers(monkeypatch):
    """Regression test for a bug found via a real run: round 1 asked 3
    questions, the user answered only the first and left two blank; round 2
    then asked 2 different questions, but reused the same widget keys
    (answer_0, answer_1), so round 2's boxes opened pre-filled with round
    1's leftover text instead of blank -- producing a garbled run-notes log
    like "Q: seniority? A: mumbai"."""
    plan = SearchPlan(
        title_variants=["Frontend Engineer"], country="in", location_query="Mumbai", max_days_old=30, target_postings=2
    )
    _install_fake_llm(
        monkeypatch,
        plan=plan,
        clarity_queue=[
            ClarityCheck(
                is_clear=False,
                questions=["What is the preferred location?", "What seniority?", "Remote, hybrid, or on-site?"],
            ),
            ClarityCheck(is_clear=False, questions=["What seniority?", "Remote, hybrid, or on-site?"]),
            ClarityCheck(is_clear=True, questions=[]),
        ],
    )
    monkeypatch.setattr(tools_module, "search_adzuna", _fake_search_adzuna)
    _install_single_fetch_round(
        monkeypatch, {"title": "Frontend Engineer", "country": "in", "where": "Mumbai", "max_days_old": 30, "page": 1}
    )

    at = AppTest.from_file(APP_PATH)
    at.run()

    at.text_input(key="raw_text").input("frontend engineer").run()
    at.button[0].click().run()

    # Round 1: answer only the first question, leave the other two blank.
    # (Form-contained widgets only commit on submit, not on .run() -- so no
    # .run() between .input() and the submit click, same as the other test.)
    round1_inputs = [ti for ti in at.text_input if ti.key and ti.key.startswith("answer_")]
    assert len(round1_inputs) == 3
    round1_inputs[0].input("mumbai")
    at.form_submit_button[0].click()
    at.run()

    # Round 2 asks 2 (different) questions -- its boxes must start blank,
    # not carrying over "mumbai" from round 1's first box.
    round2_inputs = [ti for ti in at.text_input if ti.key and ti.key.startswith("answer_")]
    assert len(round2_inputs) == 2
    assert all(ti.value in (None, "") for ti in round2_inputs)
