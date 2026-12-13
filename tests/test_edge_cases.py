"""Wave 3: the PDF's five named edge cases (Step 6), each exercised through
the *full compiled graph* (`build_app`), not just the unit it lives in --
proving the whole pipeline doesn't crash or return garbage on:

  1. >200 postings (batch-then-merge, inside a real run).
  2. A niche role / very few postings (broaden twice, proceed, Low confidence).
  3. Jobs API errors that persist through retries (continue with partial
     data, and note it).
  4. A vague request *and* a vague answer (clarify loop capped at 2 rounds,
     then proceed with a stated assumption).
  5. Messy salary data (hourly/monthly/implausible/predicted/missing, all in
     one run).

Every LLM call (`call_structured` in both graph.py and analysis.py, plus
`bind_tools`) and the Adzuna client are faked, so these run fully offline.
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
    ConfidenceTag,
    HiringOutlookLabel,
    HiringRequest,
    InsightDraft,
    PostingAnnotation,
    SearchPlan,
)


def _thread_config() -> dict:
    return {"configurable": {"thread_id": str(uuid.uuid4())}}


def _install_fake_llm(monkeypatch, *, plan: SearchPlan, clarity_queue: list[ClarityCheck] | None = None):
    """Same one-dispatcher-for-everything approach as test_graph_e2e.py: every
    posting id found in a BatchAnalysis prompt is marked relevant, whatever
    batch it came from, so this works unmodified for a >200-posting run split
    into several batches."""
    clarity_queue = list(clarity_queue or [ClarityCheck(is_clear=True, questions=[])])

    def fake_call_structured(prompt, schema):
        if schema is ClarityCheck:
            return clarity_queue.pop(0) if len(clarity_queue) > 1 else clarity_queue[0]
        if schema is SearchPlan:
            return plan
        if schema is BatchAnalysis:
            ids_in_prompt = re.findall(r"id=(\S+) \|", prompt)
            return BatchAnalysis(
                annotations=[
                    PostingAnnotation(posting_id=pid, is_relevant=True, skills=["SQL"])
                    for pid in ids_in_prompt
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
    return fake_call_structured


def _install_single_fetch_round(monkeypatch, tool_args: dict):
    """The model calls search_jobs exactly once, then stops."""
    fake_model = FakeToolCallingModel(
        [tool_call_message("search_jobs", tool_args, "call_1"), final_message("Found enough postings.")]
    )
    monkeypatch.setattr(graph_module, "bind_tools", lambda tools: fake_model)
    return fake_model


def _auto_approve_plan(app, result, config):
    """Resumes past the plan-approval interrupt (D-028) with a blank
    response, approving the plan as-is -- these edge-case tests are about
    the fetch/analysis pipeline, not the plan-approval UI itself."""
    if "__interrupt__" in result and result["__interrupt__"][0].value.get("type") == "plan_approval":
        result = app.invoke(Command(resume=""), config=config)
    return result


# ---------------------------------------------------------------------------
# 1. >200 postings -> batch then merge, inside a real run
# ---------------------------------------------------------------------------


def test_over_200_postings_batches_and_merges_end_to_end(monkeypatch):
    postings = [make_posting(f"p{i}", title="Data Analyst", company=f"Employer {i}") for i in range(1, 211)]

    def fake_search_adzuna(**kwargs) -> dict:
        return {"ok": True, "count": len(postings), "postings": postings, "error": None}

    plan = SearchPlan(
        title_variants=["Data Analyst"], country="in", location_query="Bangalore", max_days_old=30, target_postings=50
    )
    _install_fake_llm(monkeypatch, plan=plan)
    monkeypatch.setattr(tools_module, "search_adzuna", fake_search_adzuna)
    _install_single_fetch_round(
        monkeypatch, {"title": "Data Analyst", "country": "in", "where": "Bangalore", "max_days_old": 30, "page": 1}
    )

    app = build_app()
    config = _thread_config()
    result = app.invoke(
        {"request": HiringRequest(raw_text="x", role="Data Analyst", location="Bangalore")}, config=config
    )
    result = _auto_approve_plan(app, result, config)

    assert "__interrupt__" not in result
    assert len(result["postings"]) == 210
    # 210 postings at the default batch size of 40 is 6 batches -- proves the
    # split actually happened inside a real run, not just the unit test.
    assert len(analysis_module.batch_postings(result["postings"])) == 6
    brief = result["brief"]
    assert brief.run_notes.postings_fetched == 210
    assert brief.insights[0].confidence == ConfidenceTag.HIGH  # >= 30 postings behind F1


# ---------------------------------------------------------------------------
# 2. Niche role / very few postings -> broaden twice, proceed, Low confidence
# ---------------------------------------------------------------------------


def test_niche_role_broadens_twice_then_proceeds_with_low_confidence(monkeypatch):
    rounds_served = {"n": 0}

    def fake_search_adzuna(**kwargs) -> dict:
        rounds_served["n"] += 1
        n = rounds_served["n"]
        two = [make_posting(f"r{n}-{i}", title="Quantum Cryptographer", company=f"Co{n}-{i}") for i in (1, 2)]
        return {"ok": True, "count": len(two), "postings": two, "error": None}

    # Unreachable target so the graph broadens the full MAX_BROADEN_RETRIES times.
    plan = SearchPlan(
        title_variants=["Quantum Cryptographer"],
        country="in",
        location_query="Siliguri",
        max_days_old=30,
        target_postings=50,
    )
    _install_fake_llm(monkeypatch, plan=plan)
    monkeypatch.setattr(tools_module, "search_adzuna", fake_search_adzuna)

    tool_args = {
        "title": "Quantum Cryptographer",
        "country": "in",
        "where": "Siliguri",
        "max_days_old": 30,
        "page": 1,
    }
    # Three fetch rounds (initial + 2 broadens), each: one tool call, then stop.
    fake_model = FakeToolCallingModel(
        [
            tool_call_message("search_jobs", tool_args, "call_1"),
            final_message("Found some."),
            tool_call_message("search_jobs", tool_args, "call_2"),
            final_message("Found a few more."),
            tool_call_message("search_jobs", tool_args, "call_3"),
            final_message("That's all there is."),
        ]
    )
    monkeypatch.setattr(graph_module, "bind_tools", lambda tools: fake_model)

    app = build_app()
    config = _thread_config()
    result = app.invoke(
        {"request": HiringRequest(raw_text="x", role="Quantum Cryptographer", location="Siliguri")},
        config=config,
    )
    result = _auto_approve_plan(app, result, config)

    assert "__interrupt__" not in result
    assert result["retries"] == graph_module.MAX_BROADEN_RETRIES
    assert len(result["postings"]) == 6  # 2 per round x 3 rounds, never over target
    brief = result["brief"]
    assert brief.run_notes.broaden_attempts == 2
    assert brief.run_notes.postings_fetched == 6
    assert any("Broaden attempt" in w for w in brief.run_notes.warnings)
    assert brief.insights[0].confidence == ConfidenceTag.LOW  # 6 postings behind F1
    assert brief.hiring_outlook.label == HiringOutlookLabel.HARD_TO_FILL


# ---------------------------------------------------------------------------
# 3. Jobs API errors persist through retries -> continue with partial data, note it
# ---------------------------------------------------------------------------


def test_persistent_api_error_is_noted_and_the_run_still_completes(monkeypatch):
    def always_fails(**kwargs) -> dict:
        return {"ok": False, "count": 0, "postings": [], "error": "timeout"}

    plan = SearchPlan(
        title_variants=["Data Analyst"], country="in", location_query="Bangalore", max_days_old=30, target_postings=2
    )
    _install_fake_llm(monkeypatch, plan=plan)
    monkeypatch.setattr(tools_module, "search_adzuna", always_fails)
    _install_single_fetch_round(
        monkeypatch, {"title": "Data Analyst", "country": "in", "where": "Bangalore", "max_days_old": 30, "page": 1}
    )

    app = build_app()
    config = _thread_config()
    result = app.invoke(
        {"request": HiringRequest(raw_text="x", role="Data Analyst", location="Bangalore")}, config=config
    )
    result = _auto_approve_plan(app, result, config)

    assert "__interrupt__" not in result
    assert result["postings"] == []
    assert result["retries"] == graph_module.MAX_BROADEN_RETRIES  # kept trying, never found anything
    brief = result["brief"]
    assert brief.run_notes.postings_fetched == 0
    assert any("timeout" in w and "failed" in w for w in brief.run_notes.warnings)
    # Zero relevant postings -> the deterministic "no data" brief (D-019), not
    # a crash and not an LLM call inventing a market it has no evidence for.
    assert "No relevant postings were found" in brief.summary


# ---------------------------------------------------------------------------
# 4. Vague request AND a vague answer -> cap at 2 rounds, then proceed
# ---------------------------------------------------------------------------


def test_vague_request_and_vague_answer_still_proceeds_after_two_rounds(monkeypatch):
    plan = SearchPlan(
        title_variants=["Engineer"], country="us", location_query="Texas", max_days_old=30, target_postings=2
    )
    _install_fake_llm(
        monkeypatch,
        plan=plan,
        clarity_queue=[
            ClarityCheck(
                is_clear=False,
                questions=["Which engineering discipline?", "Which city?"],
                reasoning="Too broad.",
            ),
            ClarityCheck(
                is_clear=False,
                questions=["Still unclear -- which discipline exactly?", "Still unclear -- which city exactly?"],
                reasoning="The answers were still vague.",
            ),
        ],
    )

    def fake_search_adzuna(**kwargs) -> dict:
        postings = [make_posting("p1", title="Engineer"), make_posting("p2", title="Engineer II")]
        return {"ok": True, "count": len(postings), "postings": postings, "error": None}

    monkeypatch.setattr(tools_module, "search_adzuna", fake_search_adzuna)
    _install_single_fetch_round(
        monkeypatch, {"title": "Engineer", "country": "us", "where": "Texas", "max_days_old": 30, "page": 1}
    )

    app = build_app()
    config = _thread_config()
    request = HiringRequest(raw_text="Engineer, Texas", role="Engineer", location="Texas")

    first = app.invoke({"request": request}, config=config)
    assert "__interrupt__" in first

    second = app.invoke(Command(resume=["Not sure, maybe software?", "Somewhere in Texas"]), config=config)
    assert "__interrupt__" in second  # still vague -> asks again (round 2)

    third = app.invoke(Command(resume=["I don't know, whatever's common", "Anywhere, really"]), config=config)
    third = _auto_approve_plan(app, third, config)

    assert "__interrupt__" not in third
    assert third["clarification_rounds"] == 2
    assert len(third["qa_log"]) == 4  # 2 questions x 2 rounds
    assert any("still ambiguous after 2 clarification round(s)" in w for w in third.get("warnings", []))
    brief = third["brief"]
    assert "Proceeded without full clarification." in brief.run_notes.assumptions
    assert len(brief.run_notes.questions_asked) == 4


# ---------------------------------------------------------------------------
# 5. Messy salary data -- hourly, monthly, implausible, predicted, missing
# ---------------------------------------------------------------------------


def test_messy_salary_data_end_to_end(monkeypatch):
    postings = [
        make_posting("p1", title="Data Analyst", company="Co1", salary_min=500, salary_max=500),  # hourly -> annualised
        make_posting("p2", title="Data Analyst", company="Co2", salary_min=8000, salary_max=8000),  # monthly -> x12
        make_posting(
            "p3", title="Data Analyst", company="Co3", salary_min=1_200_000, salary_max=1_200_000
        ),  # already annual
        make_posting("p4", title="Data Analyst", company="Co4", salary_min=-100, salary_max=-100),  # implausible -> dropped
        make_posting("p5", title="Data Analyst", company="Co5"),  # no salary disclosed at all
    ]
    predicted = make_posting("p6", title="Data Analyst", company="Co6", salary_min=900_000, salary_max=900_000)
    predicted = predicted.model_copy(update={"salary_is_predicted": True})
    postings.append(predicted)

    def fake_search_adzuna(**kwargs) -> dict:
        return {"ok": True, "count": len(postings), "postings": postings, "error": None}

    plan = SearchPlan(
        title_variants=["Data Analyst"], country="in", location_query="Bangalore", max_days_old=30, target_postings=3
    )
    _install_fake_llm(monkeypatch, plan=plan)
    monkeypatch.setattr(tools_module, "search_adzuna", fake_search_adzuna)
    _install_single_fetch_round(
        monkeypatch, {"title": "Data Analyst", "country": "in", "where": "Bangalore", "max_days_old": 30, "page": 1}
    )

    app = build_app()
    config = _thread_config()
    result = app.invoke(
        {"request": HiringRequest(raw_text="x", role="Data Analyst", location="Bangalore")}, config=config
    )
    result = _auto_approve_plan(app, result, config)

    brief = result["brief"]
    band = brief.recommendations.salary_band
    assert band.currency == "INR"
    assert band.median is not None  # p1, p2, p3 all survive to form a band
    # 4 of 6 postings disclose a non-predicted figure (p1-p4); p5 discloses
    # nothing, p6 is a predicted salary and is excluded from the disclosed share.
    assert band.disclosed_share == round(4 / 6, 3)
    assumptions = brief.run_notes.assumptions
    assert any("hourly rate" in a for a in assumptions)
    assert any("monthly rate" in a for a in assumptions)
    assert any("non-positive or implausibly large" in a for a in assumptions)
