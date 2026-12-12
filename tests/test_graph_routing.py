"""Unit tests for the graph's pure routing/helper functions -- no LLM, no
network. These are the PDF's two named decisions ('Request clear?' and
'Enough postings?') plus the caps we added around them."""

import talent_scout.graph as graph_module
from tests.helpers import final_message, make_posting, tool_call_message

from talent_scout.graph import (
    MAX_BROADEN_RETRIES,
    MAX_CLARIFICATION_ROUNDS,
    MAX_FETCH_ROUNDS,
    _extra_title_variant,
    _pair_questions_answers,
    route_clarity,
    route_coverage,
    route_fetch,
    write_brief,
)
from talent_scout.models import (
    ClarityCheck,
    HiringOutlook,
    HiringOutlookLabel,
    HiringRequest,
    Insight,
    ConfidenceTag,
    MarketBrief,
    Recommendation,
    RunNotes,
    SalaryBand,
    SearchPlan,
)


# ---------------------------------------------------------------------------
# Decision 1: "Request clear?"
# ---------------------------------------------------------------------------


def test_route_clarity_goes_to_clarify_when_ambiguous():
    state = {"clarity": ClarityCheck(is_clear=False, questions=["Which city?"]), "clarification_rounds": 0}
    assert route_clarity(state) == "clarify"


def test_route_clarity_goes_to_plan_when_clear():
    state = {"clarity": ClarityCheck(is_clear=True, questions=[]), "clarification_rounds": 0}
    assert route_clarity(state) == "plan"


def test_route_clarity_gives_up_after_cap_even_if_still_ambiguous():
    """PDF edge case: 'a vague answer to a clarifying question' must not loop
    forever. We cap clarification rounds (DECISIONS.md)."""
    state = {
        "clarity": ClarityCheck(is_clear=False, questions=["Still unclear?"]),
        "clarification_rounds": MAX_CLARIFICATION_ROUNDS,
    }
    assert route_clarity(state) == "plan"


def test_pair_questions_answers_with_a_list():
    pairs = _pair_questions_answers(["Q1?", "Q2?"], ["A1", "A2"])
    assert [p.question for p in pairs] == ["Q1?", "Q2?"]
    assert [p.answer for p in pairs] == ["A1", "A2"]


def test_pair_questions_answers_with_a_single_free_text_string():
    pairs = _pair_questions_answers(["Q1?", "Q2?"], "software engineer, Austin only")
    assert len(pairs) == 1
    assert pairs[0].answer == "software engineer, Austin only"


# ---------------------------------------------------------------------------
# The tool-calling loop's own cap
# ---------------------------------------------------------------------------


def test_route_fetch_continues_while_model_calls_tools():
    state = {
        "fetch_rounds": 1,
        "fetch_messages": [tool_call_message("search_jobs", {"title": "x"}, "call_1")],
    }
    assert route_fetch(state) == "run_tools"


def test_route_fetch_stops_once_model_has_no_more_tool_calls():
    state = {"fetch_rounds": 1, "fetch_messages": [final_message()]}
    assert route_fetch(state) == "assess_coverage"


def test_route_fetch_stops_at_cap_even_if_model_keeps_calling_tools():
    state = {
        "fetch_rounds": MAX_FETCH_ROUNDS,
        "fetch_messages": [tool_call_message("search_jobs", {"title": "x"}, "call_1")],
    }
    assert route_fetch(state) == "assess_coverage"


# ---------------------------------------------------------------------------
# Decision 2: "Enough postings?"
# ---------------------------------------------------------------------------


def _plan(target=10):
    return SearchPlan(
        title_variants=["Data Analyst"], country="in", location_query="Bangalore", target_postings=target
    )


def test_route_coverage_broadens_when_too_few():
    state = {"plan": _plan(target=10), "postings": [make_posting(str(i)) for i in range(3)], "retries": 0}
    assert route_coverage(state) == "broaden"


def test_route_coverage_proceeds_when_enough():
    state = {"plan": _plan(target=10), "postings": [make_posting(str(i)) for i in range(10)], "retries": 0}
    assert route_coverage(state) == "analyse"


def test_route_coverage_stops_broadening_after_cap():
    """PDF: 'broaden the search and try again, at most twice. After that,
    continue with what we have and say so in the brief.'"""
    state = {
        "plan": _plan(target=10),
        "postings": [make_posting(str(i)) for i in range(2)],
        "retries": MAX_BROADEN_RETRIES,
    }
    assert route_coverage(state) == "analyse"


def test_extra_title_variant_shortens_a_multiword_title():
    assert _extra_title_variant(["Senior Data Analyst"]) == ["Analyst"]


def test_extra_title_variant_empty_for_single_word_title():
    assert _extra_title_variant(["Analyst"]) == []


def test_extra_title_variant_empty_for_no_titles():
    assert _extra_title_variant([]) == []


# ---------------------------------------------------------------------------
# write_brief: location backfill from the plan (D-024)
# ---------------------------------------------------------------------------


def _dummy_brief() -> MarketBrief:
    return MarketBrief(
        summary="x",
        insights=[Insight(text="x", confidence=ConfidenceTag.LOW, postings_count=0, fact_ids=[])],
        recommendations=Recommendation(
            suggested_title="x", salary_band=SalaryBand(currency="INR", period="year", disclosed_share=0.0), top_skills=[]
        ),
        hiring_outlook=HiringOutlook(label=HiringOutlookLabel.HARD_TO_FILL, reason="x"),
        run_notes=RunNotes(),
    )


def test_write_brief_backfills_the_request_location_from_the_plan_when_blank(monkeypatch):
    """Found via a real run: 'frontend engineer' (no location in the raw
    text) still showed 'an unspecified location' in the final brief even
    after the user clarified it to Mumbai and the search genuinely ran
    against Mumbai postings -- because only the plan's location_query had
    been updated, never request.location itself."""
    captured_kwargs = {}

    def fake_build_brief(**kwargs):
        captured_kwargs.update(kwargs)
        return _dummy_brief()

    monkeypatch.setattr(graph_module, "build_brief", fake_build_brief)

    state = {
        "request": HiringRequest(raw_text="frontend engineer", role="frontend engineer", location=None),
        "plan": SearchPlan(
            title_variants=["Frontend Engineer"], country="in", location_query="Mumbai", max_days_old=30, target_postings=50
        ),
        "postings": [],
        "batch_results": [],
        "retries": 1,
        "qa_log": [],
        "assumptions": [],
        "warnings": [],
    }

    updates = write_brief(state)

    assert updates["request"].location == "Mumbai"
    assert captured_kwargs["location"] == "Mumbai"


def test_write_brief_leaves_an_already_known_location_alone(monkeypatch):
    def fake_build_brief(**kwargs):
        return _dummy_brief()

    monkeypatch.setattr(graph_module, "build_brief", fake_build_brief)

    state = {
        "request": HiringRequest(raw_text="Data Analyst, Bangalore", role="Data Analyst", location="Bangalore"),
        "plan": SearchPlan(
            title_variants=["Data Analyst"], country="in", location_query="Bangalore City", max_days_old=30, target_postings=50
        ),
        "postings": [],
        "batch_results": [],
        "retries": 0,
        "qa_log": [],
        "assumptions": [],
        "warnings": [],
    }

    updates = write_brief(state)

    assert updates["request"].location == "Bangalore"  # unchanged, not overwritten by the plan's own query
