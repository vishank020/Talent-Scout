"""Tests for the Wave-1 analysis stub: confidence thresholds and the facts/
brief built from them. (Full skill/salary/outlook logic arrives in Wave 2;
see TRACKER.md.)"""

from tests.helpers import make_posting

from talent_scout.analysis import build_stub_brief, build_stub_facts, confidence_for
from talent_scout.models import ConfidenceTag, HiringOutlookLabel


def test_confidence_thresholds():
    assert confidence_for(0) == ConfidenceTag.LOW
    assert confidence_for(9) == ConfidenceTag.LOW
    assert confidence_for(10) == ConfidenceTag.MEDIUM
    assert confidence_for(29) == ConfidenceTag.MEDIUM
    assert confidence_for(30) == ConfidenceTag.HIGH
    assert confidence_for(500) == ConfidenceTag.HIGH


def test_build_stub_facts_counts_disclosed_salaries():
    postings = [
        make_posting("1", salary_min=50000),
        make_posting("2"),
        make_posting("3", salary_max=80000),
    ]
    facts = build_stub_facts(postings)
    by_id = {f.id: f for f in facts}
    assert by_id["F1"].postings_count == 3
    assert by_id["F2"].postings_count == 2


def test_build_stub_brief_outlook_follows_volume():
    few = [make_posting(str(i)) for i in range(5)]
    brief_few = build_stub_brief(
        role="Data Analyst",
        location="Bangalore",
        postings=few,
        facts=build_stub_facts(few),
        broaden_attempts=0,
        questions_asked=[],
        assumptions=[],
        warnings=[],
    )
    assert brief_few.hiring_outlook.label == HiringOutlookLabel.HARD_TO_FILL
    assert brief_few.insights[0].confidence == ConfidenceTag.LOW

    many = [make_posting(str(i)) for i in range(40)]
    brief_many = build_stub_brief(
        role="Data Analyst",
        location="Bangalore",
        postings=many,
        facts=build_stub_facts(many),
        broaden_attempts=0,
        questions_asked=[],
        assumptions=[],
        warnings=[],
    )
    assert brief_many.hiring_outlook.label == HiringOutlookLabel.FAVOURABLE
    assert brief_many.insights[0].confidence == ConfidenceTag.HIGH


def test_build_stub_brief_is_valid_with_zero_postings():
    """Edge case: niche role / very few postings -- must not crash."""
    brief = build_stub_brief(
        role="Underwater Basket Weaver",
        location="Nowhere",
        postings=[],
        facts=build_stub_facts([]),
        broaden_attempts=2,
        questions_asked=[],
        assumptions=[],
        warnings=["No postings found after broadening twice."],
    )
    assert brief.run_notes.postings_fetched == 0
    assert brief.hiring_outlook.label == HiringOutlookLabel.HARD_TO_FILL
