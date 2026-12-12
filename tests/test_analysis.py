"""Tests for the Wave 2 analysis module: batching, skill merging, demand,
salary normalisation, the hiring-outlook label, insight assembly, and the
full build_brief orchestration -- all offline (call_structured is faked)."""

from __future__ import annotations

from tests.helpers import make_posting

import talent_scout.analysis as analysis_module
from talent_scout.analysis import (
    HIGH_CONFIDENCE_MIN,
    MEDIUM_CONFIDENCE_MIN,
    HOURS_PER_YEAR,
    annotate_postings,
    batch_postings,
    build_brief,
    build_facts,
    compute_demand,
    compute_salary_band,
    confidence_for,
    count_skills,
    decide_outlook_label,
    normalise_skill,
    resolve_currency,
    suggested_title,
)
from talent_scout.models import (
    BatchAnalysis,
    BriefDraft,
    ConfidenceTag,
    Fact,
    HiringOutlookLabel,
    InsightDraft,
    PostingAnnotation,
)


# ---------------------------------------------------------------------------
# Confidence thresholds
# ---------------------------------------------------------------------------


def test_confidence_thresholds():
    assert confidence_for(0) == ConfidenceTag.LOW
    assert confidence_for(MEDIUM_CONFIDENCE_MIN - 1) == ConfidenceTag.LOW
    assert confidence_for(MEDIUM_CONFIDENCE_MIN) == ConfidenceTag.MEDIUM
    assert confidence_for(HIGH_CONFIDENCE_MIN - 1) == ConfidenceTag.MEDIUM
    assert confidence_for(HIGH_CONFIDENCE_MIN) == ConfidenceTag.HIGH


# ---------------------------------------------------------------------------
# Batching -- the >200-posting edge case
# ---------------------------------------------------------------------------


def test_batch_postings_splits_into_fixed_size_groups():
    postings = [make_posting(str(i)) for i in range(95)]
    batches = batch_postings(postings, batch_size=40)
    assert [len(b) for b in batches] == [40, 40, 15]


def test_batch_postings_handles_over_200():
    postings = [make_posting(str(i)) for i in range(201)]
    batches = batch_postings(postings)  # default batch size
    assert len(batches) > 1
    assert sum(len(b) for b in batches) == 201


def test_annotate_postings_merges_multiple_batches(monkeypatch):
    postings = [make_posting(str(i), company=f"Co{i}") for i in range(90)]  # 3 batches of 40/40/10

    def fake_call_structured(prompt, schema):
        assert schema is BatchAnalysis
        # Echo back relevant=True for every id mentioned in the prompt.
        ids_in_prompt = [p.id for p in postings if f"id={p.id} " in prompt]
        return BatchAnalysis(
            annotations=[
                PostingAnnotation(posting_id=pid, is_relevant=True, skills=["Python"])
                for pid in ids_in_prompt
            ]
        )

    monkeypatch.setattr(analysis_module, "call_structured", fake_call_structured)

    annotations = annotate_postings("Data Analyst", "Bangalore", postings)
    assert len(annotations) == 90
    assert all(a.is_relevant for a in annotations)


def test_annotate_postings_is_defensive_about_a_missing_id(monkeypatch):
    postings = [make_posting("1"), make_posting("2")]

    def fake_call_structured(prompt, schema):
        # Only annotates posting "1"; "2" is silently skipped by the model.
        return BatchAnalysis(annotations=[PostingAnnotation(posting_id="1", is_relevant=True, skills=[])])

    monkeypatch.setattr(analysis_module, "call_structured", fake_call_structured)

    annotations = annotate_postings("Data Analyst", "Bangalore", postings)
    by_id = {a.posting_id: a for a in annotations}
    assert by_id["1"].is_relevant is True
    assert by_id["2"].is_relevant is False  # defaulted, not crashed


def test_annotate_postings_with_no_postings_skips_the_llm_entirely(monkeypatch):
    def fake_call_structured(prompt, schema):
        raise AssertionError("should not be called with zero postings")

    monkeypatch.setattr(analysis_module, "call_structured", fake_call_structured)
    assert annotate_postings("Data Analyst", "Bangalore", []) == []


# ---------------------------------------------------------------------------
# Skill merging
# ---------------------------------------------------------------------------


def test_normalise_skill_merges_known_aliases():
    assert normalise_skill("Postgres") == "PostgreSQL"
    assert normalise_skill("postgresql") == "PostgreSQL"
    assert normalise_skill("JS") == "JavaScript"
    assert normalise_skill("k8s") == "Kubernetes"


def test_normalise_skill_falls_back_to_title_case_for_unknown_terms():
    assert normalise_skill("snowflake") == "Snowflake"


def test_count_skills_counts_once_per_posting_even_with_duplicate_mentions():
    annotations = [
        PostingAnnotation(posting_id="1", is_relevant=True, skills=["Postgres", "PostgreSQL", "SQL"]),
        PostingAnnotation(posting_id="2", is_relevant=True, skills=["SQL"]),
        PostingAnnotation(posting_id="3", is_relevant=False, skills=["SQL"]),  # not relevant -- excluded
    ]
    counts = dict(count_skills(annotations))
    assert counts["PostgreSQL"] == 1  # posting 1 mentioned it twice, counted once
    assert counts["SQL"] == 2  # postings 1 and 2, not 3


# ---------------------------------------------------------------------------
# Demand
# ---------------------------------------------------------------------------


def test_compute_demand_counts_and_ranks_employers():
    postings = [
        make_posting("1", company="Acme"),
        make_posting("2", company="Acme"),
        make_posting("3", company="Globex"),
    ]
    demand = compute_demand(postings)
    assert demand["count"] == 3
    assert demand["top_employers"][0] == ("Acme", 2)
    assert demand["distinct_employers"] == 2


def test_compute_demand_with_no_postings_does_not_crash():
    demand = compute_demand([])
    assert demand["count"] == 0
    assert demand["top_employers"] == []


# ---------------------------------------------------------------------------
# Salary normalisation
# ---------------------------------------------------------------------------


def test_compute_salary_band_excludes_predicted_salaries():
    postings = [
        make_posting("1", salary_min=600_000, salary_max=800_000),
        make_posting("2"),
    ]
    postings[1] = postings[1].model_copy(update={"salary_min": 900_000, "salary_is_predicted": True})
    band, _ = compute_salary_band(postings, "INR")
    assert band.disclosed_share == 0.5  # only posting 1 counts as disclosed
    assert band.median == 700_000  # only posting 1's midpoint feeds the band


def test_compute_salary_band_annualises_hourly_and_monthly_values():
    postings = [
        make_posting("1", salary_min=50, salary_max=50),  # looks hourly
        make_posting("2", salary_min=5000, salary_max=5000),  # looks monthly
        make_posting("3", salary_min=600_000, salary_max=600_000),  # already annual
    ]
    band, assumptions = compute_salary_band(postings, "INR")
    # sorted annualised values: [60_000, 104_000, 600_000] -> the middle one is the median
    assert band.median == 50 * HOURS_PER_YEAR
    assert any("hourly" in a for a in assumptions)
    assert any("monthly" in a for a in assumptions)


def test_compute_salary_band_drops_implausible_values():
    postings = [make_posting("1", salary_min=-5, salary_max=-5)]
    band, assumptions = compute_salary_band(postings, "INR")
    assert band.median is None
    assert any("Excluded" in a for a in assumptions)


def test_compute_salary_band_with_no_disclosed_salaries_is_valid():
    postings = [make_posting("1")]
    band, assumptions = compute_salary_band(postings, "INR")
    assert band.median is None
    assert band.disclosed_share == 0.0
    assert assumptions == []


def test_resolve_currency_uses_country_native_currency():
    currency, notes = resolve_currency("in", None)
    assert currency == "INR"
    assert notes == []


def test_resolve_currency_notes_when_requested_differs():
    currency, notes = resolve_currency("in", "USD")
    assert currency == "INR"
    assert len(notes) == 1
    assert "USD" in notes[0] and "INR" in notes[0]


def test_resolve_currency_falls_back_for_unknown_country():
    currency, _ = resolve_currency("zz", None)
    assert currency == "local currency"


# ---------------------------------------------------------------------------
# Hiring outlook label
# ---------------------------------------------------------------------------


def test_decide_outlook_label_hard_to_fill_when_scarce():
    assert decide_outlook_label(5, top_employer_share=0.0) == HiringOutlookLabel.HARD_TO_FILL


def test_decide_outlook_label_favourable_when_abundant_and_spread_out():
    assert decide_outlook_label(40, top_employer_share=0.1) == HiringOutlookLabel.FAVOURABLE


def test_decide_outlook_label_competitive_when_abundant_but_concentrated():
    assert decide_outlook_label(40, top_employer_share=0.8) == HiringOutlookLabel.COMPETITIVE


def test_decide_outlook_label_competitive_in_the_middle_band():
    assert decide_outlook_label(15, top_employer_share=0.0) == HiringOutlookLabel.COMPETITIVE


# ---------------------------------------------------------------------------
# Suggested title
# ---------------------------------------------------------------------------


def test_suggested_title_uses_the_most_common_real_title():
    postings = [
        make_posting("1", title="Senior Data Analyst"),
        make_posting("2", title="Data Analyst"),
        make_posting("3", title="Data Analyst"),
    ]
    assert suggested_title("Data Analyst", postings) == "Data Analyst"


def test_suggested_title_falls_back_to_role_with_no_postings():
    assert suggested_title("Data Analyst", []) == "Data Analyst"


# ---------------------------------------------------------------------------
# Full orchestration: build_brief
# ---------------------------------------------------------------------------


def _fake_brief_draft(prompt, schema):
    assert schema is BriefDraft
    return BriefDraft(
        summary="A healthy market for this role.",
        insights=[InsightDraft(text="Demand is solid.", fact_ids=["F1"])],
        outlook_reason="Many postings across several employers.",
    )


def test_build_brief_end_to_end_with_real_postings(monkeypatch):
    monkeypatch.setattr(analysis_module, "call_structured", _fake_brief_draft)

    postings = [make_posting(str(i), title="Data Analyst", company=f"Co{i % 5}", salary_min=600_000) for i in range(35)]
    annotations = [PostingAnnotation(posting_id=str(i), is_relevant=True, skills=["SQL"]) for i in range(35)]

    brief = build_brief(
        role="Data Analyst",
        location="Bangalore",
        currency="INR",
        postings=postings,
        annotations=annotations,
        broaden_attempts=0,
        questions_asked=[],
        assumptions=[],
        warnings=[],
    )

    assert brief.summary == "A healthy market for this role."
    assert brief.insights[0].postings_count == 35
    assert brief.insights[0].confidence == ConfidenceTag.HIGH
    assert brief.hiring_outlook.label == HiringOutlookLabel.FAVOURABLE
    assert brief.recommendations.top_skills == ["SQL"]
    assert brief.run_notes.postings_fetched == 35


def test_build_brief_skips_the_llm_entirely_with_zero_relevant_postings(monkeypatch):
    def fail_if_called(prompt, schema):
        raise AssertionError("should not call the LLM with zero relevant postings")

    monkeypatch.setattr(analysis_module, "call_structured", fail_if_called)

    brief = build_brief(
        role="Underwater Basket Weaver",
        location="Nowhere",
        currency="USD",
        postings=[],
        annotations=[],
        broaden_attempts=2,
        questions_asked=[],
        assumptions=[],
        warnings=["Broadened twice; still very few postings."],
    )

    assert brief.hiring_outlook.label == HiringOutlookLabel.HARD_TO_FILL
    assert brief.run_notes.postings_fetched == 0
    assert brief.run_notes.broaden_attempts == 2


def test_assemble_insights_anchors_to_the_weakest_cited_fact():
    facts_by_id = {
        "F1": Fact(id="F1", text="total", postings_count=50),
        "S1": Fact(id="S1", text="skill", postings_count=5),
    }
    draft = InsightDraft(text="Python is common and demand is strong.", fact_ids=["F1", "S1"])
    insights = analysis_module.assemble_insights([draft], facts_by_id)
    assert insights[0].postings_count == 5  # the weaker of the two cited facts
    assert insights[0].confidence == ConfidenceTag.LOW


def test_assemble_insights_handles_an_unknown_fact_id_without_crashing():
    facts_by_id = {"F1": Fact(id="F1", text="total", postings_count=50)}
    draft = InsightDraft(text="Something made up.", fact_ids=["F99"])
    insights = analysis_module.assemble_insights([draft], facts_by_id)
    assert insights[0].postings_count == 0
    assert insights[0].fact_ids == []


def test_build_facts_includes_employer_skill_and_salary_facts():
    demand = {"count": 10, "top_employers": [("Acme", 4)], "distinct_employers": 1}
    skill_counts = [("Python", 7)]
    facts = build_facts(demand, skill_counts, disclosed_count=3)
    ids = {f.id for f in facts}
    assert {"F1", "E1", "S1", "P1"} <= ids
