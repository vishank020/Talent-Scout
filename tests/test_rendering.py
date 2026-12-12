"""Tests for Markdown rendering of a MarketBrief -- the PDF's Step 5
requires the brief as both JSON and readable Markdown."""

from __future__ import annotations

from talent_scout.models import (
    ConfidenceTag,
    HiringOutlook,
    HiringOutlookLabel,
    Insight,
    MarketBrief,
    QuestionAnswer,
    Recommendation,
    RunNotes,
    SalaryBand,
)
from talent_scout.rendering import render_markdown


def _brief(**salary_kwargs) -> MarketBrief:
    salary_defaults = dict(currency="INR", period="year", median=700_000, p25=600_000, p75=800_000, disclosed_share=0.5)
    salary_defaults.update(salary_kwargs)
    return MarketBrief(
        summary="A steady market for this role.",
        insights=[Insight(text="Demand is solid.", confidence=ConfidenceTag.HIGH, postings_count=35, fact_ids=["F1"])],
        recommendations=Recommendation(
            suggested_title="Data Analyst",
            salary_band=SalaryBand(**salary_defaults),
            top_skills=["SQL", "Python"],
        ),
        hiring_outlook=HiringOutlook(label=HiringOutlookLabel.FAVOURABLE, reason="Many employers, plenty of talent."),
        run_notes=RunNotes(
            questions_asked=[QuestionAnswer(question="Seniority?", answer="Mid")],
            postings_fetched=35,
            postings_analysed=35,
            broaden_attempts=0,
            assumptions=["Annualised 2 postings assumed hourly."],
            warnings=["Adzuna timed out once, retried."],
        ),
    )


def test_render_markdown_includes_every_section():
    markdown = render_markdown(_brief(), "Data Analyst", "Bangalore")
    assert "# Talent Market Brief: Data Analyst — Bangalore" in markdown
    assert "## Summary" in markdown
    assert "## Insights" in markdown
    assert "[High]" in markdown
    assert "## Recommendations" in markdown
    assert "600,000" in markdown and "800,000" in markdown  # p25/p75 formatted with thousands separators
    assert "SQL, Python" in markdown
    assert "## Hiring Outlook" in markdown
    assert "Favourable" in markdown
    assert "## Run Notes" in markdown
    assert "Seniority?" in markdown
    assert "Annualised 2 postings" in markdown
    assert "Adzuna timed out once" in markdown
    assert "Jobs by [Adzuna]" in markdown  # ToS-required attribution
    assert "(based on 35 postings)" in markdown


def test_render_markdown_singularises_a_lone_posting():
    """Found via a real run: an insight anchored to a single-posting fact
    rendered as "(based on 1 postings)"."""
    brief = _brief()
    brief.insights[0].postings_count = 1
    markdown = render_markdown(brief, "Data Analyst", "Bangalore")
    assert "(based on 1 posting)" in markdown
    assert "(based on 1 postings)" not in markdown


def test_render_markdown_handles_no_disclosed_salary_without_crashing():
    brief = _brief(median=None, p25=None, p75=None, disclosed_share=0.0)
    markdown = render_markdown(brief, "Data Analyst", "Bangalore")
    assert "no employer-disclosed salary data available" in markdown
    assert "0%" in markdown


def test_render_markdown_omits_empty_optional_sections():
    brief = _brief()
    brief.run_notes.questions_asked = []
    brief.run_notes.assumptions = []
    brief.run_notes.warnings = []
    markdown = render_markdown(brief, "Data Analyst", "Bangalore")
    assert "Clarifying questions asked" not in markdown
    assert "Assumptions made" not in markdown
    assert "Warnings" not in markdown
