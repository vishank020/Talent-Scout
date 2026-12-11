"""Market analysis -- Wave 1 (Day 1) stub.

Wave 1 scope: produce real, code-computed numbers from whatever postings were
fetched, just enough to drive the graph to a valid `MarketBrief` and prove the
pipeline runs end to end. This intentionally skips the PDF's richer Step 4
requirements (LLM relevance labelling, skill-alias merging, batching for >200,
proper salary normalisation) -- those are built in Wave 2 and will replace
this module's internals without touching graph.py's node wiring. See
TRACKER.md Wave 2 and DECISIONS.md D-005 ("code computes numbers, LLM writes
words").
"""

from __future__ import annotations

from talent_scout.models import (
    ConfidenceTag,
    Fact,
    HiringOutlook,
    HiringOutlookLabel,
    Insight,
    MarketBrief,
    Posting,
    QuestionAnswer,
    Recommendation,
    RunNotes,
    SalaryBand,
)

HIGH_CONFIDENCE_MIN = 30
MEDIUM_CONFIDENCE_MIN = 10


def confidence_for(count: int) -> ConfidenceTag:
    """Thresholds set here, justified in the write-up: High >= 30 postings,
    Medium 10-29, Low < 10 (the PDF invites us to "set and justify" these)."""
    if count >= HIGH_CONFIDENCE_MIN:
        return ConfidenceTag.HIGH
    if count >= MEDIUM_CONFIDENCE_MIN:
        return ConfidenceTag.MEDIUM
    return ConfidenceTag.LOW


def build_stub_facts(postings: list[Posting]) -> list[Fact]:
    """Minimal, honest facts: total postings and disclosed-salary count.
    Replaced in Wave 2 with per-skill and per-employer facts."""
    disclosed = sum(1 for p in postings if p.salary_min or p.salary_max)
    return [
        Fact(id="F1", text="Total relevant postings found", postings_count=len(postings)),
        Fact(id="F2", text="Postings disclosing a salary", postings_count=disclosed),
    ]


def build_stub_brief(
    *,
    role: str,
    location: str,
    postings: list[Posting],
    facts: list[Fact],
    broaden_attempts: int,
    questions_asked: list[QuestionAnswer],
    assumptions: list[str],
    warnings: list[str],
) -> MarketBrief:
    """A minimal but valid MarketBrief, built entirely from code (no LLM call
    yet) so the graph reaches END with real numbers on Day 1."""
    count = len(postings)
    confidence = confidence_for(count)

    insights = [
        Insight(
            text=f"{count} postings found for {role} in {location}.",
            confidence=confidence,
            postings_count=count,
            fact_ids=["F1"],
        )
    ]

    disclosed_count = next((f.postings_count for f in facts if f.id == "F2"), 0)
    disclosed_share = (disclosed_count / count) if count else 0.0

    if count < MEDIUM_CONFIDENCE_MIN:
        outlook_label = HiringOutlookLabel.HARD_TO_FILL
    elif count < HIGH_CONFIDENCE_MIN:
        outlook_label = HiringOutlookLabel.COMPETITIVE
    else:
        outlook_label = HiringOutlookLabel.FAVOURABLE

    return MarketBrief(
        summary=(
            f"Found {count} postings for {role} in {location}. "
            "This is a Wave-1 skeleton brief; full analysis lands in Wave 2."
        ),
        insights=insights,
        recommendations=Recommendation(
            suggested_title=role,
            salary_band=SalaryBand(
                currency="N/A",
                period="year",
                median=None,
                p25=None,
                p75=None,
                disclosed_share=disclosed_share,
            ),
            top_skills=[],
        ),
        hiring_outlook=HiringOutlook(
            label=outlook_label,
            reason="Placeholder reason based only on posting volume (Wave 1 stub).",
        ),
        run_notes=RunNotes(
            questions_asked=questions_asked,
            postings_fetched=count,
            postings_analysed=count,
            broaden_attempts=broaden_attempts,
            assumptions=assumptions,
            warnings=warnings,
        ),
    )
