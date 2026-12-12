"""Markdown rendering of a MarketBrief.

The PDF's Step 5 requires the brief "as JSON and as readable Markdown."
JSON comes for free from Pydantic (`brief.model_dump_json()`); this module
is the readable-Markdown half. Kept separate from analysis.py on purpose:
analysis.py computes facts, this module only formats an already-built
MarketBrief -- so a future change to how the brief looks never touches the
logic that decides what's in it.

Every render ends with a "Jobs by Adzuna" attribution line -- Adzuna's terms
of service require this wherever results derived from their data are shown
(see DECISIONS.md D-022).
"""

from __future__ import annotations

from talent_scout.models import MarketBrief


ADZUNA_ATTRIBUTION = "Jobs by [Adzuna](https://www.adzuna.com)"


def _posting_or_postings(count: int) -> str:
    return "posting" if count == 1 else "postings"


def render_markdown(brief: MarketBrief, role: str, location: str) -> str:
    lines = [f"# Talent Market Brief: {role} — {location}", "", "## Summary", "", brief.summary, ""]

    lines.append("## Insights")
    lines.append("")
    for insight in brief.insights:
        lines.append(
            f"- **[{insight.confidence.value}]** {insight.text} "
            f"_(based on {insight.postings_count} {_posting_or_postings(insight.postings_count)})_"
        )
    lines.append("")

    rec = brief.recommendations
    band = rec.salary_band
    lines.append("## Recommendations")
    lines.append("")
    lines.append(f"- **Suggested title:** {rec.suggested_title}")
    if band.median is not None:
        lines.append(
            f"- **Salary band:** {band.p25:,.0f}–{band.p75:,.0f} {band.currency}/{band.period} "
            f"(median {band.median:,.0f}; {band.disclosed_share:.0%} of postings disclose pay)"
        )
    else:
        lines.append(
            f"- **Salary band:** no employer-disclosed salary data available "
            f"({band.disclosed_share:.0%} of postings disclose pay)"
        )
    if rec.top_skills:
        lines.append(f"- **Top skills to lead with:** {', '.join(rec.top_skills)}")
    lines.append("")

    outlook = brief.hiring_outlook
    lines.append("## Hiring Outlook")
    lines.append("")
    lines.append(f"**{outlook.label.value}** — {outlook.reason}")
    lines.append("")

    notes = brief.run_notes
    lines.append("## Run Notes")
    lines.append("")
    lines.append(f"- Postings fetched: {notes.postings_fetched}; analysed: {notes.postings_analysed}")
    lines.append(f"- Broaden attempts used: {notes.broaden_attempts}")
    if notes.questions_asked:
        lines.append("- Clarifying questions asked:")
        for qa in notes.questions_asked:
            lines.append(f"  - Q: {qa.question}")
            lines.append(f"    A: {qa.answer}")
    if notes.assumptions:
        lines.append("- Assumptions made:")
        for assumption in notes.assumptions:
            lines.append(f"  - {assumption}")
    if notes.warnings:
        lines.append("- Warnings:")
        for warning in notes.warnings:
            lines.append(f"  - {warning}")

    lines.append("")
    lines.append(f"_{ADZUNA_ATTRIBUTION} -- job postings data sourced via the Adzuna API._")

    return "\n".join(lines) + "\n"
