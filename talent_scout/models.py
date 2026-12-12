"""Pydantic models for the Talent Market Scout Agent.

Why Pydantic: the PDF's minimum bar requires "structured output through Pydantic
models, not parsed from free text." Every piece of data that crosses a boundary
(user -> graph, LLM -> graph, graph -> final brief) is a typed model here, so it
can be validated instead of regex-scraped from a string.

Naming mirrors the PDF's own steps so the mapping from spec to code is obvious:
  Step 1 Intake        -> HiringRequest
  Step 2 Clarify        -> ClarityCheck, QuestionAnswer
  Step 3 Plan & gather   -> SearchPlan, Posting
  Step 4 Analyse         -> PostingAnnotation, Fact
  Step 5 Brief           -> Insight, Recommendation, HiringOutlook, RunNotes, MarketBrief
"""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Step 1 — Intake
# ---------------------------------------------------------------------------


class WorkMode(str, Enum):
    """Optional detail from the PDF's Step 1: "seniority, remote or on-site"."""

    REMOTE = "remote"
    ON_SITE = "on-site"
    HYBRID = "hybrid"
    UNSPECIFIED = "unspecified"


class HiringRequest(BaseModel):
    """The parsed hiring request, as Step 1 asks: role, location, optional details.

    `raw_text` is kept so the clarity check and, later, the brief's run notes can
    always point back to exactly what the user originally typed.
    """

    raw_text: str = Field(description="The hiring request exactly as the user typed it")
    role: Optional[str] = Field(default=None, description="Job title / role, if identifiable")
    location: Optional[str] = Field(default=None, description="Location, if identifiable")
    seniority: Optional[str] = Field(default=None, description="e.g. junior, mid, senior, lead")
    work_mode: WorkMode = Field(default=WorkMode.UNSPECIFIED)
    currency: Optional[str] = Field(
        default=None, description="ISO currency code requested by the user, e.g. INR, USD"
    )


# ---------------------------------------------------------------------------
# Step 2 — Clarify (human-in-the-loop)
# ---------------------------------------------------------------------------


class QuestionAnswer(BaseModel):
    """One clarifying question and the user's answer. Logged verbatim in run notes."""

    question: str
    answer: str


class ClarityCheck(BaseModel):
    """Output of the LLM call that makes routing decision #1: "Request clear?".

    If `is_clear` is False, `questions` must hold 1-3 targeted questions (the PDF's
    own cap). `reasoning` is kept for run notes / debugging, not shown to the user.
    """

    is_clear: bool
    questions: list[str] = Field(
        default_factory=list,
        description="1-3 targeted clarifying questions; empty when is_clear is True",
    )
    reasoning: str = Field(default="", description="Short internal reason for the decision")


# ---------------------------------------------------------------------------
# Step 3 — Plan & gather postings
# ---------------------------------------------------------------------------


class SearchPlan(BaseModel):
    """The search plan the PDF's Step 3 asks for: titles, location, dates, target count."""

    title_variants: list[str] = Field(
        description="Title variants to search, e.g. ['Data Analyst', 'Business Data Analyst']"
    )
    country: str = Field(description="Two-letter Adzuna country code, e.g. 'in', 'us', 'gb'")
    location_query: str = Field(description="Free-text location to pass to the jobs API")
    max_days_old: int = Field(default=30, description="How far back postings may date")
    target_postings: int = Field(
        default=50, description="How many relevant postings we are aiming to collect"
    )


class Posting(BaseModel):
    """A single job posting, normalised from the raw Adzuna API response.

    Keeping this as its own model means every later step (dedupe, analysis,
    stats) works against one clean shape instead of Adzuna's raw JSON.
    """

    id: str
    title: str
    company: Optional[str] = None
    location: Optional[str] = None
    description: str = ""
    created: Optional[str] = Field(default=None, description="ISO date string, if available")
    salary_min: Optional[float] = None
    salary_max: Optional[float] = None
    salary_is_predicted: bool = False
    category: Optional[str] = None
    redirect_url: Optional[str] = None
    source: str = "adzuna"


# ---------------------------------------------------------------------------
# Step 4 — Analyse the market
# ---------------------------------------------------------------------------


class PostingAnnotation(BaseModel):
    """The LLM's per-posting judgement call: is it relevant, and what skills does it mention.

    This is the one place the LLM touches individual postings. Counting, merging
    and statistics are all done afterwards in code (see analysis.py) so that every
    number in the final brief traces back to code, not to LLM arithmetic.
    """

    posting_id: str
    is_relevant: bool = Field(description="True if this posting genuinely matches the role")
    skills: list[str] = Field(
        default_factory=list, description="Skills mentioned in the posting text, as written"
    )


class BatchAnalysis(BaseModel):
    """Structured output for one batch of postings sent to the LLM (Step 4 batching)."""

    annotations: list[PostingAnnotation]


class Fact(BaseModel):
    """One code-computed, numbered fact handed to the LLM when it writes the brief.

    Example: Fact(id="S3", text="Python", postings_count=74). The brief-writing
    prompt requires every Insight to cite fact_ids, so confidence and postings_count
    on the final brief can be derived from these facts in code, not trusted from
    the LLM's own claim.
    """

    id: str
    text: str
    postings_count: int


# ---------------------------------------------------------------------------
# Step 5 — Generate the structured market brief
# ---------------------------------------------------------------------------


class ConfidenceTag(str, Enum):
    """Thresholds are set and justified in code (analysis.py) and the write-up,
    exactly as the PDF invites: "you set and justify the thresholds"."""

    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"


class Insight(BaseModel):
    """One finding in the brief. `postings_count` and `confidence` are filled in
    by code from the `fact_ids` the LLM cites -- never taken as the LLM's own word."""

    text: str
    confidence: ConfidenceTag
    postings_count: int
    fact_ids: list[str] = Field(default_factory=list)


class SalaryBand(BaseModel):
    """Median and middle-50% salary range, in one currency and one period, as Step 4 asks."""

    currency: str
    period: str = Field(description="'year' or 'month', after normalisation")
    median: Optional[float] = None
    p25: Optional[float] = None
    p75: Optional[float] = None
    disclosed_share: float = Field(description="Share of relevant postings that disclose pay")


class Recommendation(BaseModel):
    """Suggested job title, salary band and top skills to lead the job description with."""

    suggested_title: str
    salary_band: SalaryBand
    top_skills: list[str]


class HiringOutlookLabel(str, Enum):
    FAVOURABLE = "Favourable"
    COMPETITIVE = "Competitive"
    HARD_TO_FILL = "Hard to fill"


class HiringOutlook(BaseModel):
    """Exactly one of the three labels, with a one-line reason, as the PDF requires."""

    label: HiringOutlookLabel
    reason: str


class RunNotes(BaseModel):
    """Questions asked and answered, postings analysed, and assumptions made."""

    questions_asked: list[QuestionAnswer] = Field(default_factory=list)
    postings_fetched: int = 0
    postings_analysed: int = 0
    broaden_attempts: int = 0
    assumptions: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class InsightDraft(BaseModel):
    """One insight as the brief-writing LLM call actually produces it: prose
    only. `confidence` and `postings_count` are deliberately absent here --
    code derives both from the facts `fact_ids` cites (see analysis.py's
    assemble_insights), the same "LLM writes words, code enforces numbers"
    split used everywhere else in this project."""

    text: str
    fact_ids: list[str] = Field(
        description="IDs of the Facts this insight is directly based on; do "
        "not state a number that isn't backed by one of these"
    )


class BriefDraft(BaseModel):
    """The brief-writing LLM call's full structured output. Everything
    classifying or numeric (confidence, postings_count, the outlook label,
    salary_band, top_skills, suggested_title) is decided in code from real
    facts, not by this call -- this call only ever supplies the prose: the
    summary, each insight's text, and the outlook's one-line reason (for a
    label code has already chosen)."""

    summary: str = Field(description="2-3 sentences summarising the market for this role/location")
    insights: list[InsightDraft] = Field(description="3-5 findings, each citing fact_ids")
    outlook_reason: str = Field(
        description="One concise sentence justifying the hiring outlook label "
        "the prompt tells you has already been decided, grounded in the facts given"
    )


class MarketBrief(BaseModel):
    """The final deliverable of Step 5: summary, insights, recommendations,
    hiring outlook and run notes. Serialised to both JSON and Markdown."""

    summary: str
    insights: list[Insight]
    recommendations: Recommendation
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
