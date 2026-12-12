"""Wave 2 market analysis: the PDF's Step 4 (demand, compensation, skills)
and the code side of Step 5 (confidence tags, the hiring outlook label, and
assembling the final brief around one real LLM call for the prose).

The guiding rule throughout (see DECISIONS.md D-005): **code computes every
number, the LLM only ever writes words.** Concretely:

  - Relevance and skill mentions per posting: the one place the LLM touches
    individual postings (`annotate_postings`), batched so a >200-posting
    run never overflows the context window (PDF Step 4 edge case).
  - Demand, skill counts, salary stats, confidence tags and the hiring
    outlook *label*: all plain code, all traceable to real postings.
  - The brief's summary, each insight's sentence, and the outlook's one-line
    *reason*: the one LLM call that writes prose (`write_brief_with_llm`),
    constrained to cite numbered `Fact`s so code can re-derive and enforce
    every classifying/numeric field afterwards (`assemble_insights`).
"""

from __future__ import annotations

import math
from collections import Counter
from datetime import datetime, timezone

from talent_scout.models import (
    BatchAnalysis,
    BriefDraft,
    ConfidenceTag,
    Fact,
    HiringOutlook,
    HiringOutlookLabel,
    Insight,
    InsightDraft,
    MarketBrief,
    Posting,
    PostingAnnotation,
    QuestionAnswer,
    Recommendation,
    RunNotes,
    SalaryBand,
)
from talent_scout.structured import call_structured

# ---------------------------------------------------------------------------
# Confidence thresholds -- "you set and justify the thresholds" (PDF Step 5)
# ---------------------------------------------------------------------------

HIGH_CONFIDENCE_MIN = 30
MEDIUM_CONFIDENCE_MIN = 10


def confidence_for(count: int) -> ConfidenceTag:
    """High >= 30 postings, Medium 10-29, Low < 10. Justified in the write-up:
    these are the same thresholds the hiring outlook's volume signal uses, so
    a Favourable outlook always comes with at least High-confidence demand
    evidence behind it."""
    if count >= HIGH_CONFIDENCE_MIN:
        return ConfidenceTag.HIGH
    if count >= MEDIUM_CONFIDENCE_MIN:
        return ConfidenceTag.MEDIUM
    return ConfidenceTag.LOW


# ---------------------------------------------------------------------------
# Step 4a -- relevance + skill annotation, batched for the >200 edge case
# ---------------------------------------------------------------------------

ANNOTATION_BATCH_SIZE = 40
DESCRIPTION_CHARS_FOR_ANNOTATION = 600


def batch_postings(postings: list[Posting], batch_size: int = ANNOTATION_BATCH_SIZE) -> list[list[Posting]]:
    """Split postings into fixed-size batches. With the default batch size,
    any run over 200 postings naturally becomes 6+ batches -- this is what
    satisfies the PDF's 'split into batches so you stay within the context
    window' requirement, without special-casing the number 200 anywhere."""
    return [postings[i : i + batch_size] for i in range(0, len(postings), batch_size)]


def _annotation_prompt(role: str, location: str, postings: list[Posting]) -> str:
    lines = [
        f"id={p.id} | title={p.title!r} | company={p.company!r} | "
        f"description={p.description[:DESCRIPTION_CHARS_FOR_ANNOTATION]!r}"
        for p in postings
    ]
    return (
        f"These are real job postings fetched for the role '{role}' in '{location}'. "
        "For EACH posting id below, decide:\n"
        "1. is_relevant: true only if the posting genuinely matches this role -- "
        "not merely a loosely related title.\n"
        "2. skills: the specific skills, tools, languages or technologies this "
        "posting's own text actually mentions (not skills you'd merely expect "
        "for the role in general). Use short names as written, e.g. 'Python', "
        "'SQL', 'AWS'. Use an empty list if none are mentioned or the posting "
        "is not relevant.\n\n"
        + "\n".join(lines)
        + "\n\nReturn exactly one annotation per posting id listed above."
    )


def annotate_postings(role: str, location: str, postings: list[Posting]) -> list[PostingAnnotation]:
    """Step 4's LLM relevance + skill extraction, one call per batch.
    Defensive against the model skipping an id (treated as not relevant,
    no skills) or inventing one (silently ignored, since we only ever look
    up ids that were actually in the batch we sent)."""
    annotations: list[PostingAnnotation] = []
    for batch in batch_postings(postings):
        result = call_structured(_annotation_prompt(role, location, batch), BatchAnalysis)
        by_id = {a.posting_id: a for a in result.annotations}
        for posting in batch:
            annotations.append(
                by_id.get(posting.id)
                or PostingAnnotation(posting_id=posting.id, is_relevant=False, skills=[])
            )
    return annotations


# ---------------------------------------------------------------------------
# Step 4b -- skills: counted once per posting, spelling variants merged
# ---------------------------------------------------------------------------

# Not exhaustive by design -- anything not listed here falls back to a
# title-cased, whitespace-collapsed version of whatever the LLM wrote, so an
# unfamiliar spelling is never silently dropped, just not merged with a
# known variant.
SKILL_ALIASES: dict[str, str] = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "node": "Node.js",
    "nodejs": "Node.js",
    "node.js": "Node.js",
    "python": "Python",
    "sql": "SQL",
    "powerbi": "Power BI",
    "power bi": "Power BI",
    "aws": "AWS",
    "gcp": "GCP",
    "azure": "Azure",
    "excel": "Excel",
    "ml": "Machine Learning",
    "machine learning": "Machine Learning",
    "ai": "Artificial Intelligence",
    "tableau": "Tableau",
    "looker": "Looker",
    "spark": "Apache Spark",
    "pyspark": "Apache Spark",
    "docker": "Docker",
    "git": "Git",
    "java": "Java",
    "golang": "Go",
    "go": "Go",
    "r": "R",
    "c++": "C++",
    "c#": "C#",
}


def normalise_skill(raw: str) -> str:
    """Canonical display name for one skill mention."""
    key = " ".join(raw.strip().lower().split())
    if key in SKILL_ALIASES:
        return SKILL_ALIASES[key]
    if raw.isupper() and len(raw) <= 5:
        return raw  # keep short acronyms (e.g. "ETL") as written
    return key.title() if key else raw


def count_skills(annotations: list[PostingAnnotation]) -> list[tuple[str, int]]:
    """Each skill counted once per posting (PDF Step 4), merged via
    `normalise_skill`, over relevant postings only. Sorted most common first."""
    counter: Counter[str] = Counter()
    for ann in annotations:
        if not ann.is_relevant:
            continue
        unique_skills = {normalise_skill(s) for s in ann.skills if s and s.strip()}
        counter.update(unique_skills)
    return counter.most_common()


# ---------------------------------------------------------------------------
# Step 4c -- demand & volume
# ---------------------------------------------------------------------------


def _parse_created(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def compute_demand(relevant_postings: list[Posting]) -> dict:
    """Count, top hiring employers, and how recent postings are."""
    employer_counts: Counter[str] = Counter(p.company for p in relevant_postings if p.company)
    now = datetime.now(timezone.utc)
    dated = recent_30d = 0
    for posting in relevant_postings:
        created = _parse_created(posting.created)
        if created is None:
            continue
        dated += 1
        if (now - created).days <= 30:
            recent_30d += 1
    return {
        "count": len(relevant_postings),
        "top_employers": employer_counts.most_common(5),
        "distinct_employers": len(employer_counts),
        "recent_30d": recent_30d,
        "dated_count": dated,
    }


# ---------------------------------------------------------------------------
# Step 4d -- compensation: one currency, one period, median + middle 50%
# ---------------------------------------------------------------------------

# Adzuna returns salary figures in the local currency of the searched
# country, never converted -- this is a label for that currency, not a
# conversion. See DECISIONS.md D-007: we never invent an FX rate.
COUNTRY_CURRENCY: dict[str, str] = {
    "in": "INR",
    "us": "USD",
    "gb": "GBP",
    "au": "AUD",
    "ca": "CAD",
    "de": "EUR",
    "fr": "EUR",
    "nl": "EUR",
    "it": "EUR",
    "es": "EUR",
    "at": "EUR",
    "sg": "SGD",
    "nz": "NZD",
    "za": "ZAR",
    "pl": "PLN",
    "br": "BRL",
    "mx": "MXN",
}

# Thresholds for the "hourly vs annual" edge case (PDF Step 6). Deliberately
# simple and currency-agnostic: a genuine annual salary is virtually never
# under 1,000 units of any real currency, and a genuine monthly salary is
# virtually never over 20,000. Ambiguous figures near these boundaries are
# rare in practice; every conversion made is logged as an assumption rather
# than applied silently.
HOURLY_CEILING = 1_000
MONTHLY_CEILING = 20_000
HOURS_PER_YEAR = 2_080  # 40h/week x 52 weeks -- a stated, logged assumption
MAX_PLAUSIBLE_ANNUAL = 100_000_000


def _percentile(sorted_values: list[float], pct: float) -> float | None:
    """Linear-interpolation percentile (numpy's default method), hand-rolled
    to avoid an extra dependency for one small, explainable calculation."""
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return round(sorted_values[0], 2)
    k = (len(sorted_values) - 1) * pct
    f, c = math.floor(k), math.ceil(k)
    if f == c:
        return round(sorted_values[int(k)], 2)
    return round(sorted_values[f] * (c - k) + sorted_values[c] * (k - f), 2)


def compute_salary_band(
    relevant_postings: list[Posting], currency: str, period: str = "year"
) -> tuple[SalaryBand, list[str]]:
    """Median + middle 50% + disclosed share, in one currency and period.
    Excludes Adzuna's own *predicted* salaries (algorithmic guesses, not
    employer-disclosed) from both the disclosed-share and the band itself --
    this is "evidence-backed," so only real employer-provided figures count."""
    annual_values: list[float] = []
    hourly_count = monthly_count = dropped_count = disclosed_count = 0

    for posting in relevant_postings:
        if posting.salary_is_predicted:
            continue
        candidates = [v for v in (posting.salary_min, posting.salary_max) if v]
        if not candidates:
            continue
        disclosed_count += 1
        midpoint = sum(candidates) / len(candidates)

        if midpoint <= 0 or midpoint > MAX_PLAUSIBLE_ANNUAL:
            dropped_count += 1
        elif midpoint < HOURLY_CEILING:
            annual_values.append(midpoint * HOURS_PER_YEAR)
            hourly_count += 1
        elif midpoint < MONTHLY_CEILING:
            annual_values.append(midpoint * 12)
            monthly_count += 1
        else:
            annual_values.append(midpoint)

    annual_values.sort()
    band = SalaryBand(
        currency=currency,
        period=period,
        median=_percentile(annual_values, 0.5),
        p25=_percentile(annual_values, 0.25),
        p75=_percentile(annual_values, 0.75),
        disclosed_share=(
            round(disclosed_count / len(relevant_postings), 3) if relevant_postings else 0.0
        ),
    )

    assumptions = []
    if hourly_count:
        assumptions.append(
            f"Annualised {hourly_count} posting(s) assumed to list an hourly rate (x{HOURS_PER_YEAR}h/yr)."
        )
    if monthly_count:
        assumptions.append(f"Annualised {monthly_count} posting(s) assumed to list a monthly rate (x12).")
    if dropped_count:
        assumptions.append(
            f"Excluded {dropped_count} posting(s) with a non-positive or implausibly large salary value."
        )
    return band, assumptions


def resolve_currency(country: str, requested_currency: str | None) -> tuple[str, list[str]]:
    """The currency to label salary figures with, plus any note needed. We
    never convert currencies (no live FX data, and D-007 says never invent
    a rate) -- if the user asked for a different currency than the search
    country's native one, we say so honestly instead of silently ignoring it."""
    native = COUNTRY_CURRENCY.get(country.lower(), "local currency")
    notes = []
    if requested_currency and requested_currency.strip().upper() != native.upper():
        notes.append(
            f"Requested currency {requested_currency.strip().upper()} was not applied -- "
            f"no live exchange rate is available, so salary figures are reported in "
            f"{native}, the native currency for this search."
        )
    return native, notes


# ---------------------------------------------------------------------------
# Step 5a -- the hiring outlook LABEL (code-decided; only the reason is LLM-written)
# ---------------------------------------------------------------------------


def decide_outlook_label(relevant_count: int, top_employer_share: float) -> HiringOutlookLabel:
    """Posting volume is the primary signal (the same thresholds as
    confidence), with employer concentration as a secondary one: many
    postings spread across many employers suggests a common, well-supplied
    role (Favourable); fewer postings, or postings concentrated among very
    few employers, suggest a more specialised or harder-to-fill one.

    Acknowledged limitation (stated honestly in the write-up): this is a
    posting-volume/concentration proxy for hiring difficulty, not a direct
    measurement of candidate supply -- we only have job-ad data, not
    candidate-pool data.
    """
    if relevant_count < MEDIUM_CONFIDENCE_MIN:
        return HiringOutlookLabel.HARD_TO_FILL
    if relevant_count >= HIGH_CONFIDENCE_MIN and top_employer_share < 0.5:
        return HiringOutlookLabel.FAVOURABLE
    return HiringOutlookLabel.COMPETITIVE


# ---------------------------------------------------------------------------
# Step 5b -- the fact sheet handed to the brief-writing LLM call
# ---------------------------------------------------------------------------


def build_facts(demand: dict, skill_counts: list[tuple[str, int]], disclosed_count: int) -> list[Fact]:
    facts = [Fact(id="F1", text="Total relevant postings found", postings_count=demand["count"])]
    for i, (employer, count) in enumerate(demand["top_employers"], start=1):
        facts.append(Fact(id=f"E{i}", text=f"Top hiring employer: {employer}", postings_count=count))
    for i, (skill, count) in enumerate(skill_counts[:10], start=1):
        facts.append(Fact(id=f"S{i}", text=f"Skill mentioned: {skill}", postings_count=count))
    facts.append(
        Fact(id="P1", text="Postings disclosing a non-predicted salary", postings_count=disclosed_count)
    )
    return facts


def _brief_prompt(
    role: str, location: str, facts: list[Fact], salary_band: SalaryBand, outlook_label: HiringOutlookLabel
) -> str:
    facts_text = "\n".join(f"{f.id}: {f.text} ({f.postings_count} postings)" for f in facts)
    if salary_band.median is not None:
        salary_text = (
            f"Median {salary_band.median:,.0f} {salary_band.currency}/{salary_band.period}, "
            f"middle 50% range {salary_band.p25:,.0f}-{salary_band.p75:,.0f} {salary_band.currency}, "
            f"{salary_band.disclosed_share:.0%} of postings disclose pay."
        )
    else:
        salary_text = "No employer-disclosed salary data is available for this search."

    return (
        f"Write part of a talent market brief for a '{role}' role in '{location}', "
        "for a customer success manager to hand to a client. Be specific and concrete; "
        "never state a number that isn't backed by one of the facts below.\n\n"
        f"Facts (cite these ids in each insight's fact_ids):\n{facts_text}\n\n"
        f"Compensation: {salary_text}\n\n"
        f"The hiring outlook has already been decided as: {outlook_label.value}. "
        "Write exactly one concise, specific sentence justifying this outlook, "
        "grounded only in the facts above.\n\n"
        "Also write a 2-3 sentence summary of this market, and 3-5 insights, "
        "each citing the fact_ids it's based on."
    )


def write_brief_with_llm(
    role: str, location: str, facts: list[Fact], salary_band: SalaryBand, outlook_label: HiringOutlookLabel
) -> BriefDraft:
    return call_structured(_brief_prompt(role, location, facts, salary_band, outlook_label), BriefDraft)


def _zero_postings_draft(role: str, location: str) -> BriefDraft:
    """Deliberately skips the LLM call: with zero relevant postings there is
    nothing to write prose about, and asking an LLM to do so risks it
    inventing plausible-sounding but fabricated detail. A deterministic,
    honest draft is both safer and cheaper (PDF edge case: niche roles /
    very few postings must not crash or return garbage)."""
    return BriefDraft(
        summary=(
            f"No relevant postings were found for {role} in {location} after "
            "searching Adzuna. This may mean the role or location is genuinely "
            "niche, or that the search terms didn't match how employers post."
        ),
        insights=[
            InsightDraft(
                text="Zero relevant postings were found for this role and location.",
                fact_ids=["F1"],
            )
        ],
        outlook_reason=(
            "No postings were found, so talent availability cannot be assessed "
            "from job-ad data alone; treat this result as directional only."
        ),
    )


def assemble_insights(draft_insights: list[InsightDraft], facts_by_id: dict[str, Fact]) -> list[Insight]:
    """Confidence and postings_count come from the *weakest* fact each
    insight cites -- never from the LLM's own claim. An insight citing no
    valid fact id is kept (so nothing silently vanishes) but anchored to 0."""
    insights = []
    for draft in draft_insights:
        valid_ids = [fid for fid in draft.fact_ids if fid in facts_by_id]
        count = min((facts_by_id[fid].postings_count for fid in valid_ids), default=0)
        insights.append(
            Insight(text=draft.text, confidence=confidence_for(count), postings_count=count, fact_ids=valid_ids)
        )
    return insights


def suggested_title(role: str, relevant_postings: list[Posting]) -> str:
    """The most common actual posting title among relevant postings -- more
    traceable than letting the LLM invent a title from nothing."""
    titles = Counter(p.title for p in relevant_postings if p.title)
    return titles.most_common(1)[0][0] if titles else role


# ---------------------------------------------------------------------------
# Orchestration: build the full MarketBrief
# ---------------------------------------------------------------------------


def build_brief(
    *,
    role: str,
    location: str,
    currency: str,
    postings: list[Posting],
    annotations: list[PostingAnnotation],
    broaden_attempts: int,
    questions_asked: list[QuestionAnswer],
    assumptions: list[str],
    warnings: list[str],
) -> MarketBrief:
    relevant_ids = {a.posting_id for a in annotations if a.is_relevant}
    relevant_postings = [p for p in postings if p.id in relevant_ids]

    demand = compute_demand(relevant_postings)
    skill_counts = count_skills(annotations)
    salary_band, salary_assumptions = compute_salary_band(relevant_postings, currency)

    top_employer_count = demand["top_employers"][0][1] if demand["top_employers"] else 0
    top_employer_share = (top_employer_count / demand["count"]) if demand["count"] else 0.0
    outlook_label = decide_outlook_label(demand["count"], top_employer_share)

    disclosed_count = round(salary_band.disclosed_share * demand["count"])
    facts = build_facts(demand, skill_counts, disclosed_count)
    facts_by_id = {fact.id: fact for fact in facts}

    if demand["count"] == 0:
        draft = _zero_postings_draft(role, location)
    else:
        draft = write_brief_with_llm(role, location, facts, salary_band, outlook_label)

    return MarketBrief(
        summary=draft.summary,
        insights=assemble_insights(draft.insights, facts_by_id),
        recommendations=Recommendation(
            suggested_title=suggested_title(role, relevant_postings),
            salary_band=salary_band,
            top_skills=[skill for skill, _ in skill_counts[:5]],
        ),
        hiring_outlook=HiringOutlook(label=outlook_label, reason=draft.outlook_reason),
        run_notes=RunNotes(
            questions_asked=questions_asked,
            postings_fetched=len(postings),
            postings_analysed=len(postings),
            broaden_attempts=broaden_attempts,
            assumptions=[*assumptions, *salary_assumptions],
            warnings=warnings,
        ),
    )
