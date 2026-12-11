"""Typed graph state for the Talent Market Scout Agent.

See EXPLAINER.md section 3 for the plain-language version: state is the shared
notebook every node reads and writes. Fields with an `Annotated[..., reducer]`
type use a *reducer* -- a rule for combining an old value with a node's update,
instead of the update simply overwriting it. We need that for postings (so a
second fetch round adds to the first instead of replacing it) and for the
small log-style lists (qa_log, assumptions, warnings, batch_results).
"""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

from talent_scout.models import (
    ClarityCheck,
    Fact,
    HiringRequest,
    MarketBrief,
    Posting,
    PostingAnnotation,
    QuestionAnswer,
    SearchPlan,
)


def _dedupe_key(posting: Posting) -> tuple[str, str, str]:
    """Normalised (title, company, location) key -- catches reposts that come
    back from the jobs API under a new posting id."""

    def norm(value: str | None) -> str:
        return (value or "").strip().lower()

    return (norm(posting.title), norm(posting.company), norm(posting.location))


def add_postings(existing: list[Posting] | None, new: list[Posting] | None) -> list[Posting]:
    """Reducer for the `postings` field: merge, deduping by id and by the
    normalised (title, company, location) key from `_dedupe_key`."""
    existing = existing or []
    new = new or []
    seen_ids = {p.id for p in existing}
    seen_keys = {_dedupe_key(p) for p in existing}
    merged = list(existing)
    for posting in new:
        if posting.id in seen_ids:
            continue
        key = _dedupe_key(posting)
        if key in seen_keys:
            continue
        merged.append(posting)
        seen_ids.add(posting.id)
        seen_keys.add(key)
    return merged


class ScoutState(TypedDict, total=False):
    """The graph's shared state. `total=False` because most fields don't exist
    until the node that produces them has run.

    Step 1 -- Intake
        request: the parsed hiring request.

    Step 2 -- Clarify (human-in-the-loop)
        clarity: the LLM's latest "is this request clear?" verdict -- a
            scratch field read immediately by the `route_clarity` conditional
            edge, not meant to be inspected later.
        clarification_rounds: how many clarify/resume cycles have happened,
            capped at 2 so a vague answer can't loop forever.
        qa_log: every question asked and answer given, in order.

    Step 3 -- Plan & gather
        plan: the search plan (title variants, location, dates, target count).
        fetch_messages: the tool-calling conversation for the fetch_agent node
            (uses LangGraph's own `add_messages` reducer).
        postings: deduped postings collected so far, across all fetch rounds.
        fetch_rounds: how many fetch_agent/run_tools round-trips have run in
            total, capping the tool-calling loop so the model can't call the
            jobs API forever.
        retries: how many times we've broadened and re-fetched, capped at 2.

    Step 4 -- Analyse
        batch_results: per-posting relevance/skill annotations from every
            analysis batch, flattened into one list.
        facts: code-computed, numbered facts handed to the brief-writing LLM
            call so every insight it writes can cite real evidence.

    Step 5 -- Brief
        brief: the final MarketBrief.
        assumptions / warnings: short notes accumulated by any node (e.g.
            "annualised 3 hourly rates assuming 40h/week", "Adzuna timed out
            once, retried"), folded into RunNotes at the end.
    """

    # Step 1
    request: HiringRequest

    # Step 2
    clarity: ClarityCheck
    clarification_rounds: int
    qa_log: Annotated[list[QuestionAnswer], operator.add]

    # Step 3
    plan: SearchPlan
    fetch_messages: Annotated[list[BaseMessage], add_messages]
    postings: Annotated[list[Posting], add_postings]
    fetch_rounds: int
    retries: int

    # Step 4
    batch_results: Annotated[list[PostingAnnotation], operator.add]
    facts: list[Fact]

    # Step 5
    brief: MarketBrief
    assumptions: Annotated[list[str], operator.add]
    warnings: Annotated[list[str], operator.add]
