"""The jobs API exposed as a LangChain tool, bound to the model.

The PDF's minimum bar: "Tool calling: the jobs API exposed as a LangChain tool
(@tool) bound to the model." The model decides which title variants and pages
to request; this module only executes what it asks for.

Design note (see DECISIONS.md D-009): the tool uses LangChain's
`response_format="content_and_artifact"`. `content` is the compact summary the
*model* sees in its own message history (so the tool-calling loop stays small
and cheap); `artifact` carries the full, untruncated `Posting` objects, which
the graph's `run_tools` node pulls out and merges into `state["postings"]` for
real analysis later. The model never needs to see full job descriptions to
decide whether to keep searching.
"""

from __future__ import annotations

from langchain_core.tools import tool

from talent_scout.adzuna_client import search_adzuna
from talent_scout.models import Posting

DESCRIPTION_PREVIEW_CHARS = 200


@tool(response_format="content_and_artifact")
def search_jobs(
    title: str,
    country: str,
    where: str,
    max_days_old: int = 30,
    page: int = 1,
) -> tuple[dict, list[dict]]:
    """Search real job postings via the Adzuna jobs API.

    Args:
        title: Job title or title variant to search for, e.g. "Data Analyst".
        country: Two-letter Adzuna country code, e.g. "in" (India),
            "us" (United States), "gb" (United Kingdom).
        where: Free-text location, e.g. "Bangalore" or "Texas".
        max_days_old: Only return postings at most this many days old.
        page: Which page of up to 50 results to fetch (1-based). Call again
            with a higher page number to gather more postings for the same
            title and location.

    Returns a summary with: ok, count (Adzuna's total estimated matches for
    this search), returned (postings on this page), sample_titles, and error
    (if any). The full postings are carried separately and merged into the
    agent's state -- you do not need to re-read them from this summary.
    """
    result = search_adzuna(title=title, country=country, where=where, max_days_old=max_days_old, page=page)
    postings: list[Posting] = result["postings"]

    content = {
        "ok": result["ok"],
        "count": result["count"],
        "returned": len(postings),
        "sample_titles": [p.title for p in postings[:10]],
        "error": result["error"],
    }
    artifact = [p.model_dump() for p in postings]
    return content, artifact
