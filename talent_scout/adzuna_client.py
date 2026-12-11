"""Thin client for the Adzuna jobs API.

Kept separate from tools.py on purpose: this module does the actual HTTP call
and is what tests mock, while tools.py only wraps it as a LangChain tool. That
separation means a test can swap in canned postings without touching any
LangChain machinery.

Never raises on an API failure -- the PDF's edge case "jobs API rate limits,
timeouts and errors" means the graph must keep going, so every failure comes
back as a normal structured result (`ok: False`) instead of an exception.
"""

from __future__ import annotations

import os
import time
from typing import Any

import requests

from talent_scout.models import Posting

ADZUNA_BASE_URL = "https://api.adzuna.com/v1/api/jobs"


def _normalise_posting(raw: dict[str, Any]) -> Posting:
    """Turn one raw Adzuna search result into our own `Posting` model."""
    company = (raw.get("company") or {}).get("display_name")
    location = (raw.get("location") or {}).get("display_name")
    category = (raw.get("category") or {}).get("label")
    salary_is_predicted = str(raw.get("salary_is_predicted", "0")) == "1"
    return Posting(
        id=str(raw.get("id", "")),
        title=(raw.get("title") or "").strip(),
        company=company,
        location=location,
        description=(raw.get("description") or "").strip(),
        created=raw.get("created"),
        salary_min=raw.get("salary_min"),
        salary_max=raw.get("salary_max"),
        salary_is_predicted=salary_is_predicted,
        category=category,
        redirect_url=raw.get("redirect_url"),
    )


def search_adzuna(
    *,
    title: str,
    country: str,
    where: str,
    max_days_old: int = 30,
    page: int = 1,
    results_per_page: int = 50,
    app_id: str | None = None,
    app_key: str | None = None,
    max_retries: int = 2,
    timeout: float = 10.0,
    sleep: bool = True,
) -> dict[str, Any]:
    """Search Adzuna for one title / location / page.

    Returns a dict shaped like:
        {"ok": bool, "count": int, "postings": list[Posting], "error": str | None}

    Retries up to `max_retries` times, with exponential backoff, on a timeout,
    a 429 (rate limited) or any other request exception. `sleep=False` lets
    tests exercise the retry path instantly.
    """
    app_id = app_id or os.environ.get("ADZUNA_APP_ID")
    app_key = app_key or os.environ.get("ADZUNA_APP_KEY")
    if not app_id or not app_key:
        return {
            "ok": False,
            "count": 0,
            "postings": [],
            "error": "Missing ADZUNA_APP_ID / ADZUNA_APP_KEY",
        }

    url = f"{ADZUNA_BASE_URL}/{country}/search/{page}"
    params = {
        "app_id": app_id,
        "app_key": app_key,
        "what": title,
        "where": where,
        "max_days_old": max_days_old,
        "results_per_page": results_per_page,
        "content-type": "application/json",
    }

    last_error = "unknown error"
    for attempt in range(max_retries + 1):
        try:
            response = requests.get(url, params=params, timeout=timeout)
            if response.status_code == 429:
                last_error = "rate limited (429)"
                if sleep:
                    time.sleep(min(2**attempt, 8))
                continue
            response.raise_for_status()
            data = response.json()
            postings = [_normalise_posting(r) for r in data.get("results", [])]
            return {
                "ok": True,
                "count": data.get("count", len(postings)),
                "postings": postings,
                "error": None,
            }
        except requests.exceptions.Timeout:
            last_error = "timeout"
            if sleep:
                time.sleep(min(2**attempt, 8))
        except requests.exceptions.RequestException as exc:
            last_error = str(exc)
            if sleep:
                time.sleep(min(2**attempt, 8))

    return {"ok": False, "count": 0, "postings": [], "error": last_error}
