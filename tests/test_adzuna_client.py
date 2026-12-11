"""Tests for the Adzuna client's graceful-failure behaviour -- PDF edge case
'Jobs API rate limits, timeouts and errors'. All HTTP calls are mocked;
no network access and no real API key is needed."""

from __future__ import annotations

import requests

from talent_scout.adzuna_client import search_adzuna


def test_missing_credentials_returns_structured_error(monkeypatch):
    monkeypatch.delenv("ADZUNA_APP_ID", raising=False)
    monkeypatch.delenv("ADZUNA_APP_KEY", raising=False)

    result = search_adzuna(title="Data Analyst", country="in", where="Bangalore")

    assert result["ok"] is False
    assert result["postings"] == []
    assert "adzuna_app" in result["error"].lower()


def test_successful_response_is_normalised(monkeypatch):
    def fake_get(url, params, timeout):
        class Response:
            status_code = 200

            def raise_for_status(self):
                pass

            def json(self):
                return {
                    "count": 123,
                    "results": [
                        {
                            "id": "abc",
                            "title": "Data Analyst",
                            "company": {"display_name": "Acme"},
                            "location": {"display_name": "Bangalore"},
                            "description": "Analyse data.",
                            "created": "2026-01-01T00:00:00Z",
                            "salary_min": 600000,
                            "salary_max": 900000,
                            "salary_is_predicted": "0",
                            "category": {"label": "IT Jobs"},
                            "redirect_url": "https://example.com/job/abc",
                        }
                    ],
                }

        return Response()

    monkeypatch.setattr("requests.get", fake_get)

    result = search_adzuna(
        title="Data Analyst", country="in", where="Bangalore", app_id="id", app_key="key"
    )

    assert result["ok"] is True
    assert result["count"] == 123
    assert len(result["postings"]) == 1
    posting = result["postings"][0]
    assert posting.id == "abc"
    assert posting.company == "Acme"
    assert posting.salary_is_predicted is False


def test_timeout_retries_then_fails_gracefully(monkeypatch):
    calls = {"n": 0}

    def fake_get(url, params, timeout):
        calls["n"] += 1
        raise requests.exceptions.Timeout("simulated timeout")

    monkeypatch.setattr("requests.get", fake_get)

    result = search_adzuna(
        title="Data Analyst",
        country="in",
        where="Bangalore",
        app_id="id",
        app_key="key",
        max_retries=2,
        sleep=False,
    )

    assert calls["n"] == 3  # initial attempt + 2 retries
    assert result["ok"] is False
    assert result["error"] == "timeout"
    assert result["postings"] == []


def test_rate_limit_retries_then_recovers(monkeypatch):
    calls = {"n": 0}

    class RateLimited:
        status_code = 429

    class Success:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return {"count": 0, "results": []}

    def fake_get(url, params, timeout):
        calls["n"] += 1
        return RateLimited() if calls["n"] == 1 else Success()

    monkeypatch.setattr("requests.get", fake_get)

    result = search_adzuna(
        title="Data Analyst",
        country="in",
        where="Bangalore",
        app_id="id",
        app_key="key",
        sleep=False,
    )

    assert calls["n"] == 2
    assert result["ok"] is True
