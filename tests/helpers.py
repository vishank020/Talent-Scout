"""Shared test helpers."""

from __future__ import annotations

from langchain_core.messages import AIMessage

from talent_scout.models import Posting


def make_posting(
    id: str,
    title: str = "Data Analyst",
    company: str = "Acme",
    location: str = "Bangalore",
    salary_min: float | None = None,
    salary_max: float | None = None,
    description: str = "",
) -> Posting:
    return Posting(
        id=id,
        title=title,
        company=company,
        location=location,
        description=description,
        salary_min=salary_min,
        salary_max=salary_max,
    )


def tool_call_message(name: str, args: dict, call_id: str) -> AIMessage:
    """An AIMessage that asks to call one tool -- what a real tool-calling
    model would produce when it decides to search."""
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def final_message(content: str = "Done searching.") -> AIMessage:
    """An AIMessage with no tool calls -- what the model produces when it
    decides it has enough postings and stops the fetch loop."""
    return AIMessage(content=content)


class FakeToolCallingModel:
    """Stands in for `bind_tools([...])`'s return value. Pops responses off a
    queue; once exhausted, always returns a no-tool-calls message so a test
    bug can't hang a loop that should have stopped."""

    def __init__(self, responses: list[AIMessage]):
        self._responses = list(responses)
        self.invocations: list[list] = []

    def invoke(self, messages):
        self.invocations.append(messages)
        if self._responses:
            return self._responses.pop(0)
        return final_message("No more canned responses; stopping.")
