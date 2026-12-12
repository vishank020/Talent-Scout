"""Minimal CLI runner: submit a hiring request, answer clarifying questions
if the agent pauses, and print the resulting market brief.

Usage:
    python -m talent_scout.cli "Data Analyst, Bangalore"
    python -m talent_scout.cli "Engineer, Texas"
"""

from __future__ import annotations

import sys
import uuid

from langgraph.types import Command

from talent_scout.graph import build_app
from talent_scout.models import HiringRequest
from talent_scout.rendering import render_markdown


def run(raw_text: str) -> dict:
    """Run one request end to end, handling the pause via stdin. Returns the
    final graph state (with `brief` set) for callers that want it directly
    (e.g. a script generating the `samples/` runs)."""
    app = build_app()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    result = app.invoke({"request": HiringRequest(raw_text=raw_text)}, config=config)

    while "__interrupt__" in result:
        questions = result["__interrupt__"][0].value["questions"]
        print("\nThe agent needs a bit more detail:")
        answers = [input(f"  {question}\n  > ") for question in questions]
        result = app.invoke(Command(resume=answers), config=config)

    return result


def main() -> None:
    if len(sys.argv) < 2:
        print('Usage: python -m talent_scout.cli "Data Analyst, Bangalore"')
        sys.exit(1)

    result = run(" ".join(sys.argv[1:]))
    brief = result["brief"]
    request = result["request"]

    print("\n=== Market Brief (Markdown) ===")
    print(render_markdown(brief, request.role or request.raw_text, request.location or "unspecified"))

    print("=== Market Brief (JSON) ===")
    print(brief.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
