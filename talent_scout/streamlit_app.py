"""Wave 4 stretch goal: a minimal Streamlit UI for the clarify and
plan-approval pauses.

Run with:
    streamlit run talent_scout/streamlit_app.py

This is the same graph as the CLI (`cli.py`) -- no changes to graph.py's
nodes or routing from this file -- just a browser-based way to handle both
`interrupt()` pauses instead of a terminal `input()` prompt. Session state
across Streamlit's rerun-the-whole-script model is kept in
`st.session_state`, keyed by a per-browser-session `thread_id` so
LangGraph's checkpointer resumes the right run.

Known limitation (stated honestly, same spirit as the rest of this
project): `build_app()` is cached once per server process with
`st.cache_resource`, so its `MemorySaver` checkpoint store is shared across
every visitor to this server, not per-session. That's fine for this
single-user local demo -- each session still gets its own `thread_id`, so
runs never collide -- but it would need a persistent, per-user checkpointer
for a real multi-tenant deployment.
"""

from __future__ import annotations

import sys
import uuid
from pathlib import Path

# Streamlit Cloud (and `streamlit run talent_scout/streamlit_app.py` from
# outside the repo root) puts this file's own directory on sys.path, not
# the repo root above it -- so `talent_scout` isn't importable as a package
# from inside itself. Add the repo root explicitly before the local import.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st
from langgraph.types import Command

from talent_scout.graph import build_app
from talent_scout.models import HiringRequest
from talent_scout.rendering import render_markdown

st.set_page_config(page_title="Talent Market Scout", page_icon="📊")


@st.cache_resource
def get_app():
    return build_app()


def _reset() -> None:
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.stage = "idle"
    st.session_state.questions = []
    st.session_state.plan_preview = None
    st.session_state.result = None
    st.session_state.clarify_round = 0


def _set_questions(questions: list[str]) -> None:
    """Advances the clarify round counter whenever a new question set comes
    in. The per-round counter is folded into each answer box's widget key
    (see the clarify_form below) so Streamlit never carries a leftover
    value from one round's box into the next round's box at the same
    index -- found via a real run where round 2 asked fewer questions than
    round 1 and the leftover text landed against the wrong question."""
    st.session_state.questions = questions
    st.session_state.clarify_round += 1


def _handle_result(result: dict) -> None:
    """Branches on whichever of the two interrupt() pauses (if any) the
    graph stopped at, or moves to "done" if neither did."""
    if "__interrupt__" not in result:
        st.session_state.stage = "done"
        st.session_state.result = result
        return

    payload = result["__interrupt__"][0].value
    if payload.get("type") == "plan_approval":
        st.session_state.stage = "awaiting_plan_approval"
        st.session_state.plan_preview = payload["plan"]
    else:
        st.session_state.stage = "awaiting_answers"
        _set_questions(payload["questions"])


if "stage" not in st.session_state:
    _reset()

st.title("Talent Market Scout Agent")
st.caption(
    "Turns a hiring request into an evidence-backed talent market brief: "
    "how many jobs are open, what they pay, which skills employers want, "
    "and how hard the role will be to hire."
)

awaiting = st.session_state.stage in ("awaiting_answers", "awaiting_plan_approval")
raw_text = st.text_input(
    "Hiring request", placeholder='e.g. "Data Analyst, Bangalore"', disabled=awaiting, key="raw_text"
)

col1, col2 = st.columns([1, 5])
with col1:
    search_clicked = st.button("Search", disabled=awaiting or not raw_text)
with col2:
    if st.button("Start over"):
        _reset()
        st.rerun()

app = get_app()
config = {"configurable": {"thread_id": st.session_state.thread_id}}

if search_clicked:
    st.session_state.result = None
    with st.spinner("Searching real job postings..."):
        result = app.invoke({"request": HiringRequest(raw_text=raw_text)}, config=config)
    _handle_result(result)
    st.rerun()

if st.session_state.stage == "awaiting_answers":
    st.info("The agent needs a bit more detail before it can search real postings:")
    with st.form(f"clarify_form_{st.session_state.clarify_round}"):
        answers = [
            st.text_input(question, key=f"answer_{st.session_state.clarify_round}_{i}")
            for i, question in enumerate(st.session_state.questions)
        ]
        submitted = st.form_submit_button("Submit answers")
    if submitted:
        with st.spinner("Resuming..."):
            result = app.invoke(Command(resume=answers), config=config)
        _handle_result(result)
        st.rerun()

if st.session_state.stage == "awaiting_plan_approval":
    st.info("Review the search plan before any real postings are fetched:")
    st.json(st.session_state.plan_preview)
    with st.form("plan_approval_form"):
        change_request = st.text_input("Describe changes (leave blank to approve as-is)", key="plan_change_request")
        submitted = st.form_submit_button("Continue")
    if submitted:
        with st.spinner("Continuing..."):
            result = app.invoke(Command(resume=change_request), config=config)
        _handle_result(result)
        st.rerun()

if st.session_state.stage == "done" and st.session_state.result:
    result = st.session_state.result
    brief = result["brief"]
    request = result["request"]
    st.markdown(render_markdown(brief, request.role or request.raw_text, request.location or "unspecified"))
    with st.expander("Raw JSON"):
        st.code(brief.model_dump_json(indent=2), language="json")
