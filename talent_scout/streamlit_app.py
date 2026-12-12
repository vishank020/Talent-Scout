"""Wave 4 stretch goal: a minimal Streamlit UI for the clarify pause.

Run with:
    streamlit run talent_scout/streamlit_app.py

This is the same graph as the CLI (`cli.py`) -- no changes to graph.py at
all -- just a browser-based way to handle the interrupt() pause instead of
a terminal `input()` prompt. Session state across Streamlit's rerun-the-
whole-script model is kept in `st.session_state`, keyed by a per-browser-
session `thread_id` so LangGraph's checkpointer resumes the right run.

Known limitation (stated honestly, same spirit as the rest of this
project): `build_app()` is cached once per server process with
`st.cache_resource`, so its `MemorySaver` checkpoint store is shared across
every visitor to this server, not per-session. That's fine for this
single-user local demo -- each session still gets its own `thread_id`, so
runs never collide -- but it would need a persistent, per-user checkpointer
for a real multi-tenant deployment.
"""

from __future__ import annotations

import uuid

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
    st.session_state.result = None


if "stage" not in st.session_state:
    _reset()

st.title("Talent Market Scout Agent")
st.caption(
    "Turns a hiring request into an evidence-backed talent market brief: "
    "how many jobs are open, what they pay, which skills employers want, "
    "and how hard the role will be to hire."
)

awaiting = st.session_state.stage == "awaiting_answers"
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
    if "__interrupt__" in result:
        st.session_state.stage = "awaiting_answers"
        st.session_state.questions = result["__interrupt__"][0].value["questions"]
    else:
        st.session_state.stage = "done"
        st.session_state.result = result
    st.rerun()

if st.session_state.stage == "awaiting_answers":
    st.info("The agent needs a bit more detail before it can search real postings:")
    with st.form("clarify_form"):
        answers = [
            st.text_input(question, key=f"answer_{i}") for i, question in enumerate(st.session_state.questions)
        ]
        submitted = st.form_submit_button("Submit answers")
    if submitted:
        with st.spinner("Resuming..."):
            result = app.invoke(Command(resume=answers), config=config)
        if "__interrupt__" in result:
            st.session_state.questions = result["__interrupt__"][0].value["questions"]
        else:
            st.session_state.stage = "done"
            st.session_state.result = result
        st.rerun()

if st.session_state.stage == "done" and st.session_state.result:
    result = st.session_state.result
    brief = result["brief"]
    request = result["request"]
    st.markdown(render_markdown(brief, request.role or request.raw_text, request.location or "unspecified"))
    with st.expander("Raw JSON"):
        st.code(brief.model_dump_json(indent=2), language="json")
