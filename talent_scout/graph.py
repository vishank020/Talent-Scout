"""The agent's LangGraph `StateGraph`: nodes, the two conditional edges, and
the human-in-the-loop pauses.

See EXPLAINER.md sections 2 and 4 for the plain-language version. In short:

    START -> intake -> check_clarity --(ambiguous)--> clarify [interrupt]
                            ^                              |
                            |______________________________|
                            |(clear, or clarification rounds used up)
                            v
                          plan -> approve_plan [interrupt] -> fetch_agent <--> run_tools
                                       |
                                       v (model stops calling tools, or fetch_rounds cap hit)
                                 assess_coverage --(too few & retries<2)--> broaden --> fetch_agent
                                       |
                                       v (enough, or retries used up)
                                   analyse -> write_brief -> END

Routing decision 1 ("Request clear?") = `route_clarity`.
Routing decision 2 ("Enough postings?") = `route_coverage`.
These are the PDF's own two named decisions.

`approve_plan` (D-028) is the Wave 4 stretch good-to-have "second pause for
plan approval": one more `interrupt()`, after `plan` but before any real
jobs-API call, so the caller can catch a wrong plan (bad country code, wrong
title variants) before spending real Adzuna calls on it. Same rule as
`clarify` (D-004): no LLM call before the `interrupt()` in that node, since
LangGraph re-runs a node from its start on resume.
"""

from __future__ import annotations

import json

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.config import get_store
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.store.memory import InMemoryStore
from langgraph.types import interrupt

import talent_scout.models as models_module
from talent_scout.analysis import annotate_postings, build_brief, resolve_currency
from talent_scout.llm import bind_tools
from talent_scout.models import ClarityCheck, HiringRequest, Posting, QuestionAnswer, SearchPlan, WorkMode
from talent_scout.state import ScoutState
from talent_scout.structured import call_structured
from talent_scout.tools import search_jobs

# Caps -- our own design decisions (DECISIONS.md), not stated numbers from the
# PDF except where noted. Each exists so a node can't loop forever.
MAX_CLARIFICATION_ROUNDS = 2  # PDF: "at most twice" is stated for broadening;
# we apply the same discipline to clarification so a vague answer can't stall a run.
MAX_BROADEN_RETRIES = 2  # PDF: "broaden the search and try again, at most twice"
MAX_FETCH_ROUNDS = 6  # bounds the tool-calling loop regardless of the model's own judgement.
# Note: each broaden round still adds exactly one more fetch_agent call after
# this cap is hit (broaden -> fetch_agent is unconditional), so the true
# worst-case total is MAX_FETCH_ROUNDS + MAX_BROADEN_RETRIES fetch_agent
# calls -- still a hard, finite bound, just not this constant alone.

_tool_node = ToolNode([search_jobs])

# Good-to-have (PLAN.md stretch list, item 4): long-term `Store` memory for
# currency, so the user doesn't have to restate a currency preference on
# every request. This app has no auth/multi-tenant concept anywhere else
# (the Streamlit UI's own docstring states the same single-user scope), so
# one fixed namespace is an honest fit, not a cut corner.
_CURRENCY_NAMESPACE = ("preferences", "default_user")


def _recall_currency() -> str | None:
    item = get_store().get(_CURRENCY_NAMESPACE, "currency")
    return item.value["currency"] if item else None


def _remember_currency(currency: str) -> None:
    get_store().put(_CURRENCY_NAMESPACE, "currency", {"currency": currency})


# ---------------------------------------------------------------------------
# Step 1 -- Intake
# ---------------------------------------------------------------------------


def _intake_prompt(raw_text: str) -> str:
    return (
        "Extract the hiring request details from this text. "
        "Leave a field as null if it isn't stated or clearly implied.\n\n"
        f"Request: {raw_text!r}"
    )


def intake(state: ScoutState) -> dict:
    """Step 1: fill in whatever the caller didn't already supply.

    Currency gets one extra source before falling back to the LLM
    extraction: a remembered preference from an earlier request (D-0xx,
    long-term `Store` memory). This only changes what the "requested
    currency wasn't applied" note (see `resolve_currency`) can say -- there
    is still no live FX conversion -- so recalling a stale preference can't
    produce a wrong number, only a wrong currency label."""
    request = state["request"]
    updates: dict = {}

    currency = request.currency
    if not currency and (remembered := _recall_currency()):
        currency = remembered
        updates["assumptions"] = [
            f"No currency stated this request; used the previously remembered "
            f"preference ({remembered})."
        ]

    if request.role and request.location:
        if currency != request.currency:
            updates["request"] = request.model_copy(update={"currency": currency})
        if currency:
            _remember_currency(currency)
        return updates

    extracted = call_structured(_intake_prompt(request.raw_text), HiringRequest)
    merged = request.model_copy(
        update={
            "role": request.role or extracted.role,
            "location": request.location or extracted.location,
            "seniority": request.seniority or extracted.seniority,
            "work_mode": (
                extracted.work_mode
                if request.work_mode == WorkMode.UNSPECIFIED
                else request.work_mode
            ),
            "currency": currency or extracted.currency,
        }
    )
    updates["request"] = merged
    if merged.currency:
        _remember_currency(merged.currency)
    return updates


# ---------------------------------------------------------------------------
# Step 2 -- Clarify (human-in-the-loop)
# ---------------------------------------------------------------------------


def _clarity_prompt(request: HiringRequest, qa_log: list[QuestionAnswer]) -> str:
    qa_text = "\n".join(f"Q: {qa.question}\nA: {qa.answer}" for qa in qa_log) or "(none yet)"
    return (
        "A customer success manager received this hiring request:\n"
        f"  Role: {request.role}\n"
        f"  Location: {request.location}\n"
        f"  Seniority: {request.seniority}\n"
        f"  Work mode: {request.work_mode.value}\n\n"
        f"Clarifications gathered so far:\n{qa_text}\n\n"
        "Decide if this is clear enough to search real job postings for. "
        "A role like 'Engineer' with no discipline, or a location as broad as "
        "a whole state/region when a city would change the search, is NOT clear. "
        "If unclear, write 1-3 short, specific questions. If clear, leave questions empty."
    )


def check_clarity(state: ScoutState) -> dict:
    """Routing decision 1's LLM call. Runs once on intake and again after
    every clarify round, so a partial answer can resolve the ambiguity."""
    request = state["request"]
    qa_log = state.get("qa_log", [])
    rounds = state.get("clarification_rounds", 0)

    clarity = call_structured(_clarity_prompt(request, qa_log), ClarityCheck)
    updates: dict = {"clarity": clarity}

    if not clarity.is_clear and rounds >= MAX_CLARIFICATION_ROUNDS:
        updates["warnings"] = [
            f"Request still ambiguous after {rounds} clarification round(s); "
            "proceeding with the request as given."
        ]
        updates["assumptions"] = ["Proceeded without full clarification."]

    return updates


def route_clarity(state: ScoutState) -> str:
    """Decision 1: 'Request clear?' Also enforces the clarification cap --
    once used up, we proceed instead of asking forever (PDF edge case:
    'a vague answer to a clarifying question')."""
    clarity = state.get("clarity")
    rounds = state.get("clarification_rounds", 0)
    if clarity and not clarity.is_clear and rounds < MAX_CLARIFICATION_ROUNDS:
        return "clarify"
    return "plan"


def _pair_questions_answers(questions: list[str], answers) -> list[QuestionAnswer]:
    if isinstance(answers, str):
        return [QuestionAnswer(question="; ".join(questions), answer=answers)]
    pairs = []
    answers = answers or []
    for i, question in enumerate(questions):
        answer = answers[i] if i < len(answers) else ""
        pairs.append(QuestionAnswer(question=question, answer=answer))
    return pairs


def clarify(state: ScoutState) -> dict:
    """The one and only `interrupt()` in the graph (PDF minimum bar). Pauses
    the run and hands the questions to the caller; `Command(resume=answers)`
    resumes this node with `answers` as the interrupt's return value."""
    clarity = state["clarity"]
    questions = clarity.questions[:3] or ["Could you clarify your request?"]

    answers = interrupt({"type": "clarify", "questions": questions})

    return {
        "qa_log": _pair_questions_answers(questions, answers),
        "clarification_rounds": state.get("clarification_rounds", 0) + 1,
    }


# ---------------------------------------------------------------------------
# Step 3 -- Plan & gather postings
# ---------------------------------------------------------------------------


def _plan_prompt(request: HiringRequest, qa_log: list[QuestionAnswer]) -> str:
    qa_text = "\n".join(f"Q: {qa.question}\nA: {qa.answer}" for qa in qa_log) or "(none)"
    return (
        "Draft a job-search plan for this hiring request:\n"
        f"  Role: {request.role}\n"
        f"  Location: {request.location}\n"
        f"  Seniority: {request.seniority}\n"
        f"  Work mode: {request.work_mode.value}\n"
        f"Clarifications:\n{qa_text}\n\n"
        "Give 2-4 title variants a recruiter would actually search for, the "
        "correct two-letter Adzuna country code for the location, a concise "
        "location string to search with, and a reasonable target number of "
        "relevant postings to aim for (e.g. 50)."
    )


def plan(state: ScoutState) -> dict:
    """Step 3's search plan. Resets the fetch loop's counters for this run."""
    search_plan = call_structured(_plan_prompt(state["request"], state.get("qa_log", [])), SearchPlan)
    return {"plan": search_plan, "fetch_rounds": 0, "retries": 0}


def _plan_revision_prompt(plan_: SearchPlan, request: HiringRequest, change_request: str) -> str:
    return (
        "A user reviewed this search plan before any real postings are fetched, "
        "and asked for changes:\n"
        f"  Original request: role={request.role!r}, location={request.location!r}\n"
        f"  Current plan: title_variants={plan_.title_variants}, country={plan_.country!r}, "
        f"location_query={plan_.location_query!r}, max_days_old={plan_.max_days_old}, "
        f"target_postings={plan_.target_postings}\n"
        f"  Requested changes: {change_request!r}\n\n"
        "Produce a revised search plan that applies the requested changes, keeping "
        "every other field as close to the original as still makes sense."
    )


def approve_plan(state: ScoutState) -> dict:
    """The second `interrupt()` (D-028): pause once more, after the search
    plan is drafted but before `fetch_agent` makes any real jobs-API call,
    so the caller can approve it or ask for changes. A blank/empty resume
    value approves the plan as-is; any other text is treated as a change
    request and sent through one LLM call to produce a revised plan. That
    call runs only *after* resume (never before the `interrupt()` in this
    node), so it can't be duplicated if LangGraph re-runs this node from the
    top on resume (the same rule D-004 already applies to `clarify`)."""
    plan_ = state["plan"]
    change_request = interrupt(
        {
            "type": "plan_approval",
            "plan": plan_.model_dump(),
            "message": "Approve this search plan, or describe changes (leave blank to approve as-is).",
        }
    )

    if not change_request or not str(change_request).strip():
        return {"assumptions": ["Search plan approved as-is before searching."]}

    revised = call_structured(
        _plan_revision_prompt(plan_, state["request"], str(change_request)), SearchPlan
    )
    return {
        "plan": revised,
        "assumptions": [f"Search plan revised per user request: {str(change_request)!r}."],
    }


FETCH_SYSTEM_PROMPT = (
    "You are gathering real job postings with the search_jobs tool. Call it "
    "with different title variants and pages until you have roughly the "
    "target number of postings, then stop calling tools and reply with a "
    "one-line summary of what you found. Do not describe jobs from memory -- "
    "only report what the tool actually returned."
)


def _plan_summary(plan_: SearchPlan) -> str:
    return (
        f"Search plan: titles={plan_.title_variants}, country={plan_.country!r}, "
        f"where={plan_.location_query!r}, max_days_old={plan_.max_days_old}, "
        f"target_postings={plan_.target_postings}."
    )


def fetch_agent(state: ScoutState) -> dict:
    """The tool-calling node. The model -- not our code -- decides which
    title variants and pages to request (PDF minimum bar: 'the model
    deciding how to use the tools')."""
    existing_messages: list[BaseMessage] = state.get("fetch_messages", [])
    new_messages: list[BaseMessage] = []
    if not existing_messages:
        new_messages.append(SystemMessage(content=FETCH_SYSTEM_PROMPT))
        new_messages.append(HumanMessage(content=_plan_summary(state["plan"])))

    model_with_tools = bind_tools([search_jobs])
    ai_message = model_with_tools.invoke(existing_messages + new_messages)
    new_messages.append(ai_message)

    return {
        "fetch_messages": new_messages,
        "fetch_rounds": state.get("fetch_rounds", 0) + 1,
    }


def route_fetch(state: ScoutState) -> str:
    """Continue the tool-calling loop, or stop and move to the coverage
    check -- whichever comes first between the model finishing and the
    fetch_rounds cap."""
    rounds = state.get("fetch_rounds", 0)
    messages = state.get("fetch_messages", [])
    last_ai = next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)
    has_tool_calls = bool(last_ai and getattr(last_ai, "tool_calls", None))
    if has_tool_calls and rounds < MAX_FETCH_ROUNDS:
        return "run_tools"
    return "assess_coverage"


def run_tools(state: ScoutState) -> dict:
    """Executes whatever tool call(s) the model just made. Pulls the full,
    untruncated postings back out of each ToolMessage's `artifact` (see
    tools.py) and merges them into `state['postings']` -- the model itself
    only ever sees the compact summary.

    PDF edge case "jobs API rate limits, timeouts, errors": the client
    already retries with backoff (adzuna_client.py) and never raises, but a
    search that still fails after retries must be *noted*, not silently
    dropped -- so a failed call's error is logged as a run-note warning here,
    once per distinct error, and the run continues with whatever postings
    (possibly none, from this call) it already has."""
    tool_result = _tool_node.invoke({"messages": state.get("fetch_messages", [])})
    new_tool_messages = tool_result["messages"]

    new_postings: list[Posting] = []
    new_warnings: list[str] = []
    seen_errors: set[str] = set()
    for message in new_tool_messages:
        artifact = getattr(message, "artifact", None)
        if artifact:
            new_postings.extend(Posting.model_validate(p) for p in artifact)
        content = getattr(message, "content", None)
        if isinstance(content, str):
            try:
                parsed = json.loads(content)
            except ValueError:
                parsed = None
            if isinstance(parsed, dict) and not parsed.get("ok", True):
                error = parsed.get("error") or "unknown error"
                if error not in seen_errors:
                    seen_errors.add(error)
                    new_warnings.append(
                        f"A jobs API search failed ({error}); continuing with "
                        "whatever postings were already found."
                    )

    updates: dict = {"fetch_messages": new_tool_messages, "postings": new_postings}
    if new_warnings:
        updates["warnings"] = new_warnings
    return updates


def assess_coverage(state: ScoutState) -> dict:
    """No state change -- dedup already happened via the `postings` reducer
    on every merge. This node exists purely so 'Enough postings?' is its own
    visible step in the graph, mirroring the PDF's reference flow diagram."""
    return {}


def route_coverage(state: ScoutState) -> str:
    """Decision 2: 'Enough postings?' Broaden at most twice (PDF: 'at most
    twice'), then continue with what we have regardless."""
    plan_ = state["plan"]
    postings = state.get("postings", [])
    retries = state.get("retries", 0)
    if len(postings) < plan_.target_postings and retries < MAX_BROADEN_RETRIES:
        return "broaden"
    return "analyse"


def _extra_title_variant(title_variants: list[str]) -> list[str]:
    """A small, explainable broadening heuristic: drop qualifying words from
    the first title variant (e.g. 'Senior Data Analyst' -> 'Analyst')."""
    if not title_variants:
        return []
    words = title_variants[0].split()
    if len(words) > 1 and words[-1] not in title_variants:
        return [words[-1]]
    return []


def broaden(state: ScoutState) -> dict:
    """Widen the search plan and tell the fetch agent to keep going."""
    plan_ = state["plan"]
    retries = state.get("retries", 0) + 1
    extra_variants = _extra_title_variant(plan_.title_variants)
    broadened = plan_.model_copy(
        update={
            "max_days_old": min(plan_.max_days_old * 2, 90),
            "title_variants": plan_.title_variants + extra_variants,
        }
    )
    note = (
        f"Broaden attempt {retries}/{MAX_BROADEN_RETRIES}: only "
        f"{len(state.get('postings', []))} postings found against a target of "
        f"{plan_.target_postings}; widened max_days_old to {broadened.max_days_old}"
        + (f" and added title variant(s) {extra_variants}" if extra_variants else "")
        + "."
    )
    announcement = HumanMessage(
        content=(
            f"Still short of the target. Updated plan: titles={broadened.title_variants}, "
            f"max_days_old={broadened.max_days_old}. Please keep searching."
        )
    )
    return {
        "plan": broadened,
        "retries": retries,
        "warnings": [note],
        "fetch_messages": [announcement],
    }


# ---------------------------------------------------------------------------
# Step 4 & 5 -- Analyse and write the brief (see analysis.py for the logic;
# this node layer only wires state in and out)
# ---------------------------------------------------------------------------


def analyse(state: ScoutState) -> dict:
    """Step 4: the LLM's one per-posting judgement call (relevance + skill
    mentions), batched internally by annotate_postings so a >200-posting
    run stays within the context window."""
    request = state["request"]
    annotations = annotate_postings(
        request.role or request.raw_text, request.location or "", state.get("postings", [])
    )
    return {"batch_results": annotations}


def write_brief(state: ScoutState) -> dict:
    """Step 5: resolve the currency to report in, then hand everything to
    build_brief, which computes demand/compensation/skills in code and
    makes the one LLM call that writes the brief's prose.

    `request.location` (and `.role`) only ever get filled in by `intake()`'s
    one-time extraction from the original raw text -- clarification answers
    update `qa_log` and, through it, the search `plan`, but never flow back
    into `request` itself. Left alone, a request with no location in its
    raw text (e.g. "frontend engineer") still shows "an unspecified
    location" in the final brief even after the user clarified it to
    "Mumbai" and the search genuinely ran against Mumbai postings -- found
    via a real run, not reasoned about in the abstract. `plan_.location_query`
    is always populated (it's a required `SearchPlan` field) and is the
    actual location searched, so it's the right fallback here; the patched
    `request` is also returned so every caller reading `result['request']`
    (the CLI, the Streamlit UI) sees the same resolved location for free."""
    request = state["request"]
    plan_ = state["plan"]
    currency, currency_notes = resolve_currency(plan_.country, request.currency)

    resolved_request = request if request.location else request.model_copy(update={"location": plan_.location_query})

    brief = build_brief(
        role=resolved_request.role or resolved_request.raw_text,
        location=resolved_request.location or "an unspecified location",
        currency=currency,
        postings=state.get("postings", []),
        annotations=state.get("batch_results", []),
        broaden_attempts=state.get("retries", 0),
        questions_asked=state.get("qa_log", []),
        assumptions=[*state.get("assumptions", []), *currency_notes],
        warnings=state.get("warnings", []),
    )
    return {"brief": brief, "request": resolved_request}


# ---------------------------------------------------------------------------
# Graph assembly
# ---------------------------------------------------------------------------


def build_graph() -> StateGraph:
    graph = StateGraph(ScoutState)

    graph.add_node("intake", intake)
    graph.add_node("check_clarity", check_clarity)
    graph.add_node("clarify", clarify)
    graph.add_node("plan", plan)
    graph.add_node("approve_plan", approve_plan)
    graph.add_node("fetch_agent", fetch_agent)
    graph.add_node("run_tools", run_tools)
    graph.add_node("assess_coverage", assess_coverage)
    graph.add_node("broaden", broaden)
    graph.add_node("analyse", analyse)
    graph.add_node("write_brief", write_brief)

    graph.add_edge(START, "intake")
    graph.add_edge("intake", "check_clarity")
    graph.add_conditional_edges(
        "check_clarity", route_clarity, {"clarify": "clarify", "plan": "plan"}
    )
    graph.add_edge("clarify", "check_clarity")
    graph.add_edge("plan", "approve_plan")
    graph.add_edge("approve_plan", "fetch_agent")
    graph.add_conditional_edges(
        "fetch_agent", route_fetch, {"run_tools": "run_tools", "assess_coverage": "assess_coverage"}
    )
    graph.add_edge("run_tools", "fetch_agent")
    graph.add_conditional_edges(
        "assess_coverage", route_coverage, {"broaden": "broaden", "analyse": "analyse"}
    )
    graph.add_edge("broaden", "fetch_agent")
    graph.add_edge("analyse", "write_brief")
    graph.add_edge("write_brief", END)

    return graph


def _own_model_allowlist() -> list[tuple[str, str]]:
    """Every (module, qualname) pair for a class actually defined in
    models.py -- derived from the module itself, not hand-typed, so the
    allowlist can't silently drift out of date as models.py grows."""
    return [
        (models_module.__name__, name)
        for name, obj in vars(models_module).items()
        if isinstance(obj, type) and obj.__module__ == models_module.__name__
    ]


def _default_checkpointer() -> MemorySaver:
    """`MemorySaver` with our own Pydantic/Enum types (HiringRequest,
    ClarityCheck, WorkMode, Posting, ...) explicitly allowlisted for msgpack
    deserialisation. Without this, every resumed run logs a warning that a
    future LangGraph version will turn into a hard error ("Deserializing
    unregistered type ... This will be blocked in a future version"), because
    checkpoints must be resumed across process restarts and LangGraph won't
    silently deserialize arbitrary custom types by default going forward.
    `allowed_msgpack_modules` needs exact (module, qualname) pairs, not a bare
    module prefix -- an earlier version of this allowlist got that wrong and
    was caught by the test suite (DECISIONS.md D-015).
    """
    serde = JsonPlusSerializer(allowed_msgpack_modules=_own_model_allowlist())
    return MemorySaver(serde=serde)


def build_app(checkpointer=None, store=None):
    """Compile the graph with a checkpointer so a paused run can resume on
    the same thread (PDF minimum bar: `MemorySaver` is fine), plus a `Store`
    for long-term memory that outlives any single thread (currently just the
    remembered currency preference, see `intake`). Both default to in-memory
    implementations, so persistence lasts only as long as this process --
    the same scope `_default_checkpointer` already has, and the same one
    `streamlit_app.py` documents for its cached `build_app()` instance."""
    graph = build_graph()
    return graph.compile(
        checkpointer=checkpointer or _default_checkpointer(),
        store=store or InMemoryStore(),
    )
