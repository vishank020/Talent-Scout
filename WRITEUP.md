# Talent Market Scout Agent — Write-Up

*Architecture, human-in-the-loop, failure modes, and what's next.*

## Architecture

The agent is a LangGraph `StateGraph` over one typed state (`ScoutState`, a `TypedDict`),
with ten small nodes mirroring the assessment's own six steps:

```
intake → check_clarity ⇄ clarify [interrupt()]
              │ (clear, or clarification cap hit)
              ▼
            plan → fetch_agent ⇄ run_tools
                        │ (model stops calling tools, or fetch-round cap hit)
                        ▼
                  assess_coverage ⇄ broaden
                        │ (enough postings, or broaden cap hit)
                        ▼
                    analyse → write_brief → END
```

Two decisions are conditional edges, named exactly as the spec frames them: `route_clarity`
("Request clear?") and `route_coverage` ("Enough postings?"). A third, `route_fetch`, is our
own addition — it bounds the tool-calling loop so a chatty model can't call the jobs API
forever, independent of the model's own judgement.

State fields carry a clear single purpose each (the request, the Q&A log, the search plan,
deduplicated postings, per-posting annotations, the final brief, and small accumulating lists
for assumptions/warnings), with reducers where a field accumulates across rounds — most
notably `postings`, which deduplicates by posting ID and by a normalised
(title, company, location) key, catching reposts that return under a new ID.

The single governing design rule: **code computes every number; the LLM only ever writes
words.** The LLM touches individual postings exactly once, to judge relevance and extract
mentioned skills (batched, so >200 postings never overflow the context window). Every count,
median salary, skill frequency, and the hiring-outlook *label* are plain code. The LLM writes
the brief's summary, each insight's sentence, and the outlook's one-line reason — and every
insight must cite numbered facts, so its confidence tag and posting count are re-derived in
code afterward, never trusted from the model's own claim. This is what lets every number in
the brief trace back to a real posting, and what makes the whole pipeline explainable node by
node rather than as one opaque prompt.

## Human-in-the-loop

The clarify step is the one place `interrupt()` is called in the entire graph, and it is
*alone* in its node — no LLM call sits beside it. LangGraph re-runs an interrupted node from
its start on resume, so keeping the node single-purpose avoids a duplicate LLM call firing a
second time once the user answers.

Flow: `check_clarity` (an LLM call) decides whether the request is clear and, if not, writes
1–3 targeted questions. `route_clarity` sends unclear requests to `clarify`, which calls
`interrupt()` and pauses the whole run. The caller resumes with `Command(resume=answers)` on
the same `thread_id`; a `MemorySaver` checkpoint (with our own Pydantic/Enum types explicitly
allowlisted for safe deserialization) restores exactly where execution left off, appends the
answers to the Q&A log, and loops back to `check_clarity` to re-evaluate.

This is capped at two rounds. If the request is still ambiguous after that, the agent proceeds
anyway with the request as given, logging an explicit assumption rather than asking forever —
verified in a real run on "Engineer, Texas," which hit this cap live and completed correctly.

## Failure modes (honestly)

- **The hiring outlook is a proxy, not a measurement.** It's decided from posting volume and
  employer concentration — the only signals available from job-ad data — not from any real
  measure of candidate supply. A role with few postings might be genuinely hard to fill, or
  simply one few companies currently need; the two look identical from volume alone.
- **Salary normalisation uses fixed, currency-agnostic thresholds** to tell hourly, monthly,
  and annual figures apart. This is deliberately simple and could misclassify an unusual
  currency's figures; every conversion made is logged, but the thresholds themselves aren't
  tuned per currency.
- **Adzuna's own search is fuzzy.** The cheap title-overlap check used for the "enough
  postings?" routing decision is a rough filter; true relevance is only enforced later by the
  LLM's own per-posting judgement, which means early routing can occasionally broaden (or not
  broaden) based on a noisier signal than the final analysis uses.
- **No parallel batch analysis yet.** Annotation batches run sequentially. Correct and tested
  (including a >200-posting case), but slower than it needs to be for very large result sets.
- **The Streamlit UI's checkpointer is shared across visitors.** A `MemorySaver` held in
  `st.cache_resource` lives once per server process, not once per user, so it's fine for a demo
  deployment but not a substitute for per-user persistence in a real multi-user deployment.
- **Free-tier LLM dependency.** Gemini is primary, NVIDIA NIM is the fallback, with retries —
  but a sustained outage on both would still fail a run rather than degrade gracefully further.

## What's next

A Streamlit UI now exists — it reuses the graph unchanged, drives the same `interrupt()`/resume
pause through a form instead of a terminal prompt, and is deployable as-is to Streamlit Community
Cloud (keys read via `os.environ`, compatible with its Secrets feature). In rough priority order
for what's left: a second pause letting the user approve or edit the search plan before fetching;
parallel batch analysis via LangGraph's `Send` API now that the sequential version is proven
correct; long-term memory (a LangGraph `Store`) for preferences like currency across runs; and,
if the project continues past this assessment, a small benchmark comparing the outlook heuristic
against actual time-to-hire data, to see whether the volume/concentration proxy is worth refining
or replacing.
