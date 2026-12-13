# Talent Market Scout Agent — Write-Up

*Architecture, human-in-the-loop, failure modes, and what's next.*

## Architecture

The agent is a LangGraph `StateGraph` over one typed state (`ScoutState`, a `TypedDict`),
with eleven small nodes mirroring the assessment's own six steps:

```
intake → check_clarity ⇄ clarify [interrupt()]
              │ (clear, or clarification cap hit)
              ▼
            plan → approve_plan [interrupt()] → fetch_agent ⇄ run_tools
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

Two `interrupt()` calls exist in the graph, and each is *alone* in its node — no LLM call sits
beside either one. LangGraph re-runs an interrupted node from its start on resume, so keeping
each node single-purpose avoids a duplicate LLM call firing a second time once the user
responds.

Flow: `check_clarity` (an LLM call) decides whether the request is clear and, if not, writes
1–3 targeted questions. `route_clarity` sends unclear requests to `clarify`, which calls
`interrupt()` and pauses the whole run. The caller resumes with `Command(resume=answers)` on
the same `thread_id`; a `MemorySaver` checkpoint (with our own Pydantic/Enum types explicitly
allowlisted for safe deserialization) restores exactly where execution left off, appends the
answers to the Q&A log, and loops back to `check_clarity` to re-evaluate.

This is capped at two rounds. If the request is still ambiguous after that, the agent proceeds
anyway with the request as given, logging an explicit assumption rather than asking forever —
verified in a real run on "Engineer, Texas," which hit this cap live and completed correctly.

Once the request is clear, `plan` drafts a search plan (one LLM call), then `approve_plan`
pauses a second time — showing the drafted plan (title variants, country, date range, target
count) before any real jobs-API call is made. A blank response approves it as-is; free text
describing changes (e.g. "also search Data Scientist roles, widen to 60 days") is sent through
exactly one revision LLM call, made only *after* the interrupt returns so it can't duplicate on
resume, before `fetch_agent` ever runs. This lets the user catch a wrong plan — a bad country
code, a missing title variant — before a real API call is spent on it.

A `Store` (long-term memory, distinct from the `MemorySaver` checkpointer, which is scoped to
one thread) gives the agent memory that outlives a single request: if a request doesn't state a
currency, `intake()` recalls the last one it was given and says so honestly in the brief's
assumptions. This can only ever change a currency *label*, never a number — there's still no
live FX conversion anywhere in the pipeline.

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
- **The Streamlit UI's checkpointer and `Store` are both shared across visitors.** Both are
  in-memory and both live once per server process (`st.cache_resource`), not once per user — fine
  for this single-user local/demo deployment, but a real multi-tenant one needs per-user
  persistence for both, not just the checkpointer; as shipped, one visitor's remembered currency
  preference is visible to the next.
- **The plan-revision step trusts the LLM's rewrite.** A free-text change request to
  `approve_plan` is applied via one LLM call with no code-level check that the revised plan
  actually reflects what was asked — a bad revision would only surface once the fetched postings
  look wrong, not at approval time.
- **Free-tier LLM dependency.** Gemini is primary, NVIDIA NIM is the fallback, with retries —
  but a sustained outage on both would still fail a run rather than degrade gracefully further.

## What's next

A Streamlit UI now exists — it reuses the graph unchanged, drives both `interrupt()`/resume
pauses through forms instead of terminal prompts, and is deployable as-is to Streamlit Community
Cloud (keys read via `os.environ`, compatible with its Secrets feature). In rough priority order
for what's left: parallel batch analysis via LangGraph's `Send` API now that the sequential
version is proven correct; per-user (not per-process) persistence for the checkpointer and
`Store` if this ever became a real multi-tenant deployment; and, if the project continues past
this assessment, a small benchmark comparing the outlook heuristic against actual time-to-hire
data, to see whether the volume/concentration proxy is worth refining or replacing.
