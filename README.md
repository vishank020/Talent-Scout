# Talent Market Scout Agent

A human-in-the-loop AI agent, built with LangGraph and LangChain, that turns a hiring
request into an evidence-backed talent market brief: how many jobs are open, what they
pay, which skills employers want, and how hard the role will be to hire.

> Status: Waves 1-3 complete (graph skeleton, HITL pause, full analysis & brief,
> edge cases, samples, write-up). See `TRACKER.md` in the parent folder for
> progress, `DECISIONS.md` for the reasoning behind every non-obvious choice,
> and `WRITEUP.md` for the 1-page architecture / HITL / failure-modes summary.

## What it does

Give it a hiring request like `"Data Analyst, Bangalore"` and it will:

1. Parse the request into a typed `HiringRequest`.
2. **Pause and ask you 1-3 questions** if the request is ambiguous (e.g. `"Engineer, Texas"`),
   then resume with your answers. Capped at 2 rounds -- a vague answer can't stall the run forever.
3. Plan a job search (title variants, location, date range, target count).
4. Call the [Adzuna](https://developer.adzuna.com/) jobs API as a LangChain tool -- the
   model itself decides which titles and pages to search -- and dedupe the results.
5. If too few relevant postings come back, broaden the search and try again (at most twice).
6. Analyse demand, compensation and skills across the postings found -- an LLM call labels
   relevance and extracts mentioned skills per posting (batched so >200 postings stay within
   the context window), then everything numeric (counts, median salary, skill frequency,
   the hiring-outlook label) is computed in code, never by the LLM.
7. Produce a structured market brief (Pydantic models, serialisable to JSON and Markdown)
   with a summary, confidence-tagged insights, recommendations, a hiring outlook, and run notes.

See the graph diagram and design rationale in `talent_scout/graph.py`'s module docstring,
the analysis logic in `talent_scout/analysis.py`'s module docstring, and the plain-language
walkthrough in `../EXPLAINER.md`.

## Setup

Requires Python 3.11+.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt

cp .env.example .env
# then fill in .env with your own keys (see below)
```

### Keys needed

| Variable | Required | Where to get it |
|---|---|---|
| `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` | Yes | Free at https://developer.adzuna.com/ |
| `GOOGLE_API_KEY` | Yes | Free at https://aistudio.google.com/app/apikey (Gemini, primary model) |
| `NVIDIA_API_KEY` | No | Free at https://build.nvidia.com/ (NIM, fallback model only) |

Without `NVIDIA_API_KEY`, the agent simply runs on Gemini alone with no fallback.

## How to run

```bash
python -m talent_scout.cli "Data Analyst, Bangalore"
python -m talent_scout.cli "Engineer, Texas"   # triggers the clarifying pause
```

The CLI prints any clarifying questions to the terminal, reads your answers with `input()`,
and resumes the same run. It then pauses a second time to show you the drafted search plan --
press Enter to approve it as-is, or describe changes (e.g. "also search for Data Scientist
roles, widen to 60 days") and one LLM call revises the plan before any jobs are actually
fetched. At the end it prints the final market brief as both Markdown and JSON.

### Streamlit UI (Wave 4 stretch)

```bash
streamlit run talent_scout/streamlit_app.py
```

Same graph as the CLI (`graph.py`'s nodes and routing are untouched by this file) -- just a
browser-based way to handle both pauses: type a request, answer any clarifying questions in a
form, review the drafted search plan (shown as JSON) and approve it or describe changes, then
see the rendered Markdown brief with the raw JSON in an expander. Known limitation:
`build_app()` is cached once per server process (`st.cache_resource`), so its in-memory
checkpoint store is shared across every visitor -- fine for this single-user local demo
(each browser session still gets its own `thread_id`), not a multi-tenant design.

### Plan approval (Wave 4 stretch)

A second `interrupt()` (D-028), after the search plan is drafted but before `fetch_agent`
makes any real Adzuna call: the graph pauses, shows the plan (title variants, country,
location, date range, target postings), and waits for approval or a change request. Built on
the same rule as the Step-2 clarify pause (D-004): no LLM call happens before the
`interrupt()` in the node that holds it, so a revision -- which only runs if you actually ask
for changes -- can't be duplicated by LangGraph re-running the node on resume.

### Currency memory (Wave 4 stretch)

`build_app()` also compiles with a LangGraph `Store` (long-term memory, as opposed to the
`MemorySaver` checkpointer, which is scoped to one thread). If a request doesn't state a
currency, `intake()` recalls the last one it was given -- across separate requests, not just
across a pause/resume on the same thread -- and says so honestly in the brief's assumptions.
This never affects a salary *number*: there's still no live FX conversion (see "Known
limitations" below), only the currency label on the "requested currency wasn't applied" note.

## Running the tests

```bash
pytest -q
```

All 79 tests run fully offline: every LLM call and the Adzuna API are faked, so no API key
or network access is required to verify the graph's routing, the pause/resume cycle, dedupe
logic, salary normalisation, skill merging, confidence/outlook thresholds, batching (including
a >200-posting case), Markdown rendering, and -- in `tests/test_edge_cases.py` -- all five of
the PDF's named edge cases exercised through the full compiled graph: >200 postings, a niche
role that broadens twice, a persistently failing jobs-API search, a vague request *and* a
vague answer (clarify loop capped at 2 rounds), and messy salary data in one run.

## Project layout

```
talent_scout/
  models.py        Pydantic models for every typed object (request, plan, facts, brief, ...)
  state.py         The graph's TypedDict state and its reducers (postings dedupe, etc.)
  adzuna_client.py Low-level Adzuna HTTP client (retries, graceful failure)
  tools.py         search_jobs -- the Adzuna client exposed as a LangChain @tool
  llm.py           Gemini primary + NVIDIA NIM fallback model access
  structured.py    call_structured() -- the seam nodes use for structured LLM calls, with retry
  analysis.py      Demand/compensation/skills analysis, confidence tags, hiring outlook,
                    and the one LLM call that writes the brief's prose
  rendering.py     Markdown rendering of a MarketBrief (JSON comes free from Pydantic)
  graph.py         The StateGraph itself: nodes, conditional edges, both interrupt() pauses
  cli.py           A minimal CLI runner that handles both pauses via stdin
  streamlit_app.py Wave 4: a minimal Streamlit UI for both pauses, same graph as the CLI
tests/             Fully offline unit + end-to-end tests (incl. test_edge_cases.py, test_streamlit_app.py)
samples/           Two real, live-run samples (JSON + Markdown + questions asked):
                     clear_data_analyst_bangalore/, ambiguous_engineer_texas/
```

## Design choices worth knowing about

- **Code computes every number; the LLM only ever writes words.** Relevance and skill
  mentions per posting are the one place the LLM touches raw postings; counts, salary
  statistics, skill frequency, confidence tags and the hiring-outlook *label* are all plain
  code. The LLM writes the brief's summary, each insight's sentence, and the outlook's
  one-line reason -- and every insight must cite numbered facts, so its confidence and
  posting count are re-derived in code, never trusted from the LLM's own claim.
- **Salary normalisation, not currency conversion.** Each search is scoped to one country, so
  salary figures are already in one native currency by construction. Values that look hourly
  or monthly are annualised with a stated, logged assumption (not silently); values that look
  like data errors are dropped and counted. No FX rate is ever invented -- if the user asks for
  a different currency than the search country's native one, that's stated honestly instead.
- **Zero relevant postings skips the brief-writing LLM call entirely**, in favour of a
  deterministic "no data" brief -- safer than risking an LLM inventing plausible-sounding
  detail about a market it has no evidence for.
- **The hiring outlook is a posting-volume/employer-concentration proxy, not a direct
  measurement of hiring difficulty** -- we only have job-ad data, not candidate-pool data.
  Stated as an honest limitation, not hidden.
- **Every rendered brief ends with a "Jobs by Adzuna" attribution** (D-022) -- Adzuna's
  terms of service require this wherever results derived from their data are shown, and
  this repo is public.
- **A jobs-API search that fails even after retries is logged, not just swallowed.** The
  Adzuna client already retries with backoff and never raises; `run_tools` additionally
  turns a still-failing search into a `RunNotes` warning (D-021), so "retry, continue with
  partial data, and note it" -- the PDF's own wording for this edge case -- holds for real,
  not just as a model's own free-text aside.

Full reasoning for each of these (and more) is in `../DECISIONS.md`.

## Verified against real keys

Two full live runs have been exercised end to end against real Gemini, real NVIDIA NIM
(`nvidia/nemotron-3.5-lightning-30b-a3b`), and the real Adzuna API -- covering both Wave 1
(the graph/pause mechanics) and Wave 2 (the full analysis and brief):

- `"Data Analyst, Bangalore"` -- paused to ask about seniority and work mode, resumed
  correctly, planned 4 title variants, fetched 68 real deduped postings (an earlier run);
  a later run exercised the full Wave 2 analysis end to end: 96 postings fetched, one
  broaden attempt, 49 relevant postings after annotation, real extracted skills (Artificial
  Intelligence, SQL, Power BI, Data Science, ...), a real salary band (₹1.1M-1.6M/year
  median ₹1.45M, 10% of postings disclosing pay), and a Favourable outlook -- rendered to
  valid, UTF-8-correct Markdown.
- `"Engineer, Texas"` -- triggered *two* clarification rounds (correctly hit the
  `MAX_CLARIFICATION_ROUNDS` cap and proceeded anyway), fetched 186 real deduped postings.

The configured NIM fallback is confirmed to work for plain chat, tool calling, *and*
structured output with this model -- unlike an earlier candidate model that worked for
chat/tools but not structured output. See DECISIONS.md D-014 and D-016 for the full
investigation (including three other NIM models that turned out to be retired).

This process also caught and fixed a real bug: LangGraph's checkpoint serializer was
silently blocking our custom Pydantic/Enum types on resume (D-015) -- now fixed and
covered by a regression test.

The two samples required for submission (`samples/clear_data_analyst_bangalore/`,
`samples/ambiguous_engineer_texas/`) are themselves real, live runs against Adzuna and
Gemini -- not canned data -- each with `brief.json`, `brief.md`, and `questions_asked.md`.
Notably, `"Data Analyst, Bangalore"` still paused once to ask about seniority and work
mode even though role and location were already clear: a reminder that "clear" (per the
PDF's Step 2) means the *role and location* are unambiguous, not that every optional
detail is filled in -- the agent still asks about those when it judges they'd change the
search, exactly as designed.

## Known limitations

- **No deployed UI.** The CLI is the only interface so far; a Streamlit pause UI is a
  Wave 4 stretch goal.
- **No parallel batch analysis yet.** Annotation batches run sequentially -- correct and
  tested (including a >200-posting case), but the `Send`-based parallelism good-to-have
  isn't built yet.
- **The hiring outlook is a posting-volume/employer-concentration proxy, not a direct
  measurement of hiring difficulty.** We only have job-ad data, not candidate-pool data.
- **A sustained outage of both Gemini and NVIDIA NIM would still fail a run** rather than
  degrade further; there is no third fallback.

See `../WRITEUP.md` for the fuller, honest discussion of these and other failure modes.

## Rules followed

No off-the-shelf labour-market or salary product is used as the core of this solution --
the search planning, dedupe, analysis and brief-writing logic are all built here. API costs
are the author's own responsibility. This repository does not include the assessment
document itself.
