# Talent Market Scout Agent

A human-in-the-loop AI agent, built with LangGraph and LangChain, that turns a hiring
request into an evidence-backed talent market brief: how many jobs are open, what they
pay, which skills employers want, and how hard the role will be to hire.

> Status: Wave 1 (skeleton) complete. See `TRACKER.md` in the parent folder for progress.
> The market-analysis step (`talent_scout/analysis.py`) is currently a Wave-1 stub that
> proves the graph runs end to end with real numbers; full skill/salary/outlook analysis
> lands in Wave 2.

## What it does

Give it a hiring request like `"Data Analyst, Bangalore"` and it will:

1. Parse the request into a typed `HiringRequest`.
2. **Pause and ask you 1-3 questions** if the request is ambiguous (e.g. `"Engineer, Texas"`),
   then resume with your answers.
3. Plan a job search (title variants, location, date range, target count).
4. Call the [Adzuna](https://developer.adzuna.com/) jobs API as a LangChain tool -- the
   model itself decides which titles and pages to search -- and dedupe the results.
5. If too few relevant postings come back, broaden the search and try again (at most twice).
6. Analyse demand, compensation and skills across the postings found.
7. Produce a structured market brief (Pydantic models, serialisable to JSON and Markdown)
   with a summary, confidence-tagged insights, recommendations, a hiring outlook, and run notes.

See the graph diagram and design rationale in `talent_scout/graph.py`'s module docstring,
and the plain-language walkthrough in `../EXPLAINER.md`.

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
and resumes the same run. At the end it prints the final market brief as JSON.

## Running the tests

```bash
pytest -q
```

All 35 tests run fully offline: the LLM calls and the Adzuna API are both faked, so no
API key or network access is required to verify the graph's routing, the pause/resume
cycle, dedupe logic, and the analysis stub's thresholds.

## Project layout

```
talent_scout/
  models.py        Pydantic models for every typed object (request, plan, brief, ...)
  state.py         The graph's TypedDict state and its reducers (postings dedupe, etc.)
  adzuna_client.py Low-level Adzuna HTTP client (retries, graceful failure)
  tools.py         search_jobs -- the Adzuna client exposed as a LangChain @tool
  llm.py           Gemini primary + NVIDIA NIM fallback model access
  structured.py     call_structured() -- the seam nodes use for structured LLM calls
  analysis.py      Market analysis (Wave 1: a stub; Wave 2: full skill/salary logic)
  graph.py         The StateGraph itself: nodes, conditional edges, the interrupt() pause
  cli.py           A minimal CLI runner that handles the pause via stdin
tests/             Fully offline unit + end-to-end tests
samples/           Two sample runs (added in Wave 3): one clear, one ambiguous
```

## Known limitations (Wave 1)

- **Analysis is a stub.** `analysis.py` currently computes only posting counts and a
  disclosed-salary count -- no LLM relevance labelling, no skill extraction, no salary
  normalisation yet. The graph's shape and every node around it are final; this module's
  internals are replaced in Wave 2.
- **No batching for >200 postings yet** -- the analysis stub doesn't need it, but the real
  Wave 2 analysis will add it.
- **No deployed UI.** The CLI is the only interface so far; a Streamlit pause UI is a
  Wave 4 stretch goal.
## Verified against real keys

Two full live runs have been exercised end to end against real Gemini, real NVIDIA NIM
(`nvidia/nemotron-3.5-lightning-30b-a3b`), and the real Adzuna API:

- `"Data Analyst, Bangalore"` -- paused to ask about seniority and work mode, resumed
  correctly, planned 4 title variants, fetched 68 real deduped postings.
- `"Engineer, Texas"` -- triggered *two* clarification rounds (correctly hit the
  `MAX_CLARIFICATION_ROUNDS` cap and proceeded anyway), fetched 186 real deduped postings.

The configured NIM fallback is confirmed to work for plain chat, tool calling, *and*
structured output with this model -- unlike an earlier candidate model that worked for
chat/tools but not structured output. See DECISIONS.md D-014 and D-016 for the full
investigation (including three other NIM models that turned out to be retired).

This process also caught and fixed a real bug: LangGraph's checkpoint serializer was
silently blocking our custom Pydantic/Enum types on resume (D-015) -- now fixed and
covered by a regression test.

## Rules followed

No off-the-shelf labour-market or salary product is used as the core of this solution --
the search planning, dedupe, analysis and brief-writing logic are all built here. API costs
are the author's own responsibility. This repository does not include the assessment
document itself.
