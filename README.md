# Talent Market Scout Agent

A human-in-the-loop AI agent built with **LangGraph + LangChain** that turns a hiring request
(e.g. "Data Analyst, Bangalore") into an evidence-backed market brief: how many jobs are open, what
they pay, which skills employers want, and how hard the role is to hire. LLM: **NVIDIA NIM**
(`langchain-nvidia-ai-endpoints`). Jobs data: **OpenWebNinja JSearch**.

## How it works

```
START -> intake -> assess_request --(unclear)--> clarify [interrupt()] --+
                        |  ^------------------- re-check with answers ---+
                        | (clear)
                        v
                   plan_search --(optional)--> plan_approval [interrupt()]
                        v                               |
                  fetch_postings <----------------------+
                        |   too few & retries < 2 --> broaden_search --> fetch_postings
                        v   enough, or retries used up
                dispatch_analysis --Send x N--> analyse_batch --> merge_analysis --> write_brief --> END
```

| Spec requirement | Where |
|---|---|
| Typed `StateGraph` state | `scout/state.py` (every field commented), `scout/graph.py` |
| Pause with `interrupt()`, resume with `Command(resume=...)` | `scout/nodes/clarify.py`, `scout/runner.py` |
| Checkpointer, resume on same thread | `scout/persistence.py` (`MemorySaver`, or Postgres via `DATABASE_URL`) |
| Two conditional routing decisions | `scout/routing.py`: `route_after_assess`, `route_after_fetch` |
| Jobs API as a `@tool` bound to the model | `scout/tools/jsearch.py`, `scout/nodes/fetch.py` |
| Structured output via Pydantic | `scout/schemas.py`, `scout/llm.py` (`structured_call`) |
| Batching for >200 postings | `scout/routing.py::fan_out_batches` (LangGraph `Send`, parallel) |
| Second pause: approve/edit plan | `scout/nodes/plan_approval.py` (`--approve-plan`) |
| Retry / fallback on malformed LLM output | `scout/llm.py`: retries, fallback model, JSON-mode fallback |
| Traceable narrative | `scout/analysis/grounding.py`: numbers in the LLM summary must match the computed metrics, else one retry, else a rule-based summary |

**Design principle: the LLM reads and writes; Python counts.** The LLM extracts skills and seniority
per posting and writes the narrative. Every number (counts, median, middle 50%, % disclosing pay,
skill frequencies) is computed in plain Python (`scout/analysis/`), so each figure traces to real
postings. Each insight lists sample `evidence_ids`, and a run can save the exact postings used.

**Confidence tags** (`scout/analysis/insights.py`): High = 30+ postings, Medium = 10-29, Low = under 10.
Pay insights drop one level when fewer than 20% of postings disclose pay (selection bias).

**Pay handling:** provider-estimated salaries are excluded (they are estimates, not disclosed pay).
Pay is annualised in the market's currency; hourly/monthly figures are inferred from magnitude
(or an explicit text hint) and disclosed in the run notes. No FX conversion is done.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env     # fill NVIDIA_API_KEY and JSEARCH_API_KEY
```

## Run

```bash
# clear request, goes straight through
python cli.py --role "Data Analyst" --location "Bangalore" --save samples/01_clear_data_analyst_bangalore
# ambiguous request, triggers the clarifying pause
python cli.py --role "Engineer" --location "Texas" --save samples/02_ambiguous_engineer_texas
# optional second pause: approve or edit the search plan
python cli.py --role "Data Analyst" --location "Bangalore" --approve-plan
```

`--save` writes `brief.json`, `brief.md`, `questions.md` and `evidence_postings.json`.

### HTTP API (Docker)

```bash
docker compose up --build                       # API + Postgres checkpointer + nginx on 127.0.0.1:8001
docker compose up --build --scale api=3         # three stateless API replicas behind nginx
```

```bash
curl -X POST localhost:8001/runs -H 'content-type: application/json' \
     -d '{"role":"Engineer","location":"Texas"}'
# -> {"status":"needs_input","interrupt":{"questions":[...]},"thread_id":"..."}
curl -X POST localhost:8001/runs/<thread_id>/resume -H 'content-type: application/json' \
     -d '{"value":["Software engineer","Austin"]}'
```

Interactive docs: `http://127.0.0.1:8001/docs`.

## JSearch data source

The graph always uses the OpenWebNinja JSearch `search_jobs` tool (`scout/tools/jsearch.py`).
It calls `https://api.openwebninja.com/jsearch/search-v2` with `X-API-Key` authentication.
`JSEARCH_BASE_URL` and `JSEARCH_PATH` can override the endpoint. Search-v2 returns postings under `data.jobs` and uses cursor pagination;
`num_pages` requests multiple pages in one call. It returns about 10 postings per page and costs one credit per page.
It gives an explicit pay period and currency, which the analysis uses directly (and excludes any posting quoted in a
different currency than the market's). The provider does not report candidate supply.

## Free-quota mode

Responses are cached on disk, so repeating a request costs nothing. Set `JSEARCH_CALL_BUDGET`,
`MAX_TITLE_VARIANTS` and `MAX_PAGES_PER_QUERY` (see `.env.example`) to cap usage; the local
counter is `scout.tools.jsearch.calls_used()` and the provider dashboard is the authority.

## Scalability notes

- **Stateless API + durable checkpointer:** with `DATABASE_URL` set, paused runs live in Postgres, so any replica can resume any thread. (`MemorySaver` cannot do this.)
- **Parallel analysis:** postings are split into batches of `BATCH_SIZE`; LangGraph `Send` runs them concurrently, capped by `MAX_CONCURRENCY`.
- **API protection:** provider calls use timeouts, retries with jittered backoff on 429/5xx, a concurrency cap and a TTL cache.
- **Graceful degradation:** if the LLM or API fails, the run still returns a valid brief that says what was unavailable.

## Tests

```bash
pytest -q      # 53 tests, fully offline; fake LLM and API responses, no keys or request credits needed
```

## Known limitations

- Hiring outlook is inferred from **posting data only**; there is no candidate-supply data, and the brief says so.
- JSearch may omit or duplicate listings (fingerprint dedupe catches only near-identical reposts).
- The relevance filter is title-based; a role with unusual titles can be under-counted.
- Pay-period inference from magnitude is a heuristic and can be wrong for unusual salary scales.
- Country is mapped to one supported market per run; there is no currency conversion.
- The grounding check is heuristic: it catches invented numbers, not every misleading phrasing.
- Small LLMs can still omit or mislabel skills; omitted postings fall back to a keyword lexicon.
- A live CLI run completed with 56 relevant postings from 117 raw results, but 15 postings used keyword-based
  skill extraction because LLM extraction was incomplete. The brief is usable with that fallback disclosed; do
  not claim every posting was fully analyzed by the LLM. Structured calls use NVIDIA's native Pydantic adapter,
  and Nemotron 3.5 requests disable thinking to reserve output tokens for JSON.
- `MemorySaver` (default) loses paused runs on restart.
