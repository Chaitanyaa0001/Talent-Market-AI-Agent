# Talent Market Scout Agent — Project Report

**Status:** core workflow implemented; local tests and Docker checks pass; live NVIDIA structured output, GitHub publication, and the required narrated demo remain outstanding.

## 1. What the project does

Talent Market Scout turns a hiring request such as “Data Analyst, Bangalore” into an evidence-backed job-market brief. It collects public job-posting data from **OpenWebNinja JSearch only**, analyzes the postings, and produces a JSON brief and a readable Markdown brief. It is built with Python, LangGraph, LangChain, Pydantic, FastAPI, and (for the Docker deployment) PostgreSQL and Nginx.

The brief can report the postings actually collected, their recency, hiring employers, disclosed compensation, requested skills, and seniority where available. It includes confidence labels, evidence IDs, assumptions, and warnings. It does **not** measure the entire labour market: JSearch does not return a total matching-job count, and this project has no candidate-supply data.

## 2. Architecture at a glance

```text
CLI or HTTP API
      |
      v
runner.py — assigns a thread ID and invokes/resumes the graph
      |
      v
LangGraph StateGraph (ScoutState)
  intake
    -> assess request
         -> unclear: interrupt and wait for an answer
         -> clear: plan search
              -> optional plan-approval interrupt
              -> fetch JSearch postings
                   -> too few: broaden and retry, at most twice
                   -> enough / retries exhausted: analyze
                        -> Send parallel posting batches
                        -> merge results and calculate metrics in Python
                        -> write validated brief and Markdown
      |
      v
MemorySaver locally, or PostgreSQL checkpointer when DATABASE_URL is set
```

The graph is defined in [graph.py](../scout/graph.py). Its shared, typed state is [state.py](../scout/state.py); its pure routing decisions and parallel-batch dispatch are in [routing.py](../scout/routing.py).

### Main data flow

1. **Input:** The CLI or API receives a role, location, and optional details such as seniority, work mode, currency, or notes.
2. **Intake and clarity:** The intake node normalizes whitespace and details. The assessment node checks required fields and ambiguity. It asks for missing information, and specifically asks which discipline an unqualified “Engineer” means. It uses the model for other clarity decisions, with deterministic handling when the model is unavailable.
3. **Human pause:** If clarification is needed, LangGraph's `interrupt()` pauses the run. The caller receives the questions and the run's thread ID. The CLI accepts answers interactively; the API accepts them at its resume endpoint. `Command(resume=...)` continues the **same thread**, and the answers are saved in the run notes.
4. **Search planning:** The model proposes title variants, location, date window, country, and target posting count. Python sanitizes the plan and caps its values. An optional second interrupt allows a person to approve or edit it before any job search.
5. **Job retrieval:** The fetch node asks the model to call the LangChain `search_jobs` tool. Tool calls are executed in parallel, validated, and returned to the model as tool messages. If the model fails to issue calls, the node creates deterministic JSearch calls instead.
6. **Cleaning and retries:** The JSearch adapter parses `data.jobs`, compacts each posting, and returns cursor information. The fetch node removes duplicates and filters titles for relevance. If there are fewer than the configured minimum, the graph broadens the date range and then the location, with at most two retries. Failed API calls are reported rather than triggering a retry storm.
7. **Analysis:** LangGraph `Send` splits larger collections into parallel batches. The model extracts explicitly stated skills, seniority, and pay-period hints. If extraction fails or omits postings, a local skill lexicon fills the missing items.
8. **Metrics and brief:** Python computes counts, recency, employer totals, skill frequencies, and compensation statistics. The model drafts the narrative through a Pydantic schema; a grounding check rejects numbers not found in the computed metrics. The brief is then rendered as JSON and Markdown.

### How the agent uses models and tools

- **Model calls:** [llm.py](../scout/llm.py) creates NVIDIA ChatNVIDIA clients, tries the configured primary and fallback model, and validates structured results against Pydantic schemas. Tool calling is a separate model operation that binds `search_jobs`.
- **Job search tool:** [jsearch.py](../scout/tools/jsearch.py) calls `https://api.openwebninja.com/jsearch/search-v2` with `X-API-Key` authentication. JSearch returns jobs under `data.jobs`, uses cursors rather than numeric page numbers, returns about 10 postings per page, and charges by page. The adapter includes timeouts, retries for transient errors, concurrency control, a local cache, and an optional local call budget.
- **Important provider constraint:** JSearch does not report the total number of matching jobs in the market. The brief's volume figure is the number of relevant postings collected, not an estimate of every opening.
- **Fallback behavior:** If a model call fails, the workflow may still finish using a deterministic search plan, keyword skill extraction, and rule-based narrative/outlook. That is graceful degradation, not proof that live AI analysis worked.

## 3. Why each major component is used

| Component | Purpose in this project |
|---|---|
| **LangGraph `StateGraph`** | Makes the workflow, loops, pauses, and routing explicit instead of hiding them in one long function. |
| **Typed `ScoutState`** | Carries the request, clarifications, plan, postings, metrics, and output between graph nodes. |
| **`interrupt()` / `Command(resume=...)`** | Pauses for user clarification or optional plan approval, then resumes the saved run on the same thread. |
| **LangChain `@tool`** | Gives the model a defined JSearch search function with a typed input schema. |
| **Pydantic** | Defines the model response and final brief shapes and validates values before they are used. |
| **Python analysis** | Computes numeric statistics deterministically so counts and salary figures do not depend on narrative generation. |
| **LangGraph `Send`** | Fans large posting sets into independent analysis batches that can run concurrently. |
| **FastAPI** | Provides start, status, resume, health, and OpenAPI endpoints without requiring a custom web frontend. |
| **Docker** | Runs the API and its supporting services in a repeatable local environment. |
| **PostgreSQL checkpointer** | Persists graph state, so a paused run survives an API process/container restart and can be resumed. In-memory `MemorySaver` is simpler but is only suitable for a single process and loses state on restart. |
| **Nginx** | Provides one local entry point and reverse-proxies requests to the API; it can distribute requests when the API is scaled. |
| **Disk cache and call budget** | Reuses JSearch responses and optionally limits live requests to help control provider credits. |

The Docker Compose stack maps Nginx to `127.0.0.1:8001`; the API listens on port 8000 inside the Docker network, and PostgreSQL is internal to that network. The API has a health endpoint at `/health` and interactive API documentation at `/docs`. There is no separate browser-based product UI.

## 4. File and folder guide

### Project root

| Path | What it is for |
|---|---|
| [README.md](../README.md) | Setup, workflow overview, run commands, limitations, and API instructions. |
| [cli.py](../cli.py) | Interactive command-line entry point; asks/resumes clarification and can save run artifacts. |
| [requirements.txt](../requirements.txt) | Runtime Python dependencies. Versions currently use lower bounds rather than a fully locked dependency set. |
| [requirements-dev.txt](../requirements-dev.txt) | Adds development/test dependencies to runtime dependencies. |
| [pytest.ini](../pytest.ini) | Configures pytest's test directory and Python import path. |
| [.env.example](../.env.example) | Safe template for NVIDIA/JSearch credentials and optional settings; it contains blank credential values. |
| `.env` | Local credentials and overrides. It must remain private and uncommitted. |
| [.gitignore](../.gitignore) | Excludes `.env`, caches, virtual environments, generated Python files, and assessment PDFs. |
| [.dockerignore](../.dockerignore) | Keeps local secrets, tests, samples, docs, and caches out of the application image build context. |
| [Dockerfile](../Dockerfile) | Builds the Python API image and defines its health check and Uvicorn command. |
| [docker-compose.yml](../docker-compose.yml) | Starts the API, Postgres, and Nginx together; configures Postgres as the graph checkpointer. |
| [nginx.conf](../nginx.conf) | Routes incoming HTTP requests to the API service and allows longer agent requests. |

### `scout/` — graph, model, and domain code

| Path | What it is for |
|---|---|
| [scout/config.py](../scout/config.py) | Loads settings, supported countries/currencies, model names, retry limits, batch size, confidence thresholds, and database URL. |
| [scout/state.py](../scout/state.py) | Typed state fields used by graph nodes, plus batch payload shape. |
| [scout/graph.py](../scout/graph.py) | Creates the StateGraph, connects nodes and conditional routes, and compiles it with a checkpointer. |
| [scout/routing.py](../scout/routing.py) | Chooses clarification vs planning, broaden vs analysis, and creates parallel analysis tasks. |
| [scout/runner.py](../scout/runner.py) | Shared CLI/API service for starting, resuming, and checking runs by thread ID. |
| [scout/persistence.py](../scout/persistence.py) | Chooses in-memory persistence or the Postgres checkpointer based on `DATABASE_URL`. |
| [scout/llm.py](../scout/llm.py) | NVIDIA client setup, primary/fallback selection, structured calls, JSON parsing, and tool calls. The live structured-output compatibility problem is here. |
| [scout/prompts.py](../scout/prompts.py) | System prompts for clarity assessment, search planning, retrieval, extraction, and narrative writing. |
| [scout/schemas.py](../scout/schemas.py) | Pydantic schemas for model responses and the final brief, insights, recommendations, and run notes. |
| [scout/geo.py](../scout/geo.py) | Deterministic location-to-country hints and country/currency lookup. |
| [scout/output.py](../scout/output.py) | Saves JSON, Markdown, question log, and evidence postings for a CLI run. |
| [scout/render.py](../scout/render.py) | Renders a validated brief as readable Markdown. |
| `scout/__init__.py` | Marks `scout` as a Python package. |

### `scout/nodes/` — one function per workflow step

| Path | What it does |
|---|---|
| [intake.py](../scout/nodes/intake.py) | Cleans the original request and initializes run counters. |
| [assess.py](../scout/nodes/assess.py) | Detects missing/ambiguous input, invokes the clarity model, and has deterministic fallbacks. |
| [clarify.py](../scout/nodes/clarify.py) | Performs the user interrupt and pairs responses with the questions. |
| [plan.py](../scout/nodes/plan.py) | Generates or falls back to a search plan and sanitizes it. |
| [plan_approval.py](../scout/nodes/plan_approval.py) | Optional second interrupt for approving/editing the plan. |
| [fetch.py](../scout/nodes/fetch.py) | Runs model-selected JSearch tool calls, falls back deterministically, filters/deduplicates results, and records the fetch log. |
| [broaden.py](../scout/nodes/broaden.py) | Widens the search on a low-result run, up to the configured retry limit. |
| [analyse.py](../scout/nodes/analyse.py) | Extracts posting facts in batches, fills missing extractions with the lexicon, and merges calculated metrics. |
| [brief.py](../scout/nodes/brief.py) | Builds insights and recommendations, checks narrative numbers, chooses fallbacks, and creates the final brief. |
| `scout/nodes/__init__.py` | Re-exports node functions for graph construction. |

### `scout/analysis/` — deterministic posting and metric logic

| Path | What it does |
|---|---|
| [postings.py](../scout/analysis/postings.py) | Cleans JSearch records, deduplicates postings, checks title relevance, and calculates posting age. |
| [metrics.py](../scout/analysis/metrics.py) | Computes demand, recency, employers, compensation, skill, seniority, and evidence metrics. |
| [salary.py](../scout/analysis/salary.py) | Normalizes pay periods to annual values, rejects implausible values, and flags inferred periods. It does not convert currencies. |
| [skills.py](../scout/analysis/skills.py) | Merges aliases such as “Postgres”/“PostgreSQL”, counts each skill once per posting, and provides a fallback lexicon. |
| [stats.py](../scout/analysis/stats.py) | Calculates median, quartiles, min/max, and shares. |
| [insights.py](../scout/analysis/insights.py) | Applies confidence thresholds and creates insight/recommendation text and rule-based outlook. |
| [grounding.py](../scout/analysis/grounding.py) | Heuristically checks whether numbers in model-written narrative appear in computed metrics. |
| `scout/analysis/__init__.py` | Marks the analysis package. |

### `scout/tools/`, `api/`, tests, and deliverables

| Path | What it is for |
|---|---|
| [scout/tools/jsearch.py](../scout/tools/jsearch.py) | The only jobs-provider adapter: OpenWebNinja JSearch tool, parsing, retries, cache, and local usage counter. |
| [scout/tools/__init__.py](../scout/tools/__init__.py) | Exposes the JSearch tool to the graph. |
| [api/main.py](../api/main.py) | FastAPI routes: `POST /runs`, `GET /runs/{thread_id}`, `POST /runs/{thread_id}/resume`, and `GET /health`. |
| [tests/conftest.py](../tests/conftest.py) | Shared fake model, fake JSearch payloads, and pytest fixtures. |
| [tests/test_graph.py](../tests/test_graph.py) | End-to-end workflow tests: clarify/resume, retries, batching, fallbacks, and brief quality checks. |
| [tests/test_jsearch.py](../tests/test_jsearch.py) | JSearch endpoint shape, cursor, date mapping, error handling, budget, and salary mapping tests. |
| [tests/test_tool_and_api.py](../tests/test_tool_and_api.py) | Tool retries/cache/budget and API lifecycle tests. |
| [tests/test_cli.py](../tests/test_cli.py) | CLI pause/resume and saved output test. |
| [tests/test_units.py](../tests/test_units.py) | Unit tests for salary, skills, stats, dedupe, relevance, confidence, routing, and grounding. |
| [docs/writeup.md](writeup.md) | Assessment-oriented architecture, human-in-the-loop, limitations, and next-step write-up. |
| [samples/01_clear_data_analyst_bangalore/](../samples/01_clear_data_analyst_bangalore/) | Clear-request example with brief JSON/Markdown, question log, and evidence postings. |
| [samples/02_ambiguous_engineer_texas/](../samples/02_ambiguous_engineer_texas/) | Clarification/resume example with the same four output artifacts. |

`__pycache__`, `.cache`, and `.pytest_cache` are generated local data, not source deliverables. Do not commit credentials, private assessment material, or cache contents.

## 5. What is working and what is not

### Verified

- The offline suite has **50 passing tests**. Tests use fake model behavior and mocked JSearch responses, so they do not prove live NVIDIA compatibility or consume live job-search credits.
- Python source compilation passed after the JSearch-only cleanup.
- The local Docker Compose stack was rebuilt. The API health check is healthy; `/health` returned OK and `/openapi.json` returned HTTP 200. Postgres was healthy.
- Earlier local testing verified a paused clarification could be resumed after restarting the API container, using Postgres-backed checkpoint state.
- A previous live JSearch check returned postings. Do not treat that historical check as a fresh end-to-end validation of the current model configuration.

### Still outstanding / limitations

1. **NVIDIA structured output needs a live recheck.** The previous implementation encountered unsupported `guided_json` requests and invalid JSON. The code now tries NVIDIA's native Pydantic structured-output adapter first and disables thinking for Nemotron 3.5 structured calls; the exact configured model still needs a live smoke test before relying on model-written extraction or narrative. The app retains deterministic fallbacks in [scout/llm.py](../scout/llm.py).
2. **JSearch volume is bounded and costs credits.** Each page is about 10 postings; use a small page limit during smoke tests. The API does not expose a total matching count.
3. **Optional scope not delivered:** there is no dedicated web UI, public deployment, tested multi-replica run, or long-term preference memory. These are not required for the minimum assessment.

## 6. Joveo assessment readiness

The core technical requirements are substantially represented: explicit LangGraph state/nodes/routes, same-thread human pause/resume, a checkpointer, a LangChain job-search tool, Pydantic models, batched analysis, bounded broadening retries, confidence tags, and graceful failure handling. The two example runs and a technical write-up are present.


## 7. Recommended final sequence

1. Rotate any API credential that was exposed during development; update the local `.env` without putting values in this report or Git.
2. Run a small NVIDIA-only compatibility probe with the exact configured model and a minimal schema. Determine which output format that model/endpoint accepts; then update and retest the structured-call path. Test tool calling separately.
3. Run a low-credit JSearch smoke test, then regenerate the clear and ambiguous sample runs and check the JSON, Markdown, answers, and evidence files agree.
4. Run `pytest -q` and `docker compose up --build`; confirm API health and the pause/resume flow.
5. Record the 2–3 minute demo only after the live run is predictable. Explain the graph, one clear run, the ambiguous pause/resume, evidence-backed output, and known limitations.
6. Initialize/publish the GitHub repository after verifying `.env`, caches, and the assessment PDF are excluded.

Useful local commands:

```bash
pytest -q
python cli.py --role "Data Analyst" --location "Bangalore" --save samples/01_clear_data_analyst_bangalore
python cli.py --role "Engineer" --location "Texas" --save samples/02_ambiguous_engineer_texas
docker compose up --build
```
