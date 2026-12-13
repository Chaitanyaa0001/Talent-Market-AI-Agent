# Talent Market Scout Agent: technical write-up

## Architecture
The agent is a LangGraph `StateGraph` with a typed `ScoutState`. Nodes handle intake, request
assessment, clarification, search planning, fetching, analysis, and brief generation; conditional
edges route on request clarity and whether the posting threshold was met. Sparse searches broaden
and retry at most twice. The optional plan-approval interrupt lets a user edit the query before any
job API request is made.

The only jobs API is exposed as a LangChain `search_jobs` tool. It uses OpenWebNinja's
`/jsearch/search-v2` endpoint: its response has jobs under `data.jobs`, and pagination uses
`num_pages` and a cursor rather than numeric page numbers. Postings are deduplicated and filtered
for title relevance. Analysis uses LangGraph `Send` to split large result sets into batches.

My main design choice is **the LLM extracts and explains; Python calculates**. The model extracts
skills and seniority from each posting and drafts the narrative. Python calculates counts, recency,
salary statistics, and canonicalized skill frequencies. The brief includes confidence labels and
sample evidence IDs so its numeric claims can be checked against the postings.

## Human-in-the-loop
An ambiguous request such as “Engineer, Texas” pauses with a targeted question. The graph calls
`interrupt()` and saves its state under a thread ID; the caller resumes that same thread using
`Command(resume=answers)`. Clarification rounds are capped at two. A deterministic check also asks
which discipline an unqualified “Engineer” means, so this key ambiguity still pauses if the LLM is
unavailable. The included ambiguous sample records the answer and resumes as Software Engineer.

## Validation and limitations
The offline suite passes **53 tests**. It uses a fake LLM and mocked JSearch responses, so it does not consume
provider credits. A live one-page JSearch check returned 10 postings, and the saved clear and
ambiguous samples contain 10 and 7 analyzed postings respectively. The samples were intentionally
capped at one page each; treat their findings as directional, not representative market estimates.
The ambiguous sample records one clarification answer.

The latest live CLI demo run fetched 117 raw postings and analyzed 56 relevant postings; 15 postings
used keyword-based skill extraction because LLM output was incomplete. This verifies end-to-end
completion, not complete LLM extraction. The structured-output path tries NVIDIA's native Pydantic
adapter first and disables thinking for Nemotron 3.5 calls to preserve output budget for JSON;
deterministic fallbacks remain available. Docker Compose was built and run locally; API health and OpenAPI returned
200, and a paused clarification run remained available after restarting the API container, verifying
the Postgres checkpointer. Public deployment was not tested.

Other limitations: outlook uses job-posting demand only and has no candidate-supply signal; title
matching can miss unusual roles; descriptions may be truncated; and salary data can be sparse or
inconsistent. Salary-period inference is heuristic, and the brief does not convert currencies.

## Next steps
If full model extraction is required, investigate the 15 fallback postings and rerun a bounded live
check. The local Docker API and Postgres resume behavior have been tested; multi-replica scaling and
public deployment have not. Next, record the narrated walkthrough. Longer term, add candidate-supply signals,
stronger semantic grounding, and an evaluation set for multiple roles and markets.
