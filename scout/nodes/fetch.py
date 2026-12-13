"""Step 3b: gather postings. The MODEL decides which tool calls to make (tool calling);
the node executes them in parallel, then dedupes and relevance-filters the results."""
from __future__ import annotations

import json
import logging
import math
import uuid
from concurrent.futures import ThreadPoolExecutor

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from .. import llm
from ..analysis.postings import dedupe, is_relevant
from ..config import settings
from ..prompts import FETCH_SYSTEM
from ..schemas import SearchPlan
from ..state import ScoutState
from ..tools import search_jobs

log = logging.getLogger(__name__)


def _error_message(call_id: str, name: str, error: str) -> ToolMessage:
    return ToolMessage(content=json.dumps({"status": "error", "error": error}), tool_call_id=call_id, name=name,
                       artifact={"postings": [], "total": 0, "query": {}, "error": error, "status": "error"})


def _execute(call: dict, plan: SearchPlan) -> ToolMessage:
    call_id = call.get("id") or f"call-{uuid.uuid4().hex[:8]}"
    name = call.get("name") or "unknown"
    if name != search_jobs.name:
        return _error_message(call_id, name, f"unknown tool '{name}'")
    args = dict(call.get("args") or {})
    args["country"] = plan.country                       # guardrail: the plan owns the country
    args.setdefault("where", plan.where)
    args.setdefault("max_days_old", plan.max_days_old)
    try:
        return search_jobs.invoke({"name": name, "args": args, "id": call_id, "type": "tool_call"})
    except Exception as exc:  # bad arguments from the model, etc.: report back, never crash
        return _error_message(call_id, name, f"invalid tool call: {exc}")


def _run_calls(calls: list[dict], plan: SearchPlan) -> list[ToolMessage]:
    with ThreadPoolExecutor(max_workers=max(1, settings.jobs_concurrency)) as pool:
        return list(pool.map(lambda c: _execute(c, plan), calls))


def _fallback_calls(plan: SearchPlan) -> list[dict]:
    """If the model makes no tool calls at all, fetch deterministically so the run still succeeds."""
    per_variant = max(1, math.ceil(plan.target_postings / (len(plan.title_variants) * settings.page_size)))
    pages = min(per_variant, settings.max_pages_per_query)
    return [{"name": search_jobs.name, "id": f"fallback-{i}", "type": "tool_call",
             "args": {"what": v, "where": plan.where, "country": plan.country, "page": 1,
                      "num_pages": pages, "max_days_old": plan.max_days_old}}
            for i, v in enumerate(plan.title_variants)]


def fetch_postings(state: ScoutState) -> dict:
    plan = SearchPlan.model_validate(state["search_plan"])
    notes: list[str] = []
    pagination_guidance = (
        "JSearch search-v2 is cursor-based. Keep page=1 and use num_pages "
        f"(1..{min(20, settings.max_pages_per_query)}) to retrieve several pages in one call. "
        "If has_more_pages is true, use the returned next_cursor as cursor. Never use page=2."
    )
    messages = [SystemMessage(content=FETCH_SYSTEM + "\n" + pagination_guidance),
                HumanMessage(content="Search plan:\n" + json.dumps(plan.model_dump(), indent=2))]
    results: list[ToolMessage] = []

    for _ in range(settings.max_tool_rounds):
        try:
            ai = llm.invoke_with_tools([search_jobs], messages)
        except llm.LLMError as exc:
            notes.append(f"Tool-calling model unavailable: {exc}")
            break
        messages.append(ai)
        calls = getattr(ai, "tool_calls", None) or []
        if not calls:
            break
        batch = _run_calls(calls, plan)
        messages.extend(batch)       # every tool call MUST get a ToolMessage reply
        results.extend(batch)
        if sum(len((m.artifact or {}).get("postings", [])) for m in results) >= plan.target_postings:
            break

    if not results:
        notes.append("The model issued no tool calls; ran a deterministic fetch for every title variant.")
        results = _run_calls(_fallback_calls(plan), plan)

    arts = [m.artifact or {} for m in results]
    ok = [a for a in arts if a.get("status") == "ok"]
    failed = [a for a in arts if a.get("status") != "ok"]
    collected = [p for a in ok for p in a.get("postings", [])]
    log_entries = [{"what": a.get("query", {}).get("what"), "where": a.get("query", {}).get("where"),
                    "page": a.get("query", {}).get("page"), "status": a.get("status"),
                    "returned": len(a.get("postings", [])), "total_available": a.get("total", 0),
                    "error": a.get("error")} for a in arts]

    pool, removed = dedupe((state.get("postings") or []) + collected)
    relevant = [p for p in pool if is_relevant(p["title"], plan.title_variants)]
    relevant = relevant[:settings.max_postings]

    primary = next((a for a in ok if (a.get("query", {}).get("what") or "").lower() == plan.title_variants[0].lower()
                    and a.get("query", {}).get("page") == 1), None) or next((a for a in ok if a.get("query", {}).get("page") == 1), None)
    market_total = primary.get("total", 0) if primary else state.get("market_total", 0)

    fetch_error = ""
    if not ok and failed:
        fetch_error = "All jobs-API calls failed: " + str(failed[0].get("error"))
    notes.append(f"Fetch: {len(ok)} call(s) ok, {len(failed)} failed; {len(collected)} raw postings, "
                 f"{removed} duplicates removed, {len(pool) - len(relevant)} off-topic dropped, {len(relevant)} relevant kept.")
    return {"postings": relevant, "raw_fetched": state.get("raw_fetched", 0) + len(collected),
            "market_total": market_total, "fetch_error": fetch_error, "fetch_log": log_entries, "notes": notes}
