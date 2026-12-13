"""Step 4: analyse the market. LLM extracts per-posting facts in parallel batches (Send fan-out);
Python then merges them and computes every statistic."""
from __future__ import annotations

import json
import logging
import math

from langchain_core.messages import HumanMessage, SystemMessage

from .. import llm
from ..analysis.metrics import compute_metrics
from ..analysis.skills import extract_skills_lexicon
from ..config import settings
from ..geo import currency_for
from ..prompts import EXTRACT_SYSTEM
from ..schemas import BatchExtraction
from ..state import BatchInput, ScoutState

log = logging.getLogger(__name__)


def dispatch_analysis(state: ScoutState) -> dict:
    n = len(state.get("postings") or [])
    batches = math.ceil(n / settings.batch_size) if n else 0
    return {"notes": [f"Analysis: {n} postings in {batches} batch(es) of up to {settings.batch_size}, run in parallel."]}


def _lexicon_item(p: dict) -> dict:
    return {"posting_id": p["id"], "skills": extract_skills_lexicon(f"{p['title']}. {p['description']}"),
            "seniority": "unspecified", "pay_period_hint": "unknown", "method": "lexicon"}


def analyse_batch(batch: BatchInput) -> dict:
    """Runs once per Send(). Receives only its slice of postings, so it scales with the number of batches."""
    postings = batch["postings"]
    ids = {p["id"] for p in postings}
    lines = [f"[{p['id']}] {p['title']} | {p['company'] or 'unknown employer'} | {p['description'][:1500]}" for p in postings]
    messages = [SystemMessage(content=EXTRACT_SYSTEM),
                HumanMessage(content=f"Role being researched: {batch['role']}\n\nPostings:\n" + "\n".join(lines))]
    items: dict[str, dict] = {}
    notes: list[str] = []
    try:
        result = llm.structured_call(BatchExtraction, messages)
        for it in result.items:
            if it.posting_id in ids and it.posting_id not in items:
                items[it.posting_id] = {**it.model_dump(), "method": "llm"}
    except llm.LLMError as exc:
        notes.append(f"Batch {batch['batch_index']}: LLM extraction failed ({exc}); used the keyword fallback.")

    missing = [p for p in postings if p["id"] not in items]
    for p in missing:  # coverage is always 100%: any posting the LLM skipped gets the deterministic fallback
        items[p["id"]] = _lexicon_item(p)
    if missing and not notes:
        notes.append(f"Batch {batch['batch_index']}: {len(missing)} posting(s) missing from the LLM reply; used the keyword fallback.")
    return {"batch_results": [{"batch_index": batch["batch_index"], "items": list(items.values())}], "notes": notes}


def merge_analysis(state: ScoutState) -> dict:
    """Fan-in: merge every batch, then compute demand, pay and skills metrics deterministically."""
    postings = state.get("postings") or []
    extractions = {it["posting_id"]: it for b in state.get("batch_results", []) for it in b["items"]}
    currency = currency_for(state.get("country") or (state.get("search_plan") or {}).get("country", ""))
    metrics = compute_metrics(postings, extractions, currency=currency, market_total=state.get("market_total", 0))
    fallback = sum(1 for it in extractions.values() if it.get("method") == "lexicon")
    comp = metrics["compensation"]
    assumptions: list[str] = []
    if comp["predicted_excluded"]:
        assumptions.append(f"{comp['predicted_excluded']} posting(s) carried provider-estimated salary; excluded from pay statistics.")
    if comp["period_inferred_count"]:
        assumptions.append(f"{comp['period_inferred_count']} salary figure(s) were not clearly annual; the pay period was inferred and annualised.")
    if comp["currency_mismatch_dropped"]:
        assumptions.append(f"{comp['currency_mismatch_dropped']} salary figure(s) were quoted in a different currency than the market ({comp['currency']}) and were excluded; no FX conversion is done.")
    if comp["outliers_dropped"]:
        assumptions.append(f"{comp['outliers_dropped']} implausible salary figure(s) were dropped as outliers.")
    if fallback:
        assumptions.append(f"{fallback} posting(s) used keyword-based skill extraction because the LLM output was incomplete.")
    return {"analysis": metrics, "assumptions": assumptions,
            "notes": [f"Merged {len(state.get('batch_results', []))} batch result(s) covering {len(extractions)} postings."]}
