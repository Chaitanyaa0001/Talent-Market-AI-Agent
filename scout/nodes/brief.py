"""Step 5: build the structured brief. Python assembles insights and numbers; the LLM writes the
narrative (summary, title, outlook) through a Pydantic schema, with deterministic fallbacks."""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone

from langchain_core.messages import HumanMessage, SystemMessage

from .. import llm
from ..analysis.grounding import ungrounded_numbers
from ..analysis.insights import build_insights, build_recommendations, confidence_for, heuristic_outlook, money
from ..analysis.metrics import empty_metrics
from ..config import settings
from ..geo import country_name, currency_for
from ..prompts import BRIEF_SYSTEM
from ..render import render_markdown
from ..schemas import BriefNarrative, HiringOutlook, MarketBrief, QARecord, RunNotes
from ..state import ScoutState

log = logging.getLogger(__name__)


def _fallback_summary(role: str, location: str, m: dict) -> str:
    n = m["demand"]["relevant_postings"]
    if n == 0:
        return f"No relevant postings were found for {role} in {location}, so no market conclusions can be drawn."
    c, s = m["compensation"], m["skills"]
    pay = (f" Median disclosed pay is {money(c['median'], m['currency'])} per year." if c["median"] else " Few postings disclose pay.")
    skills = (" Top skills: " + ", ".join(x["skill"] for x in s["top"][:4]) + ".") if s["top"] else ""
    return f"{n} relevant postings from {m['demand']['distinct_employers']} employers were analysed for {role} in {location}.{pay}{skills}"


def write_brief(state: ScoutState) -> dict:
    role = state.get("normalized_role") or state.get("role") or "unknown role"
    location = state.get("normalized_location") or state.get("location") or "unknown location"
    country = state.get("country") or (state.get("search_plan") or {}).get("country") or settings.default_country
    currency = currency_for(country)
    postings = state.get("postings") or []
    metrics = state.get("analysis") or empty_metrics(currency)
    n = metrics["demand"]["relevant_postings"]

    narrative: BriefNarrative | None = None
    grounding_warning = ""
    if n:
        payload = {"role": role, "location": location, "country": country_name(country), "metrics": metrics}
        messages = [SystemMessage(content=BRIEF_SYSTEM), HumanMessage(content=json.dumps(payload, default=str))]
        try:
            for _ in range(2):  # one retry, with feedback, if the narrative contains invented numbers
                candidate = llm.structured_call(BriefNarrative, messages)
                bad = ungrounded_numbers(f"{candidate.summary} {candidate.outlook_reason}", metrics)
                if not bad:
                    narrative = candidate
                    break
                messages.append(HumanMessage(content=f"These numbers do not appear in the metrics: {bad}. "
                                                     "Rewrite using ONLY numbers that appear in the metrics JSON."))
            else:
                grounding_warning = ("The model's narrative quoted numbers that do not appear in the computed metrics "
                                     f"({bad}); a rule-based summary and outlook were used instead.")
        except llm.LLMError as exc:
            log.warning("narrative generation failed: %s", exc)

    summary = (narrative.summary.strip() if narrative and narrative.summary.strip() else _fallback_summary(role, location, metrics))
    title = (narrative.recommended_title.strip() if narrative and narrative.recommended_title.strip()
             else ((state.get("search_plan") or {}).get("title_variants") or [role])[0])
    if narrative and n:
        outlook = HiringOutlook(rating=narrative.outlook, reason=narrative.outlook_reason.strip() or "Based on posting data.")
    elif n:
        rating, reason = heuristic_outlook(metrics)
        outlook = HiringOutlook(rating=rating, reason=reason + " (rule-based fallback)")
    else:
        outlook = HiringOutlook(rating="Hard to fill", reason="No matching postings were found, so demand could not be measured; treat this as unverified (Low confidence).")

    warnings: list[str] = []
    if state.get("abort_reason"):
        warnings.append(state["abort_reason"])
    if state.get("fetch_error"):
        warnings.append(state["fetch_error"])
    if 0 < n < settings.min_postings:
        warnings.append(f"Only {n} relevant postings after {state.get('retry_count', 0)} broadening attempt(s) "
                        f"(target {settings.min_postings}); findings are directional. Overall confidence: {confidence_for(n)}.")
    if n == 0 and not state.get("abort_reason") and not state.get("fetch_error"):
        warnings.append("No relevant postings were found even after broadening the search.")
    if grounding_warning:
        warnings.append(grounding_warning)
    if n:
        warnings.append("Hiring outlook is inferred from job-posting data only; no candidate-supply data was available.")

    queries = [f"{e['what']} @ '{e['where'] or 'country-wide'}' p{e['page']}: {e['status']} ({e['returned']} returned)"
               for e in state.get("fetch_log", [])]
    run_notes = RunNotes(
        questions_and_answers=[QARecord(**qa) for qa in state.get("clarifications", [])],
        postings_analysed=n, postings_fetched_raw=state.get("raw_fetched", 0),
        search_retries_used=state.get("retry_count", 0), queries_run=queries,
        assumptions=list(dict.fromkeys(state.get("assumptions", []))), warnings=warnings,
        models=[settings.nvidia_model, settings.nvidia_fallback_model],
    )
    brief = MarketBrief(
        role=role, location=location, country=country, currency=currency,
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        summary=summary, insights=build_insights(metrics),
        recommendations=build_recommendations(metrics, title),
        hiring_outlook=outlook, run_notes=run_notes, metrics=metrics,
    )
    return {"brief": brief.model_dump(mode="json"), "brief_markdown": render_markdown(brief),
            "notes": [f"Brief written ({len(brief.insights)} insights, outlook: {outlook.rating})."]}
