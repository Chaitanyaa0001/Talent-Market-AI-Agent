"""Step 3a: draft the search plan (title variants, location, date range, target)."""
from __future__ import annotations

import json
import logging

from langchain_core.messages import HumanMessage, SystemMessage

from .. import llm
from ..config import COUNTRIES, settings
from ..geo import country_name, currency_for, guess_country
from ..prompts import PLAN_SYSTEM
from ..schemas import SearchPlan
from ..state import ScoutState

log = logging.getLogger(__name__)


def sanitize_plan(plan: SearchPlan, state: ScoutState) -> tuple[SearchPlan, list[str]]:
    """Clamp and repair a plan (from the LLM or from a user edit) so the fetch step can trust it."""
    notes: list[str] = []
    role = state.get("normalized_role") or state.get("role") or ""
    variants = list(dict.fromkeys(v.strip() for v in plan.title_variants if v and v.strip()))[:settings.max_title_variants] or [role]
    country = (plan.country or "").lower()
    if country not in COUNTRIES:
        fallback = state.get("country") or guess_country(state.get("location", "")) or settings.default_country
        notes.append(f"Country could not be determined; defaulted to '{fallback}' ({country_name(fallback)}).")
        country = fallback
    where = (plan.where or "").strip()
    return plan.model_copy(update={
        "title_variants": variants,
        "where": where,
        "broader_location": (plan.broader_location or "").strip() or None,
        "country": country,
        "max_days_old": min(max(int(plan.max_days_old), 7), 365),
        "target_postings": min(max(int(plan.target_postings), 20), settings.max_postings),
    }), notes


def plan_search(state: ScoutState) -> dict:
    role = state.get("normalized_role") or state["role"]
    location = state.get("normalized_location") or state["location"]
    payload = {"role": role, "location": location, "details": state.get("details", {}),
               "clarifications": state.get("clarifications", []), "country_hint": state.get("country") or None}
    messages = [SystemMessage(content=PLAN_SYSTEM.replace("{countries}", ", ".join(sorted(COUNTRIES)))),
                HumanMessage(content=json.dumps(payload))]
    extra_notes: list[str] = []
    try:
        plan = llm.structured_call(SearchPlan, messages)
    except llm.LLMError as exc:
        log.warning("planning failed, using deterministic plan: %s", exc)
        plan = SearchPlan(title_variants=[role], where=location, country=state.get("country") or "",
                          max_days_old=30, target_postings=settings.default_target_postings,
                          rationale="Deterministic fallback plan (LLM planning unavailable).")
        extra_notes.append("Planning LLM call failed; used the request as written for the search.")
    plan, notes = sanitize_plan(plan, state)

    assumptions = list(notes)
    wanted = (state.get("details", {}).get("currency") or "").upper()
    market_currency = currency_for(plan.country)
    if wanted and wanted != market_currency:
        assumptions.append(f"Requested currency {wanted} differs from the market currency {market_currency}; "
                           f"pay is reported in {market_currency} with no FX conversion.")
    return {"search_plan": plan.model_dump(), "country": plan.country, "assumptions": assumptions,
            "notes": [f"Search plan: {plan.title_variants} in '{plan.where or plan.country}' "
                      f"(country={plan.country}, last {plan.max_days_old} days, target {plan.target_postings})."] + extra_notes}
