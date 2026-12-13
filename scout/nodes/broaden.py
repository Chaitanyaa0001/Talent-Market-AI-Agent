"""Step 3c: broaden the search (used at most twice). Deterministic so retries are predictable and explainable."""
from __future__ import annotations

import re

from ..config import settings
from ..schemas import SearchPlan
from ..state import ScoutState

_LEVEL_WORDS = re.compile(r"\b(senior|sr\.?|junior|jr\.?|lead|principal|staff|associate|entry[- ]level|trainee|head|chief)\b",
                          re.IGNORECASE)


def _strip_level(title: str) -> str:
    return re.sub(r"\s+", " ", _LEVEL_WORDS.sub("", title)).strip(" -,")


def broaden_search(state: ScoutState) -> dict:
    attempt = state.get("retry_count", 0) + 1
    plan = SearchPlan.model_validate(state["search_plan"])
    if attempt == 1:
        stripped = [_strip_level(v) for v in plan.title_variants]
        variants = list(dict.fromkeys(plan.title_variants + [s for s in stripped if s]))[:settings.max_title_variants + 1]
        days = min(max(plan.max_days_old * 3, 90), 365)
        plan = plan.model_copy(update={"title_variants": variants, "max_days_old": days})
        msg = f"Retry 1: widened the date range to {days} days and added level-free title variants."
    else:
        where = plan.broader_location or ""
        days = min(max(plan.max_days_old, 180), 365)
        plan = plan.model_copy(update={"where": where, "max_days_old": days})
        msg = (f"Retry {attempt}: widened the location to '{where}'." if where
               else f"Retry {attempt}: widened the location to the whole country.")
    return {"search_plan": plan.model_dump(), "retry_count": attempt, "assumptions": [msg], "notes": [msg]}
