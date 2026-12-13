"""Optional second pause: the user approves or edits the search plan before any API call is made."""
from __future__ import annotations

from langgraph.types import interrupt

from ..schemas import SearchPlan
from ..state import ScoutState
from .plan import sanitize_plan

_APPROVE = {"approve", "approved", "yes", "y", "ok", "okay", "true", "go", "proceed", ""}


def plan_approval(state: ScoutState) -> dict:
    plan = state["search_plan"]
    reply = interrupt({
        "type": "plan_approval",
        "plan": plan,
        "instructions": ("Reply true to approve, or send an object with edited fields "
                         "(title_variants, where, max_days_old, target_postings, country)."),
    })
    if reply is None or reply is True or reply is False or (isinstance(reply, str) and reply.strip().lower() in _APPROVE):
        return {"notes": ["Search plan approved by the user without changes."]}
    if isinstance(reply, dict):
        edits = reply.get("plan", reply)
        if isinstance(edits, dict):
            merged = {**plan, **{k: v for k, v in edits.items() if k in SearchPlan.model_fields}}
            try:
                new_plan, notes = sanitize_plan(SearchPlan.model_validate(merged), state)
            except Exception as exc:  # invalid edit: keep the original plan rather than crash
                return {"notes": [f"Plan edit rejected ({exc}); kept the original plan."]}
            return {"search_plan": new_plan.model_dump(), "country": new_plan.country,
                    "assumptions": ["The user edited the search plan before fetching."] + notes,
                    "notes": [f"Search plan edited by the user: {new_plan.title_variants} in '{new_plan.where}'."]}
    return {"notes": ["Plan reply not understood; kept the original plan."]}
