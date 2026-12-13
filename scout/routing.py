"""Routing decisions. Pure functions of state, so they are trivially unit-testable."""
from __future__ import annotations

from langgraph.types import Send

from .config import settings
from .state import ScoutState


def route_after_assess(state: ScoutState) -> str:
    """DECISION 1: is the request clear? Pause and ask, or go straight to planning."""
    if state.get("abort_reason"):
        return "write_brief"
    return "clarify" if state.get("needs_clarification") else "plan_search"


def route_after_plan(state: ScoutState) -> str:
    """Optional second pause: let the user approve the plan before any API call."""
    return "plan_approval" if state.get("require_plan_approval") else "fetch_postings"


def route_after_fetch(state: ScoutState) -> str:
    """DECISION 2: enough postings? If not, broaden and fetch again (at most settings.max_retries times)."""
    enough = len(state.get("postings") or []) >= settings.min_postings
    api_down = bool(state.get("fetch_error"))  # retrying a dead API only burns time and quota
    if not enough and not api_down and state.get("retry_count", 0) < settings.max_retries:
        return "broaden_search"
    return "dispatch_analysis"


def fan_out_batches(state: ScoutState):
    """Map step: one Send per batch so batches run in parallel; no postings means skip straight to merge."""
    postings = state.get("postings") or []
    if not postings:
        return "merge_analysis"
    size = settings.batch_size
    role = state.get("normalized_role") or state.get("role", "")
    return [Send("analyse_batch", {"batch_index": i, "postings": postings[s:s + size], "role": role})
            for i, s in enumerate(range(0, len(postings), size))]
