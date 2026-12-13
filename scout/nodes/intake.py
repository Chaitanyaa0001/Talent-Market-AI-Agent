"""Step 1: intake. Normalises the raw request into typed state."""
from __future__ import annotations

from ..state import ScoutState


def intake(state: ScoutState) -> dict:
    role = " ".join(str(state.get("role") or "").split())
    location = " ".join(str(state.get("location") or "").split())
    raw_details = state.get("details") or {}
    details = {str(k): str(v).strip() for k, v in raw_details.items() if v is not None and str(v).strip()}
    return {
        "role": role, "location": location, "details": details,
        "retry_count": 0, "clarify_rounds": 0, "raw_fetched": 0,
        "notes": [f"Intake: role='{role}', location='{location}', details={details or 'none'}"],
    }
