"""Step 2a: decide whether the request is clear (feeds routing decision 1)."""
from __future__ import annotations

import json
import logging

from langchain_core.messages import HumanMessage, SystemMessage

from .. import llm
from ..config import COUNTRIES, settings
from ..geo import guess_country
from ..prompts import ASSESS_SYSTEM
from ..schemas import ClarityAssessment
from ..state import ScoutState

log = logging.getLogger(__name__)

_VAGUE_ANSWERS = {"", "any", "idk", "not sure", "unsure", "whatever"}
_ENGINEERING_FIELDS = {"aerospace", "biomedical", "chemical", "civil", "electrical", "industrial", "mechanical", "software"}


def _clarified_engineer_role(clarifications: list[dict]) -> str | None:
    for item in reversed(clarifications):
        question = str(item.get("question", "")).lower()
        answer = " ".join(str(item.get("answer", "")).split())
        if "engineer" not in question or answer.lower() in _VAGUE_ANSWERS:
            continue
        if answer.lower() in _ENGINEERING_FIELDS:
            return f"{answer.title()} Engineer"
        return answer
    return None


def assess_request(state: ScoutState) -> dict:
    role, location = state.get("role", ""), state.get("location", "")
    rounds = state.get("clarify_rounds", 0)
    exhausted = rounds >= settings.max_clarify_rounds
    clarifications = state.get("clarifications", [])
    clarified_role = _clarified_engineer_role(clarifications)

    # Deterministic gate: blank role/location always needs a question (works even if the LLM is down).
    missing = []
    if not role:
        missing.append("What job title or role are you hiring for?")
    if not location:
        missing.append("Which location (city, state or country) should we search in?")
    if missing:
        if not exhausted:
            return {"needs_clarification": True, "clarifying_questions": missing,
                    "notes": ["Request incomplete: asking the user for the missing field(s)."]}
        return {"needs_clarification": False, "clarifying_questions": [],
                "abort_reason": "The role or location was still missing after clarification, so no search was possible.",
                "notes": ["Aborting search: required fields still missing."]}

    if role.casefold() == "engineer" and not clarified_role and not exhausted:
        question = "Which type of engineer are you hiring for (e.g. software, civil, or mechanical)?"
        return {"needs_clarification": True, "clarifying_questions": [question],
                "notes": ["Generic engineer role is ambiguous: asking the user to specify the discipline."]}

    effective_role = clarified_role or role
    payload = {"role": effective_role, "location": location, "details": state.get("details", {}),
               "clarifications": clarifications}
    messages = [SystemMessage(content=ASSESS_SYSTEM.replace("{countries}", ", ".join(sorted(COUNTRIES)))),
                HumanMessage(content=json.dumps(payload))]
    try:
        result = llm.structured_call(ClarityAssessment, messages)
    except llm.LLMError as exc:
        log.warning("clarity check failed: %s", exc)
        return {"needs_clarification": False, "clarifying_questions": [],
                "normalized_role": effective_role, "normalized_location": location,
                "country": guess_country(location) or "",
                "assumptions": ["Clarity check was unavailable (LLM error); the request was used as written."],
                "notes": [f"Clarity check failed: {exc}"]}

    questions = [q.strip() for q in result.questions if q and q.strip()][:3]
    is_clear = (result.is_clear or not questions) or exhausted
    country = (result.country or "").lower()
    out: dict = {
        "normalized_role": clarified_role or result.normalized_role.strip() or effective_role,
        "normalized_location": result.normalized_location.strip() or location,
        "country": country if country in COUNTRIES else (guess_country(location) or ""),
    }
    if is_clear:
        assumptions = [a.strip() for a in result.assumptions if a and a.strip()]
        if exhausted and questions:
            assumptions.append("The request was still ambiguous after clarification; proceeded with the best-effort interpretation.")
        out.update({"needs_clarification": False, "clarifying_questions": [], "assumptions": assumptions,
                    "notes": ["Request judged clear." if not questions else "Max clarification rounds reached; proceeding."]})
    else:
        out.update({"needs_clarification": True, "clarifying_questions": questions,
                    "notes": [f"Request ambiguous: {len(questions)} question(s) for the user."]})
    return out
