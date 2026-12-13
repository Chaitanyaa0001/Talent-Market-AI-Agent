"""Step 2b: THE human-in-the-loop pause. interrupt() halts the graph; Command(resume=...) continues it.

IMPORTANT: interrupt() must NOT sit inside a try/except Exception. It works by raising a special
exception that LangGraph catches; swallowing it would break the pause. When the run resumes, this
node re-executes from its first line, so everything before interrupt() must be side-effect free.
"""
from __future__ import annotations

from typing import Any

from langgraph.types import interrupt

from ..state import QA, ScoutState


def pair_answers(questions: list[str], reply: Any, rnd: int) -> list[QA]:
    """Turn whatever the UI sent back into a list of QA records."""
    if isinstance(reply, dict) and "answers" in reply:
        reply = reply["answers"]
    if isinstance(reply, str):
        if len(questions) <= 1:
            return [QA(round=rnd, question=questions[0] if questions else "", answer=reply.strip())]
        return [QA(round=rnd, question=" / ".join(questions), answer=reply.strip())]
    if isinstance(reply, dict):
        answers = []
        for i, q in enumerate(questions):
            a = reply.get(q) or reply.get(str(i + 1)) or reply.get(str(i)) or ""
            answers.append(str(a).strip())
    elif isinstance(reply, (list, tuple)):
        answers = [str(a).strip() for a in reply]
    else:
        answers = [str(reply).strip()]
    answers += [""] * (len(questions) - len(answers))
    return [QA(round=rnd, question=q, answer=a) for q, a in zip(questions, answers)]


def clarify(state: ScoutState) -> dict:
    questions = state.get("clarifying_questions") or []
    rnd = state.get("clarify_rounds", 0) + 1
    reply = interrupt({
        "type": "clarification",
        "round": rnd,
        "questions": questions,
        "instructions": "Answer each question in order (a list of strings), or reply with a single string.",
    })
    qa = pair_answers(questions, reply, rnd)
    return {"clarifications": qa, "clarify_rounds": rnd, "needs_clarification": False,
            "notes": [f"User answered {len(qa)} clarifying question(s) in round {rnd}."]}
