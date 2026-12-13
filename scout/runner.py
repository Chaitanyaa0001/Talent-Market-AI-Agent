"""Thin service layer shared by the CLI and the HTTP API: start a run, detect a pause, resume it."""
from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from langgraph.types import Command

from .config import settings
from .graph import build_graph
from .persistence import make_checkpointer

log = logging.getLogger(__name__)


@dataclass
class RunStatus:
    thread_id: str
    status: str                       # "needs_input" | "completed" | "error"
    interrupt: dict | None = None     # payload shown to the user when status == "needs_input"
    brief: dict | None = None
    markdown: str | None = None
    notes: list[str] = field(default_factory=list)
    error: str | None = None
    postings: list[dict] = field(default_factory=list)


@lru_cache(maxsize=1)
def get_graph():
    return build_graph(checkpointer=make_checkpointer())


def _config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}, "max_concurrency": settings.max_concurrency, "recursion_limit": 60}


def _status(thread_id: str) -> RunStatus:
    snap = get_graph().get_state(_config(thread_id))
    values = snap.values or {}
    interrupts = [i.value for t in snap.tasks for i in getattr(t, "interrupts", [])]
    if snap.next and interrupts:
        return RunStatus(thread_id, "needs_input", interrupt=interrupts[0], notes=values.get("notes", []))
    if values.get("brief"):
        return RunStatus(thread_id, "completed", brief=values["brief"], markdown=values.get("brief_markdown"),
                         notes=values.get("notes", []), postings=values.get("postings", []))
    return RunStatus(thread_id, "error", error="Run ended without a brief.", notes=values.get("notes", []))


def start_run(role: str, location: str, details: dict | None = None, *, require_plan_approval: bool = False,
              thread_id: str | None = None) -> RunStatus:
    tid = thread_id or uuid.uuid4().hex
    state = {"role": role, "location": location, "details": details or {},
             "require_plan_approval": require_plan_approval}
    try:
        get_graph().invoke(state, _config(tid))
        return _status(tid)
    except Exception as exc:
        log.exception("run failed")
        return RunStatus(tid, "error", error=f"{type(exc).__name__}: {exc}")


def resume_run(thread_id: str, value: Any) -> RunStatus:
    try:
        get_graph().invoke(Command(resume=value), _config(thread_id))
        return _status(thread_id)
    except Exception as exc:
        log.exception("resume failed")
        return RunStatus(thread_id, "error", error=f"{type(exc).__name__}: {exc}")


def get_run(thread_id: str) -> RunStatus:
    try:
        return _status(thread_id)
    except Exception as exc:
        return RunStatus(thread_id, "error", error=f"{type(exc).__name__}: {exc}")
