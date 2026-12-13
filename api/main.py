"""HTTP API around the agent. Stateless: all run state lives in the checkpointer, so with
DATABASE_URL set (Postgres) any replica can serve any request for any thread.

  POST /runs                      start a run  -> {status: needs_input | completed | error, ...}
  POST /runs/{thread_id}/resume   answer the pause (clarification or plan approval)
  GET  /runs/{thread_id}          current status / final brief
"""
from __future__ import annotations

import logging
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from scout.runner import RunStatus, get_run, resume_run, start_run

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
app = FastAPI(title="Talent Market Scout Agent", version="1.0.0")


class StartRequest(BaseModel):
    role: str = Field(min_length=1, max_length=200, examples=["Data Analyst"])
    location: str = Field(min_length=1, max_length=200, examples=["Bangalore"])
    details: dict[str, str] = Field(default_factory=dict, examples=[{"seniority": "senior", "currency": "INR"}])
    require_plan_approval: bool = False


class ResumeRequest(BaseModel):
    value: Any = Field(description="Answers (list of strings / string) for a clarification, "
                                   "or true / an edited-plan object for a plan approval.")


class RunResponse(BaseModel):
    thread_id: str
    status: str
    interrupt: Optional[dict] = None
    brief: Optional[dict] = None
    markdown: Optional[str] = None
    notes: list[str] = []
    error: Optional[str] = None


def _to_response(s: RunStatus) -> RunResponse:
    return RunResponse(thread_id=s.thread_id, status=s.status, interrupt=s.interrupt, brief=s.brief,
                       markdown=s.markdown, notes=s.notes, error=s.error)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


# Plain `def` endpoints: FastAPI runs them in a thread pool, so a long agent run never blocks the event loop.
@app.post("/runs", response_model=RunResponse)
def create_run(req: StartRequest) -> RunResponse:
    return _to_response(start_run(req.role, req.location, req.details, require_plan_approval=req.require_plan_approval))


@app.post("/runs/{thread_id}/resume", response_model=RunResponse)
def resume(thread_id: str, req: ResumeRequest) -> RunResponse:
    current = get_run(thread_id)
    if current.status != "needs_input":
        raise HTTPException(status_code=409, detail=f"Run is '{current.status}', not waiting for input.")
    return _to_response(resume_run(thread_id, req.value))


@app.get("/runs/{thread_id}", response_model=RunResponse)
def get_status(thread_id: str) -> RunResponse:
    status = get_run(thread_id)
    if status.status == "error" and status.error == "Run ended without a brief.":
        raise HTTPException(status_code=404, detail="Unknown thread_id or run not started.")
    return _to_response(status)
