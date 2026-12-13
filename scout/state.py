"""Typed graph state. Every field is documented because it must be explainable line by line."""
from __future__ import annotations

import operator
from typing import Annotated, TypedDict


class QA(TypedDict):
    round: int
    question: str
    answer: str


class ScoutState(TypedDict, total=False):
    # ---- Input (Step 1) -------------------------------------------------------------
    role: str                       # job title as the user typed it
    location: str                   # location as the user typed it
    details: dict[str, str]         # optional: seniority, work_mode, currency, notes
    require_plan_approval: bool     # enables the optional 2nd pause (approve the search plan)

    # ---- Clarification (Step 2, human in the loop) ------------------------------------
    normalized_role: str            # LLM-cleaned role used for search and reporting
    normalized_location: str
    country: str                    # ISO country code, e.g. "in", "us"
    needs_clarification: bool       # the routing flag for decision 1 ("request clear?")
    clarifying_questions: list[str]  # 1-3 questions shown to the user at the pause
    clarify_rounds: int             # completed pauses; caps the loop so vague answers cannot spin
    clarifications: Annotated[list[QA], operator.add]  # append-only audit of questions + answers
    abort_reason: str               # set only if the request can never be searched

    # ---- Plan + fetch (Step 3) --------------------------------------------------------
    search_plan: dict               # SearchPlan as a dict (title variants, where, dates, target)
    postings: list[dict]            # deduplicated, relevance-filtered postings (compact form)
    raw_fetched: int                # raw postings pulled from the API across all attempts
    market_total: int               # total listings reported for the primary query, if available
    fetch_error: str                # non-empty when every API call failed
    fetch_log: Annotated[list[dict], operator.add]  # one entry per API call (evidence + debugging)
    retry_count: int                # broaden-and-refetch attempts used; routing decision 2

    # ---- Analysis (Step 4) ------------------------------------------------------------
    batch_results: Annotated[list[dict], operator.add]  # per-batch LLM extractions (Send fan-in)
    analysis: dict                  # metrics computed in plain Python from the extractions

    # ---- Output (Step 5) --------------------------------------------------------------
    brief: dict                     # MarketBrief as a dict (the JSON deliverable)
    brief_markdown: str             # the Markdown deliverable

    # ---- Run notes (feed the brief's "Run notes" section) -------------------------------
    assumptions: Annotated[list[str], operator.add]
    notes: Annotated[list[str], operator.add]


class BatchInput(TypedDict):
    """Payload of one Send() to the analyse_batch node (not part of ScoutState)."""
    batch_index: int
    postings: list[dict]
    role: str
