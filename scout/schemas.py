"""Pydantic schemas: LLM structured outputs and the final brief."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

Confidence = Literal["High", "Medium", "Low"]
Outlook = Literal["Favourable", "Competitive", "Hard to fill"]
Seniority = Literal["intern", "junior", "mid", "senior", "lead", "manager", "unspecified"]
PayPeriod = Literal["hour", "day", "week", "month", "year", "unknown"]


# ----------------------------- LLM outputs -------------------------------------------
class ClarityAssessment(BaseModel):
    is_clear: bool = Field(description="True if the request is specific enough to search real job postings.")
    normalized_role: str = Field(description="Cleaned job title, e.g. 'Data Analyst'.")
    normalized_location: str = Field(description="Cleaned location, e.g. 'Bangalore'.")
    country: Optional[str] = Field(default=None, description="Two-letter country code if determinable.")
    questions: list[str] = Field(default_factory=list, description="1-3 targeted clarifying questions; empty if clear.")
    assumptions: list[str] = Field(default_factory=list, description="Assumptions made when proceeding.")


class SearchPlan(BaseModel):
    title_variants: list[str] = Field(description="2-5 job titles employers use for this role; best match first.")
    where: str = Field(description="Location string for the search (city or region, no country). Empty = whole country.")
    broader_location: Optional[str] = Field(default=None, description="Next larger region containing 'where', else null.")
    country: str = Field(description="Two-letter country code.")
    max_days_old: int = Field(default=30, description="Only postings newer than this many days.")
    target_postings: int = Field(default=100, description="How many postings to aim for.")
    rationale: str = Field(default="", description="One sentence explaining the plan.")


class PostingExtraction(BaseModel):
    posting_id: str = Field(description="The id exactly as given in the input.")
    skills: list[str] = Field(default_factory=list, description="Hard skills, tools, certifications explicitly in the text. Max 12.")
    seniority: Seniority = Field(default="unspecified")
    pay_period_hint: PayPeriod = Field(default="unknown", description="Only if the text explicitly states the pay period.")


class BatchExtraction(BaseModel):
    items: list[PostingExtraction]


class BriefNarrative(BaseModel):
    summary: str = Field(description="2-3 sentences on the market for this role and location, using only provided numbers.")
    recommended_title: str = Field(description="Best job title to advertise.")
    outlook: Outlook
    outlook_reason: str = Field(description="One line justifying the outlook.")


# ----------------------------- Final brief ---------------------------------------------
class Insight(BaseModel):
    category: Literal["demand", "recency", "employers", "compensation", "skills", "seniority"]
    finding: str
    confidence: Confidence
    postings_count: int = Field(description="Number of postings this finding is based on.")
    evidence_ids: list[str] = Field(default_factory=list, description="Sample posting ids behind the finding.")


class SalaryBand(BaseModel):
    low: float
    high: float
    median: float
    currency: str
    period: str = "year"
    based_on_postings: int


class Recommendations(BaseModel):
    job_title: str
    salary_band: Optional[SalaryBand] = None
    top_skills: list[str]
    note: str = ""


class HiringOutlook(BaseModel):
    rating: Outlook
    reason: str


class QARecord(BaseModel):
    round: int
    question: str
    answer: str


class RunNotes(BaseModel):
    questions_and_answers: list[QARecord] = Field(default_factory=list)
    postings_analysed: int = 0
    postings_fetched_raw: int = 0
    search_retries_used: int = 0
    queries_run: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    models: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    role: str
    location: str
    country: str
    currency: str
    generated_at: str
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
    metrics: dict = Field(description="Raw computed metrics so every number can be traced.")
