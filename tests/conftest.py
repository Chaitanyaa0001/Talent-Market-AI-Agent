"""Offline test harness: a scripted fake LLM and fake JSearch responses."""
from __future__ import annotations

import itertools
import os
import uuid
from datetime import datetime, timedelta, timezone

import pytest
from langchain_core.messages import AIMessage

from scout import llm
from scout.config import settings
from scout.schemas import (BatchExtraction, BriefNarrative, ClarityAssessment, PostingExtraction, SearchPlan)
from scout.tools import jsearch


def make_raw_job(i: int, title="Data Analyst", company=None, salary=(60000, 90000), predicted=False, days=3):
    created = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {"job_id": f"job{i}", "job_title": title, "job_description": f"We need Python, Postgres and Power BI skills. Job {i}.",
            "job_posted_at_datetime_utc": created, "job_apply_link": f"https://example.com/{i}",
            "employer_name": company or f"Company {i % 17}", "job_city": "Bangalore",
            "job_state": "Karnataka", "job_min_salary": salary[0] if salary else None,
            "job_max_salary": salary[1] if salary else None, "job_salary_currency": "INR" if salary else None,
            "job_salary_period": "YEAR" if salary else None, "job_is_remote": False,
            "job_salary_is_predicted": predicted}


class FakeJSearch:
    """Returns JSearch search-v2 payloads with up to 10 postings per requested page."""
    def __init__(self, total=120, titles=None):
        self.total, self.calls, self.titles = total, [], titles  # None = echo the queried title

    def __call__(self, url, params):
        self.calls.append(params)
        query = params["query"]
        prefix = 0 if self.total <= 5 else abs(hash(query)) % 100000
        count = min(self.total, int(params.get("num_pages", 1)) * 10)
        rows = []
        for i in range(count):
            title = self.titles[i % len(self.titles)] if self.titles else query.split(" in ", 1)[0].title()
            salary = (600000, 900000) if i % 3 else None
            predicted = i % 10 == 0 and salary is not None
            rows.append(make_raw_job(prefix + i, title=title, salary=salary, predicted=predicted, days=i % 40))
        return {"status": "OK", "data": {"jobs": rows, "cursor": None}}


@pytest.fixture(autouse=True)
def _env(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "jobs_cache_dir", str(tmp_path / "cache"))
    monkeypatch.setattr(settings, "jsearch_call_budget", 0)
    monkeypatch.setattr(settings, "jsearch_api_key", "test")
    monkeypatch.setattr(settings, "max_pages_per_query", 10)
    monkeypatch.setattr(settings, "batch_size", 40)
    jsearch._cache.clear()
    yield


@pytest.fixture
def fake_api(monkeypatch):
    api = FakeJSearch()
    monkeypatch.setattr(jsearch, "_fetch_with_retry", api)
    return api


class FakeLLM:
    """Scriptable stand-in for scout.llm. `clear_after` = number of clarification answers needed."""
    def __init__(self, ambiguous_until_answered=False, tool_pages=1, title_variants=None,
                 fail_extraction=False, fail_all=False, bad_narrative=False):
        self.ambiguous = ambiguous_until_answered
        self.tool_pages, self.fail_extraction, self.fail_all = tool_pages, fail_extraction, fail_all
        self.title_variants = title_variants
        self.tool_rounds = 0
        self.extract_calls = 0
        self.bad_narrative, self.narrative_calls = bad_narrative, 0

    def structured_call(self, schema, messages, **kw):
        if self.fail_all:
            raise llm.LLMError("simulated outage")
        text = " ".join(str(m.content) for m in messages)
        if schema is ClarityAssessment:
            answered = '"clarifications": []' not in text
            if self.ambiguous and not answered:
                return ClarityAssessment(is_clear=False, normalized_role="Engineer", normalized_location="Texas",
                                         country="us", questions=["Which type of engineer?", "Whole state or a city?"])
            if self.ambiguous:
                return ClarityAssessment(is_clear=True, normalized_role="Software Engineer", normalized_location="Austin",
                                         country="us", assumptions=["Interpreted as software engineering in Austin."])
            return ClarityAssessment(is_clear=True, normalized_role="Data Analyst", normalized_location="Bangalore", country="in")
        if schema is SearchPlan:
            if self.ambiguous:
                return SearchPlan(title_variants=["Software Engineer", "Software Developer"], where="Austin",
                                  broader_location="Texas", country="us", max_days_old=30, target_postings=100)
            return SearchPlan(title_variants=self.title_variants or ["Data Analyst", "Business Data Analyst"], where="Bangalore",
                              broader_location="Karnataka", country="in", max_days_old=30, target_postings=100)
        if schema is BatchExtraction:
            self.extract_calls += 1
            if self.fail_extraction:
                raise llm.LLMError("extraction down")
            ids = [line.split("]")[0][1:] for line in text.splitlines() if line.startswith("[")]
            return BatchExtraction(items=[PostingExtraction(posting_id=i, skills=["Python", "Postgres", "power bi"], seniority="mid")
                                          for i in ids[:-1]])  # deliberately omit the last id: fallback must cover it
        if schema is BriefNarrative:
            self.narrative_calls += 1
            if self.bad_narrative:
                return BriefNarrative(summary="There are 987,654 postings and the median pay is 12 crore.",
                                      recommended_title="Data Analyst", outlook="Competitive", outlook_reason="Based on posting data, busy.")
            return BriefNarrative(summary="A busy market.", recommended_title="Data Analyst", outlook="Competitive",
                                  outlook_reason="Based on posting data, many employers are hiring.")
        raise AssertionError(schema)

    def invoke_with_tools(self, tools, messages):
        if self.fail_all:
            raise llm.LLMError("simulated outage")
        self.tool_rounds += 1
        if self.tool_rounds > 1:
            return AIMessage(content="done")
        country = "us" if self.ambiguous else "in"
        where = "Austin" if self.ambiguous else "Bangalore"
        what = "Software Engineer" if self.ambiguous else "Data Analyst"
        variants = (["Software Engineer", "Software Developer"] if self.ambiguous
                    else self.title_variants or ["Data Analyst", "Business Data Analyst"])
        calls = [{"name": "search_jobs", "id": f"c{p}", "type": "tool_call",
                  "args": {"what": variant, "where": where, "country": country, "page": 1,
                           "num_pages": self.tool_pages}} for p, variant in enumerate(variants)]
        return AIMessage(content="", tool_calls=calls)


@pytest.fixture
def install_llm(monkeypatch):
    def _install(**kw):
        fake = FakeLLM(**kw)
        monkeypatch.setattr(llm, "structured_call", fake.structured_call)
        monkeypatch.setattr(llm, "invoke_with_tools", fake.invoke_with_tools)
        return fake
    return _install


@pytest.fixture
def graph():
    from langgraph.checkpoint.memory import MemorySaver
    from scout.graph import build_graph
    return build_graph(MemorySaver())


def cfg():
    return {"configurable": {"thread_id": uuid.uuid4().hex}, "max_concurrency": 4}
