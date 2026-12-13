import httpx
import pytest
from fastapi.testclient import TestClient
from tenacity import wait_none

from scout import runner
from scout.tools import jsearch
from tests.conftest import make_raw_job


def _client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


@pytest.fixture(autouse=True)
def _fast_retries():
    jsearch._fetch_with_retry.retry.wait = wait_none()
    yield


def _call(**kw):
    args = {"what": "data analyst", "where": "Pune", "country": "in", "page": 1, **kw}
    return jsearch.search_jobs.invoke({"name": "search_jobs", "args": args, "id": "t1", "type": "tool_call"})


def test_tool_success_returns_content_and_artifact(monkeypatch):
    monkeypatch.setattr(jsearch, "_get_client", lambda: _client(lambda r: httpx.Response(200, json={
        "data": {"jobs": [make_raw_job(i) for i in range(50)], "cursor": "next"}})))
    msg = _call(num_pages=5)
    assert '"status": "ok"' in msg.content and '"has_more_pages": true' in msg.content
    assert len(msg.artifact["postings"]) == 50 and msg.artifact["total"] == 0


def test_tool_retries_429_then_succeeds(monkeypatch):
    seen = {"n": 0}
    def handler(req):
        seen["n"] += 1
        return httpx.Response(429) if seen["n"] < 3 else httpx.Response(200, json={"data": {"jobs": [make_raw_job(1)]}})
    monkeypatch.setattr(jsearch, "_get_client", lambda: _client(handler))
    msg = _call()
    assert msg.artifact["status"] == "ok" and seen["n"] == 3


def test_tool_gives_up_after_retries_without_raising(monkeypatch):
    monkeypatch.setattr(jsearch, "_get_client", lambda: _client(lambda r: httpx.Response(503)))
    msg = _call()
    assert msg.artifact["status"] == "error" and "503" in msg.artifact["error"]


def test_tool_timeout_is_handled(monkeypatch):
    def handler(req):
        raise httpx.ReadTimeout("slow", request=req)
    monkeypatch.setattr(jsearch, "_get_client", lambda: _client(handler))
    assert _call().artifact["status"] == "error"


def test_tool_auth_error_is_not_retried(monkeypatch):
    seen = {"n": 0}
    def handler(req):
        seen["n"] += 1
        return httpx.Response(401)
    monkeypatch.setattr(jsearch, "_get_client", lambda: _client(handler))
    msg = _call()
    assert seen["n"] == 1 and "authentication" in msg.artifact["error"]


def test_tool_validates_inputs(monkeypatch):
    assert "unsupported country" in _call(country="zz").artifact["error"]
    assert "cursor-based" in _call(page=2).artifact["error"]
    assert "must not be empty" in _call(what="  ").artifact["error"]


def test_tool_cache_avoids_second_call(monkeypatch):
    seen = {"n": 0}
    def handler(req):
        seen["n"] += 1
        return httpx.Response(200, json={"data": {"jobs": [make_raw_job(1)]}})
    monkeypatch.setattr(jsearch, "_get_client", lambda: _client(handler))
    _call(); _call()
    assert seen["n"] == 1


def test_api_start_resume_flow(monkeypatch, fake_api, install_llm):
    from api.main import app
    from langgraph.checkpoint.memory import MemorySaver
    from scout.graph import build_graph
    runner.get_graph.cache_clear()
    monkeypatch.setattr(runner, "make_checkpointer", lambda: MemorySaver())
    install_llm(ambiguous_until_answered=True, tool_pages=2)
    c = TestClient(app)
    r = c.post("/runs", json={"role": "Engineer", "location": "Texas"}).json()
    assert r["status"] == "needs_input" and r["interrupt"]["type"] == "clarification"
    tid = r["thread_id"]
    assert c.get(f"/runs/{tid}").json()["status"] == "needs_input"
    done = c.post(f"/runs/{tid}/resume", json={"value": ["Software engineer", "Austin"]}).json()
    assert done["status"] == "completed" and done["brief"]["country"] == "us" and "# Talent Market Brief" in done["markdown"]
    assert c.post(f"/runs/{tid}/resume", json={"value": "x"}).status_code == 409   # not waiting any more
    assert c.get("/runs/does-not-exist").status_code == 404
    assert c.post("/runs", json={"role": "", "location": "x"}).status_code == 422
    runner.get_graph.cache_clear()


def test_disk_cache_survives_restart_and_costs_no_calls(monkeypatch):
    seen = {"n": 0}
    def handler(req):
        seen["n"] += 1
        return httpx.Response(200, json={"data": {"jobs": [make_raw_job(1)]}})
    monkeypatch.setattr(jsearch, "_get_client", lambda: _client(handler))
    _call()
    jsearch._cache.clear()          # simulate a process restart: memory cache gone, disk cache stays
    msg = _call()
    assert seen["n"] == 1 and msg.artifact["status"] == "ok"
    assert jsearch.calls_used() == 1


def test_call_budget_blocks_live_calls_but_not_cached_ones(monkeypatch):
    from scout.config import settings
    monkeypatch.setattr(settings, "jsearch_call_budget", 2)
    monkeypatch.setattr(jsearch, "_get_client", lambda: _client(lambda r: httpx.Response(200, json={"data": {"jobs": [make_raw_job(1)]}})))
    assert _call(what="data analyst one").artifact["status"] == "ok"
    assert _call(what="data analyst two").artifact["status"] == "ok"
    blocked = _call(what="data analyst three")
    assert blocked.artifact["status"] == "error" and "budget exhausted" in blocked.artifact["error"]
    assert _call(what="data analyst one").artifact["status"] == "ok"       # cached: free even when the budget is spent
    assert jsearch.calls_used() == 2
