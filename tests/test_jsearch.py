import httpx
import pytest
from tenacity import wait_none

from scout.analysis.metrics import compute_metrics
from scout.analysis.postings import compact_jsearch_posting
from scout.config import settings
from scout.tools import jsearch


@pytest.fixture(autouse=True)
def _setup(monkeypatch):
    monkeypatch.setattr(settings, "jsearch_api_key", "k")
    monkeypatch.setattr(settings, "jsearch_base_url", "https://api.openwebninja.com/jsearch")
    monkeypatch.setattr(settings, "jsearch_path", "/search-v2")
    jsearch._fetch_with_retry.retry.wait = wait_none()
    jsearch._cache.clear()


def raw_job(i, **kw):
    base = {"job_id": f"j{i}", "job_title": "Data Analyst", "employer_name": f"Co {i}", "job_city": "Bengaluru",
            "job_state": "Karnataka", "job_description": f"Python and SQL. Job {i}",
            "job_posted_at_datetime_utc": "2026-12-10T00:00:00.000Z", "job_apply_link": f"https://x/{i}",
            "job_min_salary": None, "job_max_salary": None, "job_salary_currency": None, "job_salary_period": None}
    base.update(kw)
    return base


def _call(**kw):
    args = {"what": "data analyst", "where": "Bangalore", "country": "in", "page": 1, **kw}
    return jsearch.search_jobs.invoke({"name": "search_jobs", "args": args, "id": "t", "type": "tool_call"})


def test_mapping_and_request_shape(monkeypatch):
    seen = {}
    def handler(req):
        seen["url"], seen["params"], seen["headers"] = str(req.url), dict(req.url.params), req.headers
        return httpx.Response(200, json={"status": "OK", "data": {
            "jobs": [raw_job(1, job_min_salary=50000, job_max_salary=60000, job_salary_currency="inr",
                             job_salary_period="MONTH"), raw_job(2)],
            "cursor": "next-cursor",
        }})
    monkeypatch.setattr(jsearch, "_get_client", lambda: httpx.Client(transport=httpx.MockTransport(handler)))
    msg = _call(max_days_old=30, num_pages=2)
    assert seen["params"]["query"] == "data analyst in Bangalore" and seen["params"]["country"] == "in"
    assert seen["params"]["date_posted"] == "month" and seen["params"]["num_pages"] == "2"
    assert "page" not in seen["params"]
    assert seen["url"].startswith("https://api.openwebninja.com/jsearch/search-v2?")
    assert seen["headers"]["x-api-key"] == "k"
    p1, p2 = msg.artifact["postings"]
    assert p1["salary_period"] == "month" and p1["salary_currency"] == "INR" and p1["location"] == "Bengaluru, Karnataka"
    assert p2["salary_min"] is None and msg.artifact["status"] == "ok"
    assert msg.artifact["next_cursor"] == "next-cursor"


def test_cursor_is_forwarded_and_numeric_pages_are_rejected(monkeypatch):
    seen = {}
    def handler(req):
        seen["params"] = dict(req.url.params)
        return httpx.Response(200, json={"status": "OK", "data": {"jobs": [], "cursor": None}})
    monkeypatch.setattr(jsearch, "_get_client", lambda: httpx.Client(transport=httpx.MockTransport(handler)))
    assert _call(num_pages=3, cursor="opaque-cursor").artifact["status"] == "ok"
    assert seen["params"]["num_pages"] == "3" and seen["params"]["cursor"] == "opaque-cursor"
    assert "cursor-based" in _call(page=2).artifact["error"]


def test_requested_pages_are_capped_by_configuration(monkeypatch):
    seen = {}
    monkeypatch.setattr(settings, "max_pages_per_query", 1)
    def handler(req):
        seen["num_pages"] = req.url.params["num_pages"]
        return httpx.Response(200, json={"status": "OK", "data": {"jobs": [raw_job(1)]}})
    monkeypatch.setattr(jsearch, "_get_client", lambda: httpx.Client(transport=httpx.MockTransport(handler)))
    result = _call(num_pages=4).artifact
    assert result["status"] == "ok"
    assert seen["num_pages"] == "1"
    assert result["query"]["num_pages"] == 1
    assert result["query"]["num_pages_capped_from"] == 4


def test_date_window_mapping():
    d = jsearch._date_posted
    assert [d(None), d(1), d(3), d(7), d(30), d(90)] == ["all", "today", "3days", "week", "month", "all"]


def test_errors_are_returned_not_raised(monkeypatch):
    monkeypatch.setattr(jsearch, "_get_client", lambda: httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(403))))
    assert "authentication failed" in _call().artifact["error"]
    monkeypatch.setattr(jsearch, "_get_client", lambda: httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(429))))
    assert _call(what="another role").artifact["status"] == "error"
    monkeypatch.setattr(settings, "jsearch_api_key", "")
    assert "not configured" in _call().artifact["error"]


def test_budget_blocks_live_jsearch_calls(monkeypatch):
    monkeypatch.setattr(settings, "jsearch_call_budget", 1)
    monkeypatch.setattr(jsearch, "_get_client", lambda: httpx.Client(transport=httpx.MockTransport(
        lambda r: httpx.Response(200, json={"data": {"jobs": [raw_job(1)]}}))))
    assert _call(page=1).artifact["status"] == "ok"
    assert "budget exhausted" in _call(what="business analyst").artifact["error"]
    assert jsearch.calls_used() == 1


def test_metrics_use_explicit_period_and_drop_foreign_currency():
    def post(i, lo, hi, period, cur):
        return compact_jsearch_posting(raw_job(i, job_min_salary=lo, job_max_salary=hi, job_salary_period=period, job_salary_currency=cur))
    posts = [post(1, 50000, 60000, "MONTH", "INR"), post(2, 700000, 900000, "YEAR", "INR"), post(3, 90000, 110000, "YEAR", "USD")]
    m = compute_metrics(posts, {}, currency="INR")
    c = m["compensation"]
    assert c["postings_used"] == 2 and c["currency_mismatch_dropped"] == 1
    assert c["period_inferred_count"] == 0                      # periods were explicit, not guessed
    assert c["median"] == (55000 * 12 + 800000) / 2
