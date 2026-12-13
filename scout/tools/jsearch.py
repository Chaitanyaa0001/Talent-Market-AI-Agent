"""OpenWebNinja JSearch exposed as the agent's LangChain `search_jobs` tool.

Search-v2 returns jobs under data.jobs and uses cursor-based pagination. Each page contains up to
10 postings and consumes one request credit. The provider does not return a total-match count.
"""
from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from pathlib import Path
from typing import Optional

import httpx
from langchain_core.tools import tool
from pydantic import BaseModel, Field
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_random_exponential

from ..analysis.postings import compact_jsearch_posting
from ..config import COUNTRIES, settings

log = logging.getLogger(__name__)

_client: httpx.Client | None = None
_client_lock = threading.Lock()
_sem = threading.BoundedSemaphore(max(1, settings.jobs_concurrency))
_cache: dict[tuple, tuple[float, dict]] = {}
_cache_lock = threading.Lock()
_usage_lock = threading.Lock()


class JSearchError(Exception):
    def __init__(self, message: str, *, retryable: bool = False, status: int | None = None):
        super().__init__(message)
        self.retryable = retryable
        self.status = status


class SearchJobsInput(BaseModel):
    what: str = Field(description="Job title or keywords, e.g. 'data analyst'.")
    where: str = Field(default="", description="City or region, e.g. 'Bangalore'. Empty string = whole country.")
    country: str = Field(default="us", description="Two-letter country code, e.g. 'in', 'us', 'gb'.")
    page: int = Field(default=1, description="Must remain 1; JSearch search-v2 uses cursors, not numeric pages.")
    num_pages: int = Field(default=1, description="Number of result pages to request; each page uses one API credit.")
    cursor: Optional[str] = Field(default=None, description="Opaque cursor from the previous search response.")
    max_days_old: Optional[int] = Field(default=None, description="Only postings newer than this many days.")


def _result(status: str, query: dict, postings: list[dict], total: int = 0, error: str = "",
            has_more: bool = False, next_cursor: str | None = None):
    response = {
        "status": status, "query": query, "returned": len(postings), "total_available": total,
        "has_more_pages": has_more, "error": error or None,
        "sample_titles": [p["title"] for p in postings[:3]],
    }
    if next_cursor:
        response["next_cursor"] = next_cursor
    artifact = {"postings": postings, "total": total, "query": query, "error": error or None, "status": status}
    if next_cursor:
        artifact["next_cursor"] = next_cursor
    return json.dumps(response), artifact


def _disk_file(key: tuple) -> Path:
    return Path(settings.jobs_cache_dir) / (hashlib.sha1(repr(key).encode()).hexdigest() + ".json")


def _cache_get(key: tuple) -> dict | None:
    with _cache_lock:
        hit = _cache.get(key)
        if hit and time.time() - hit[0] < settings.jobs_cache_ttl:
            return hit[1]
        _cache.pop(key, None)
    try:
        path = _disk_file(key)
        if path.exists() and time.time() - path.stat().st_mtime < settings.jobs_cache_ttl:
            return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    return None


def _cache_put(key: tuple, value: dict) -> None:
    with _cache_lock:
        _cache[key] = (time.time(), value)
    try:
        path = _disk_file(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")
    except OSError as exc:
        log.warning("could not write JSearch cache file: %s", exc)


def _usage_file() -> Path:
    return Path(settings.jobs_cache_dir) / "_usage_jsearch.json"


def calls_used() -> int:
    """Return the number of live JSearch HTTP requests counted by this local installation."""
    try:
        return int(json.loads(_usage_file().read_text(encoding="utf-8")).get("calls", 0))
    except (OSError, ValueError):
        return 0


def _register_call() -> None:
    """Count one live request, or stop when the configured local safety budget is spent."""
    with _usage_lock:
        used = calls_used()
        limit = settings.jsearch_call_budget
        if limit and used >= limit:
            raise JSearchError(f"local JSearch call budget exhausted ({used}/{limit})", status=429)
        try:
            _usage_file().parent.mkdir(parents=True, exist_ok=True)
            _usage_file().write_text(json.dumps({"calls": used + 1}), encoding="utf-8")
        except OSError as exc:
            log.warning("could not update JSearch call counter: %s", exc)


def _get_client() -> httpx.Client:
    global _client
    with _client_lock:
        if _client is None:
            _client = httpx.Client(timeout=httpx.Timeout(settings.jobs_timeout, connect=5.0))
        return _client


def _headers() -> dict:
    return {"x-api-key": settings.jsearch_api_key}


def _date_posted(max_days_old: Optional[int]) -> str:
    """JSearch only supports fixed windows."""
    if not max_days_old:
        return "all"
    for limit, value in ((1, "today"), (3, "3days"), (7, "week"), (31, "month")):
        if max_days_old <= limit:
            return value
    return "all"


def _http_get(url: str, params: dict) -> dict:
    _register_call()
    try:
        resp = _get_client().get(url, params=params, headers=_headers())
    except (httpx.TimeoutException, httpx.TransportError) as exc:
        raise JSearchError(f"network/timeout error: {exc}", retryable=True) from exc
    if resp.status_code == 200:
        try:
            return resp.json()
        except ValueError as exc:
            raise JSearchError("API returned invalid JSON", retryable=True) from exc
    if resp.status_code in (429, 500, 502, 503, 504):
        raise JSearchError(f"HTTP {resp.status_code} (rate limit, quota or server error)", retryable=True, status=resp.status_code)
    if resp.status_code in (401, 403):
        raise JSearchError("authentication failed: check JSEARCH_API_KEY and the OpenWebNinja account", status=resp.status_code)
    raise JSearchError(f"HTTP {resp.status_code}: {resp.text[:200]}", status=resp.status_code)


@retry(retry=retry_if_exception(lambda e: isinstance(e, JSearchError) and e.retryable),
       stop=stop_after_attempt(3), wait=wait_random_exponential(multiplier=1, max=15), reraise=True)
def _fetch_with_retry(url: str, params: dict) -> dict:
    with _sem:
        return _http_get(url, params)


@tool(args_schema=SearchJobsInput, response_format="content_and_artifact")
def search_jobs(what: str, where: str = "", country: str = "us", page: int = 1,
                num_pages: int = 1, cursor: Optional[str] = None,
                max_days_old: Optional[int] = None) -> tuple[str, dict]:
    """Search real job postings using OpenWebNinja JSearch search-v2.
    Request multiple pages with num_pages (each page costs one credit); use next_cursor as cursor
    to continue a search. Keep page at 1; search-v2 does not use numeric page numbers."""
    country = (country or "").lower().strip()
    query = {"what": what, "where": where, "country": country, "page": page,
             "num_pages": num_pages, "max_days_old": max_days_old}
    if country not in COUNTRIES:
        return _result("error", query, [], error=f"unsupported country '{country}'. Use one of: {sorted(COUNTRIES)}")
    if not (what or "").strip():
        return _result("error", query, [], error="'what' must not be empty")
    if page != 1:
        return _result("error", query, [], error="JSearch search-v2 uses cursor-based pagination; keep page=1 and pass cursor.")
    max_num_pages = min(20, max(1, settings.max_pages_per_query))
    requested_num_pages = int(num_pages)
    if requested_num_pages < 1:
        return _result("error", query, [], error="num_pages must be at least 1")
    num_pages = min(requested_num_pages, max_num_pages)
    query["num_pages"] = num_pages
    if requested_num_pages > num_pages:
        query["num_pages_capped_from"] = requested_num_pages
    if not settings.jsearch_api_key:
        return _result("error", query, [], error="JSEARCH_API_KEY is not configured")

    key = (country, what.lower().strip(), (where or "").lower().strip(),
           int(num_pages), cursor or "", _date_posted(max_days_old))
    payload = _cache_get(key)
    if payload is None:
        q = f"{what.strip()} in {where.strip()}" if (where or "").strip() else what.strip()
        params = {"query": q, "num_pages": int(num_pages), "country": country,
                  "date_posted": _date_posted(max_days_old)}
        if cursor:
            params["cursor"] = cursor
        try:
            payload = _fetch_with_retry(settings.jsearch_base_url.rstrip("/") + settings.jsearch_path, params)
        except JSearchError as exc:
            log.warning("JSearch call failed: %s", exc)
            return _result("error", query, [], error=str(exc))
        _cache_put(key, payload)

    data = payload.get("data")
    if isinstance(data, dict):
        rows = data.get("jobs") or []
        next_cursor = data.get("cursor")
    elif isinstance(data, list):
        rows = data
        next_cursor = None
    else:
        rows = []
        next_cursor = None
    postings = [compact_jsearch_posting(r) for r in rows if isinstance(r, dict)]
    return _result("ok", query, postings, total=0, has_more=bool(next_cursor), next_cursor=next_cursor)
