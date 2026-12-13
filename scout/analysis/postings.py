"""Posting cleaning, deduplication, relevance filtering and age maths."""
from __future__ import annotations

import html
import re
from datetime import datetime, timezone
from difflib import SequenceMatcher
from typing import Any

_TAG = re.compile(r"<[^>]+>")
_WS = re.compile(r"\s+")
_STOP = {"a", "an", "the", "of", "and", "for", "in", "at", "to", "&", "-", "–", "/"}


def _clean(text: Any) -> str:
    return _WS.sub(" ", html.unescape(_TAG.sub(" ", str(text or "")))).strip()


def _num(value: Any) -> float | None:
    try:
        return float(value) if value not in (None, "") else None
    except (TypeError, ValueError):
        return None


_PERIODS = {"year": "year", "yearly": "year", "annual": "year", "annually": "year", "month": "month", "monthly": "month",
            "week": "week", "weekly": "week", "day": "day", "daily": "day", "hour": "hour", "hourly": "hour"}


def compact_jsearch_posting(raw: dict) -> dict:
    """Reduce an OpenWebNinja JSearch result to the fields used by the agent."""
    city, state = raw.get("job_city"), raw.get("job_state")
    location = raw.get("job_location") or ", ".join(x for x in (city, state) if x)
    period = _PERIODS.get(str(raw.get("job_salary_period") or "").strip().lower())
    return {
        "id": str(raw.get("job_id", "")),
        "title": _clean(raw.get("job_title")),
        "company": _clean(raw.get("employer_name")),
        "location": _clean(location),
        "description": _clean(raw.get("job_description"))[:3000],
        "created": raw.get("job_posted_at_datetime_utc"),
        "url": raw.get("job_apply_link"),
        "salary_min": _num(raw.get("job_min_salary")),
        "salary_max": _num(raw.get("job_max_salary")),
        "salary_is_predicted": bool(raw.get("job_salary_is_predicted", False)),
        "salary_period": period,
        "salary_currency": (str(raw.get("job_salary_currency") or "").upper() or None),
        "contract_time": raw.get("job_employment_type"),
        "contract_type": None,
        "category": "",
    }


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def dedupe(postings: list[dict]) -> tuple[list[dict], int]:
    """Remove duplicates by posting id and by a content fingerprint.

    The fingerprint is (title, company, location, start of description): several genuinely distinct
    openings at one employer in one city keep different descriptions, while reposts of the same ad
    (a common source of inflated counts on job aggregators) share the same text.
    """
    seen_ids: set[str] = set()
    seen_fp: set[tuple[str, str, str, str]] = set()
    out: list[dict] = []
    for p in postings:
        pid = p.get("id") or ""
        fp = (_norm(p.get("title", "")), _norm(p.get("company", "")), _norm(p.get("location", "")),
              _norm(p.get("description", ""))[:150])
        if pid and pid in seen_ids:
            continue
        if fp[1] and fp in seen_fp:  # fingerprint only trusted when a company name exists
            continue
        if pid:
            seen_ids.add(pid)
        seen_fp.add(fp)
        out.append(p)
    return out, len(postings) - len(out)


def _tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9+#.]+", (text or "").lower()) if t not in _STOP]


def is_relevant(title: str, variants: list[str], threshold: float = 0.8) -> bool:
    """A posting is relevant if its title contains all words of any title variant, or is very similar."""
    title_tokens = _tokens(title)
    if not title_tokens:
        return False
    title_set, title_norm = set(title_tokens), " ".join(title_tokens)
    for variant in variants:
        v_tokens = _tokens(variant)
        if not v_tokens:
            continue
        if set(v_tokens) <= title_set:
            return True
        if SequenceMatcher(None, " ".join(v_tokens), title_norm).ratio() >= threshold:
            return True
    return False


def age_days(created: str | None, now: datetime | None = None) -> float | None:
    if not created:
        return None
    try:
        dt = datetime.fromisoformat(str(created).replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    now = now or datetime.now(timezone.utc)
    return max((now - dt).total_seconds() / 86400.0, 0.0)
