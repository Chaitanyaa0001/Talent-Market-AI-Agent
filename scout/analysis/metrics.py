"""Compute every number in the brief from postings + per-posting LLM extractions. No LLM here."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone

from ..config import settings
from . import stats
from .postings import age_days
from .salary import annualize
from .skills import canonical_set, count_skills


def compute_metrics(postings: list[dict], extractions: dict[str, dict], *, currency: str,
                    market_total: int = 0, now: datetime | None = None) -> dict:
    now = now or datetime.now(timezone.utc)
    n = len(postings)
    ext = {p["id"]: extractions.get(p["id"], {}) for p in postings}

    # ---- Demand & volume ---------------------------------------------------------------
    ages = [a for a in (age_days(p.get("created"), now) for p in postings) if a is not None]
    employers = Counter(p["company"] for p in postings if p.get("company"))
    demand = {
        "relevant_postings": n,
        "market_total_reported": market_total,
        "postings_with_date": len(ages),
        "posted_last_7d": sum(1 for a in ages if a <= 7),
        "posted_last_14d": sum(1 for a in ages if a <= 14),
        "posted_last_30d": sum(1 for a in ages if a <= 30),
        "median_age_days": round(stats.summarize(ages)["median"], 1) if ages else None,
        "postings_with_employer": sum(employers.values()),
        "distinct_employers": len(employers),
        "top_employers": [{"name": k, "postings": v} for k, v in employers.most_common(10)],
    }

    # ---- Compensation --------------------------------------------------------------------
    annual: list[float] = []
    salary_ids: list[str] = []
    disclosed = predicted_excluded = inferred = outliers = currency_mismatch = 0
    for p in postings:
        has_pay = p.get("salary_min") is not None or p.get("salary_max") is not None
        if not has_pay:
            continue
        if p.get("salary_is_predicted"):
            predicted_excluded += 1  # Provider estimate, not employer-disclosed pay
            continue
        quoted = p.get("salary_currency")
        if quoted and quoted != currency:
            currency_mismatch += 1  # quoted in another currency: never mix currencies in one median
            continue
        disclosed += 1
        hint = p.get("salary_period") or ext[p["id"]].get("pay_period_hint")  # provider's explicit period wins
        a = annualize(p.get("salary_min"), p.get("salary_max"), currency, hint)
        if a is None:
            outliers += 1
            continue
        inferred += 1 if (a.inferred and not p.get("salary_period")) else 0  # explicit provider periods are not guesses
        annual.append(a.mid)
        salary_ids.append(p["id"])
    summary = stats.summarize(annual)
    compensation = {
        "currency": currency, "period": "year",
        "disclosed_postings": disclosed,
        "disclosed_share": stats.share(disclosed, n),
        "predicted_excluded": predicted_excluded,
        "postings_used": len(annual),
        "period_inferred_count": inferred,
        "outliers_dropped": outliers,
        "currency_mismatch_dropped": currency_mismatch,
        "median": summary["median"] if summary else None,
        "p25": summary["p25"] if summary else None,
        "p75": summary["p75"] if summary else None,
        "min": summary["min"] if summary else None,
        "max": summary["max"] if summary else None,
    }

    # ---- Skills (counted once per posting, variants merged) ----------------------------------
    per_posting = [ext[p["id"]].get("skills", []) for p in postings]
    counter = count_skills(per_posting)
    with_skills = sum(1 for s in per_posting if canonical_set(s))
    skill_ids: dict[str, list[str]] = {}
    top_names = {k for k, _ in counter.most_common(15)}
    for p in postings:
        for skill in canonical_set(ext[p["id"]].get("skills", [])):
            if skill in top_names:
                skill_ids.setdefault(skill, []).append(p["id"])
    skills = {
        "postings_with_skills": with_skills,
        "unique_skills": len(counter),
        "top": [{"skill": k, "postings": v, "share": stats.share(v, n)} for k, v in counter.most_common(15)],
    }

    # ---- Seniority mix -----------------------------------------------------------------------
    seniority_counts = Counter(ext[p["id"]].get("seniority", "unspecified") for p in postings)
    known = sum(v for k, v in seniority_counts.items() if k != "unspecified")
    seniority = {"postings_with_level": known, "distribution": dict(seniority_counts)}

    return {
        "currency": currency,
        "demand": demand,
        "compensation": compensation,
        "skills": skills,
        "seniority": seniority,
        "evidence": {
            "postings": [p["id"] for p in postings[:5]],
            "salary": salary_ids[:5],
            "skills": {k: v[:5] for k, v in skill_ids.items()},
            "employers": [p["id"] for p in postings if p.get("company")][:5],
        },
        "thresholds": {"high": settings.conf_high, "medium": settings.conf_medium},
    }


def empty_metrics(currency: str) -> dict:
    return compute_metrics([], {}, currency=currency)
