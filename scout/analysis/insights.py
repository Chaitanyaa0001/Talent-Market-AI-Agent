"""Turn computed metrics into tagged insights, recommendations and a fallback outlook."""
from __future__ import annotations

from ..config import settings
from ..schemas import Confidence, Insight, Recommendations, SalaryBand


def confidence_for(n: int) -> Confidence:
    """High: >= conf_high postings (default 30). Medium: >= conf_medium (default 10). Low: fewer.
    Rationale: with <10 postings one employer's ad run can dominate any statistic; 30 is the usual
    rule-of-thumb floor for a stable median and for percentage shares to be meaningful."""
    if n >= settings.conf_high:
        return "High"
    if n >= settings.conf_medium:
        return "Medium"
    return "Low"


def _downgrade(c: Confidence) -> Confidence:
    return {"High": "Medium", "Medium": "Low", "Low": "Low"}[c]


def money(value: float | None, currency: str) -> str:
    return "n/a" if value is None else f"{currency} {value:,.0f}"


def build_insights(m: dict) -> list[Insight]:
    d, c, s, sen, ev = m["demand"], m["compensation"], m["skills"], m["seniority"], m["evidence"]
    cur, n = m["currency"], d["relevant_postings"]
    out: list[Insight] = []
    if n == 0:
        return out

    reported = f" The provider reports about {d['market_total_reported']:,} matching listings overall." if d["market_total_reported"] else ""
    out.append(Insight(category="demand", postings_count=n, confidence=confidence_for(n), evidence_ids=ev["postings"],
                       finding=f"{n} relevant postings across {d['distinct_employers']} distinct employers.{reported}"))

    if d["postings_with_date"]:
        k = d["postings_with_date"]
        out.append(Insight(category="recency", postings_count=k, confidence=confidence_for(k), evidence_ids=ev["postings"],
                           finding=(f"{d['posted_last_7d']} of {k} dated postings are from the last 7 days, "
                                    f"{d['posted_last_30d']} from the last 30; median age {d['median_age_days']} days.")))

    if d["top_employers"]:
        k = d["postings_with_employer"]
        top = ", ".join(f"{e['name']} ({e['postings']})" for e in d["top_employers"][:5])
        out.append(Insight(category="employers", postings_count=k, confidence=confidence_for(k), evidence_ids=ev["employers"],
                           finding=f"Top hiring employers: {top}."))

    if c["postings_used"]:
        k = c["postings_used"]
        conf = confidence_for(k)
        if c["disclosed_share"] < 0.2:
            conf = _downgrade(conf)  # pay is disclosed by few employers, so the sample may be biased
        out.append(Insight(category="compensation", postings_count=k, confidence=conf, evidence_ids=ev["salary"],
                           finding=(f"Median pay {money(c['median'], cur)}/year; middle 50% between "
                                    f"{money(c['p25'], cur)} and {money(c['p75'], cur)}. "
                                    f"{c['disclosed_postings']} of {n} postings ({c['disclosed_share']:.0%}) disclose pay.")))
    else:
        out.append(Insight(category="compensation", postings_count=n, confidence="Low", evidence_ids=[],
                           finding=(f"No usable employer-disclosed pay in {n} postings "
                                    f"({c['predicted_excluded']} carried only provider-estimated salary, which is excluded).")))

    if s["top"]:
        k = s["postings_with_skills"]
        top = ", ".join(f"{x['skill']} ({x['postings']}, {x['share']:.0%})" for x in s["top"][:6])
        out.append(Insight(category="skills", postings_count=k, confidence=confidence_for(k),
                           evidence_ids=ev["skills"].get(s["top"][0]["skill"], []),
                           finding=f"Most requested skills (each counted once per posting): {top}."))

    if sen["postings_with_level"]:
        k = sen["postings_with_level"]
        dist = ", ".join(f"{lvl}: {cnt}" for lvl, cnt in sorted(sen["distribution"].items(), key=lambda x: -x[1])
                         if lvl != "unspecified")
        out.append(Insight(category="seniority", postings_count=k, confidence=confidence_for(k), evidence_ids=ev["postings"],
                           finding=f"Seniority mix where stated: {dist}."))
    return out


def build_recommendations(m: dict, title: str) -> Recommendations:
    c, s, n = m["compensation"], m["skills"], m["demand"]["relevant_postings"]
    band = None
    note = ""
    if c["postings_used"] >= 3 and c["p25"] is not None:
        band = SalaryBand(low=round(c["p25"], -3), high=round(c["p75"], -3), median=round(c["median"], -3),
                          currency=m["currency"], based_on_postings=c["postings_used"])
    elif c["postings_used"]:
        note = f"Salary band withheld: only {c['postings_used']} posting(s) disclose usable pay."
    else:
        note = "No salary band: no usable disclosed pay in the postings."
    strong = [x["skill"] for x in s["top"] if x["share"] >= 0.2][:8]
    top_skills = strong or [x["skill"] for x in s["top"][:5]]
    if n == 0:
        note = "No relevant postings were found, so no data-backed recommendation can be made."
    return Recommendations(job_title=title, salary_band=band, top_skills=top_skills, note=note)


def heuristic_outlook(m: dict) -> tuple[str, str]:
    """Deterministic fallback used only if the LLM cannot produce the outlook."""
    d = m["demand"]
    n, employers = d["relevant_postings"], d["distinct_employers"]
    if n < settings.conf_medium:
        return "Hard to fill", f"Only {n} matching postings were found, so visible demand is thin and the evidence is limited."
    breadth = employers / n if n else 0
    recent = (d["posted_last_30d"] / d["postings_with_date"]) if d["postings_with_date"] else 0
    if n >= 100 and breadth >= 0.4 and recent >= 0.6:
        return "Competitive", f"{n} postings from {employers} employers, mostly recent: many employers are chasing the same profile."
    if n >= settings.conf_high:
        return "Favourable", f"{n} postings across {employers} employers suggests an active but broad market."
    return "Competitive", f"{n} postings from {employers} employers; moderate demand."
