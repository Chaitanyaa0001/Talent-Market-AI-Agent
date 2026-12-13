from datetime import datetime, timezone

from scout.analysis.insights import confidence_for
from scout.analysis.postings import compact_jsearch_posting, dedupe, is_relevant
from scout.analysis.salary import annualize
from scout.analysis.skills import canonicalize, count_skills, extract_skills_lexicon
from scout.analysis.stats import summarize
from scout.nodes.clarify import pair_answers
from scout.routing import route_after_assess, route_after_fetch


def test_salary_annual_inr_kept_as_is():
    a = annualize(600000, 900000, "INR")
    assert a and a.mid == 750000 and a.period_used == "year" and not a.inferred


def test_salary_hourly_usd_annualised():
    a = annualize(30, 40, "USD")
    assert a and a.period_used == "hour" and a.mid == 35 * 2080 and a.inferred


def test_salary_monthly_inr_annualised():
    a = annualize(50000, 60000, "INR")
    assert a and a.period_used == "month" and a.mid == 55000 * 12


def test_salary_hint_respected_only_when_plausible():
    assert annualize(80000, 90000, "USD", hint="hour").period_used == "year"  # 80k/hour is absurd
    assert annualize(45, 55, "USD", hint="hour").period_used == "hour"


def test_salary_missing_and_outliers():
    assert annualize(None, None, "USD") is None
    assert annualize(0, 0, "USD") is None
    assert annualize(1, 2, "USD") is None
    # ambiguous magnitude must not crash: 900-1000 USD is read as a monthly figure and flagged as inferred
    ambiguous = annualize(900, 1000, "USD")
    assert ambiguous and ambiguous.period_used == "month" and ambiguous.inferred and ambiguous.mid == 950 * 12


def test_single_sided_salary():
    assert annualize(500000, None, "INR").mid == 500000


def test_skills_variants_merge_and_count_once_per_posting():
    assert canonicalize("Postgres") == canonicalize("PostgreSQL") == "PostgreSQL"
    assert canonicalize("power bi") == canonicalize("PowerBI") == "Power BI"
    counts = count_skills([["Postgres", "PostgreSQL", "postgres"], ["PostgreSQL"], ["Python"]])
    assert counts["PostgreSQL"] == 2 and counts["Python"] == 1  # 2 postings, not 4 mentions


def test_skills_junk_filtered():
    assert canonicalize("experience") is None and canonicalize("") is None and canonicalize("123") is None


def test_lexicon_fallback_no_false_positives():
    found = extract_skills_lexicon("Strong SQL and Python; we use MySQL. Rest of the team uses JavaScript.")
    assert {"SQL", "Python", "MySQL", "JavaScript"} <= set(found)
    assert "REST APIs" not in found and "Java" not in found


def test_stats():
    s = summarize([1, 2, 3, 4, 5, 6, 7, 8])
    assert s["median"] == 4.5 and s["p25"] < s["median"] < s["p75"]
    assert summarize([]) is None
    assert summarize([5])["p25"] == 5


def test_dedupe_by_id_and_fingerprint():
    a = {"id": "1", "title": "Data Analyst", "company": "Acme", "location": "X"}
    b = {"id": "1", "title": "Other", "company": "Z", "location": "Y"}
    c = {"id": "2", "title": "Data  Analyst", "company": "ACME", "location": "x"}
    d = {"id": "3", "title": "Data Analyst", "company": "", "location": "x"}
    e = {"id": "4", "title": "Data Analyst", "company": "", "location": "x"}
    out, removed = dedupe([a, b, c, d, e])
    assert [p["id"] for p in out] == ["1", "3", "4"] and removed == 2


def test_relevance():
    v = ["Data Analyst"]
    assert is_relevant("Senior Data Analyst - Marketing", v)
    assert is_relevant("Data Analysts", v)
    assert not is_relevant("Head Chef", v) and not is_relevant("Data Engineer", v)


def test_compact_jsearch_strips_html_and_handles_odd_shapes():
    p = compact_jsearch_posting({"job_id": 5, "job_title": "<strong>Data</strong> Analyst",
                                 "job_description": "a &amp; b", "employer_name": None,
                                 "job_min_salary": "x", "job_salary_is_predicted": True})
    assert p["title"] == "Data Analyst" and p["description"] == "a & b" and p["salary_min"] is None


def test_confidence_thresholds():
    assert (confidence_for(30), confidence_for(29), confidence_for(10), confidence_for(9)) == ("High", "Medium", "Medium", "Low")


def test_pair_answers_shapes():
    qs = ["a?", "b?"]
    assert [x["answer"] for x in pair_answers(qs, ["x", "y"], 1)] == ["x", "y"]
    assert [x["answer"] for x in pair_answers(qs, {"a?": "x", "2": "y"}, 1)] == ["x", "y"]
    assert pair_answers(qs, "one blob", 1)[0]["answer"] == "one blob"
    assert [x["answer"] for x in pair_answers(qs, ["only"], 1)] == ["only", ""]


def test_routing_decisions():
    assert route_after_assess({"needs_clarification": True}) == "clarify"
    assert route_after_assess({"needs_clarification": False}) == "plan_search"
    assert route_after_assess({"abort_reason": "x"}) == "write_brief"
    few = {"postings": [{}] * 3}
    assert route_after_fetch({**few, "retry_count": 0}) == "broaden_search"
    assert route_after_fetch({**few, "retry_count": 2}) == "dispatch_analysis"
    assert route_after_fetch({**few, "retry_count": 0, "fetch_error": "down"}) == "dispatch_analysis"
    assert route_after_fetch({"postings": [{}] * 25, "retry_count": 0}) == "dispatch_analysis"


def test_dedupe_keeps_distinct_openings_but_removes_reposts():
    base = {"title": "Data Analyst", "company": "Acme", "location": "Pune"}
    openings = [{**base, "id": "a", "description": "Team A builds dashboards"},
                {**base, "id": "b", "description": "Team B owns finance reporting"},
                {**base, "id": "c", "description": "Team A builds dashboards"}]  # repost of a
    out, removed = dedupe(openings)
    assert [p["id"] for p in out] == ["a", "b"] and removed == 1


def test_grounding_check_accepts_real_numbers_and_rejects_invented_ones():
    from scout.analysis.grounding import ungrounded_numbers
    m = {"demand": {"relevant_postings": 87, "top": [{"postings": 12, "share": 0.138}]},
         "compensation": {"median": 750000, "p25": 600000, "disclosed_share": 0.4}}
    ok = "87 relevant postings; median INR 750,000 (about 750k), 40% disclose pay, 13.8% mention it, top 3 employers in 2026."
    assert ungrounded_numbers(ok, m) == []
    assert ungrounded_numbers("There are 1,200 postings", m) == ["1,200"]
    assert ungrounded_numbers("pay is 9 lakh", m) == ["9 lakh"]
    assert ungrounded_numbers("median is 7.5 lakh", m) == []          # 7.5 lakh == 750,000
