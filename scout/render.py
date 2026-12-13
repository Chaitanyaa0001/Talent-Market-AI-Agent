"""Render the MarketBrief as readable Markdown."""
from __future__ import annotations

from .analysis.insights import money
from .config import settings
from .schemas import MarketBrief


def render_markdown(b: MarketBrief) -> str:
    out = [f"# Talent Market Brief: {b.role}, {b.location}", "",
           f"_Generated {b.generated_at} | Market: {b.country.upper()} | Currency: {b.currency}_", "",
           "## Summary", b.summary, "", f"## Hiring outlook: **{b.hiring_outlook.rating}**", b.hiring_outlook.reason, "",
           "## Insights", "", "| Category | Finding | Confidence | Postings |", "|---|---|---|---|"]
    for i in b.insights:
        out.append(f"| {i.category} | {i.finding.replace('|', '/')} | {i.confidence} | {i.postings_count} |")
    if not b.insights:
        out.append("| - | No insights: no relevant postings were found. | Low | 0 |")

    r = b.recommendations
    out += ["", "## Recommendations", f"- **Suggested job title:** {r.job_title}"]
    if r.salary_band:
        s = r.salary_band
        out.append(f"- **Salary band (middle 50%):** {money(s.low, s.currency)} to {money(s.high, s.currency)} per {s.period} "
                   f"(median {money(s.median, s.currency)}, from {s.based_on_postings} postings)")
    else:
        out.append(f"- **Salary band:** not available. {r.note}")
    out.append("- **Skills to lead the job description with:** " + (", ".join(r.top_skills) if r.top_skills else "n/a"))
    if r.note and r.salary_band:
        out.append(f"- Note: {r.note}")

    n = b.run_notes
    out += ["", "## Run notes", f"- Postings analysed: **{n.postings_analysed}** (raw fetched: {n.postings_fetched_raw}; "
                                f"search retries used: {n.search_retries_used})"]
    if n.questions_and_answers:
        out.append("- Clarifying questions and answers:")
        out += [f"  - Q: {q.question}  \n    A: {q.answer or '(no answer)'}" for q in n.questions_and_answers]
    else:
        out.append("- Clarifying questions: none (request was clear)")
    if n.assumptions:
        out.append("- Assumptions:")
        out += [f"  - {a}" for a in n.assumptions]
    if n.warnings:
        out.append("- Warnings:")
        out += [f"  - {w}" for w in n.warnings]
    hi, med = settings.conf_high, settings.conf_medium
    out.append(f"- Confidence tags: High >= {hi} postings, Medium {med}-{hi - 1}, Low < {med} "
               "(pay insights drop one level if under 20% of postings disclose pay).")
    return "\n".join(out) + "\n"
