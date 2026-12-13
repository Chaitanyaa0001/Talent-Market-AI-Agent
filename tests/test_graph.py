"""End-to-end tests of the real graph with a fake LLM and JSearch API payloads."""
from langgraph.types import Command

from scout.config import settings
from scout.schemas import MarketBrief
from scout.tools import jsearch
from tests.conftest import FakeJSearch, cfg


def _interrupts(graph, c):
    snap = graph.get_state(c)
    return snap, [i.value for t in snap.tasks for i in t.interrupts]


def test_clear_request_goes_straight_through(graph, fake_api, install_llm):
    install_llm(tool_pages=5)
    c = cfg()
    out = graph.invoke({"role": "Data Analyst", "location": "Bangalore"}, c)
    snap, ints = _interrupts(graph, c)
    assert not ints and not snap.next                       # no pause
    brief = MarketBrief.model_validate(out["brief"])        # output validates against the Pydantic schema
    assert brief.run_notes.questions_and_answers == []
    assert brief.currency == "INR" and brief.country == "in"
    assert brief.run_notes.postings_analysed == 100         # 2 title variants x 5 pages x 10 postings
    assert brief.run_notes.search_retries_used == 0
    assert brief.hiring_outlook.rating == "Competitive"
    assert "# Talent Market Brief" in out["brief_markdown"]
    # Pay statistics use only explicitly reported salary values.
    comp = brief.metrics["compensation"]
    assert comp["predicted_excluded"] > 0 and comp["median"] == 750000
    # skills: variants merged, counted once per posting, ALL postings covered (fallback filled the omitted id)
    top = {s["skill"]: s["postings"] for s in brief.metrics["skills"]["top"]}
    assert top["PostgreSQL"] == 100 and top["Python"] == 100 and top["Power BI"] == 100
    assert all(i.confidence == "High" for i in brief.insights if i.category in ("demand", "skills"))


def test_ambiguous_request_pauses_and_resumes_same_thread(graph, fake_api, install_llm):
    install_llm(ambiguous_until_answered=True, tool_pages=2)
    c = cfg()
    graph.invoke({"role": "Engineer", "location": "Texas"}, c)
    snap, ints = _interrupts(graph, c)
    assert snap.next == ("clarify",) and ints[0]["type"] == "clarification"
    assert ints[0]["questions"] == ["Which type of engineer are you hiring for (e.g. software, civil, or mechanical)?"]
    assert "brief" not in snap.values                       # nothing produced before the answers
    out = graph.invoke(Command(resume=["Software engineer", "Austin"]), c)  # resume on the SAME thread
    brief = MarketBrief.model_validate(out["brief"])
    qa = brief.run_notes.questions_and_answers
    assert [x.answer for x in qa] == ["Software engineer"]
    assert brief.country == "us" and brief.currency == "USD"
    assert "Interpreted as software engineering in Austin." in brief.run_notes.assumptions
    assert all(call["query"].startswith(("Software Engineer", "Software Developer")) for call in fake_api.calls)


def test_ambiguous_engineer_still_pauses_when_llm_is_unavailable(graph, fake_api, install_llm):
    install_llm(fail_all=True)
    c = cfg()
    graph.invoke({"role": "Engineer", "location": "Texas"}, c)
    _, interrupts = _interrupts(graph, c)
    assert interrupts[0]["questions"][0].startswith("Which type of engineer")
    out = graph.invoke(Command(resume=["software"]), c)
    assert out["brief"]["role"] == "Software Engineer"
    assert out["search_plan"]["title_variants"] == ["Software Engineer"]


def test_vague_answers_do_not_loop_forever(graph, fake_api, install_llm, monkeypatch):
    fake = install_llm(ambiguous_until_answered=True)
    # an LLM that is never satisfied: always asks again
    from scout import llm
    from scout.schemas import ClarityAssessment
    orig = fake.structured_call
    def stubborn(schema, messages, **kw):
        if schema is ClarityAssessment:
            return ClarityAssessment(is_clear=False, normalized_role="Engineer", normalized_location="Texas",
                                     country="us", questions=["Which engineer?"])
        return orig(schema, messages, **kw)
    monkeypatch.setattr(llm, "structured_call", stubborn)
    c = cfg()
    graph.invoke({"role": "Engineer", "location": "Texas"}, c)
    graph.invoke(Command(resume="idk"), c)                   # round 1 answered vaguely -> asked again
    snap, ints = _interrupts(graph, c)
    assert ints and ints[0]["round"] == 2
    out = graph.invoke(Command(resume="whatever"), c)        # round 2 -> forced to proceed
    assert "brief" in out
    assert any("still ambiguous" in a for a in out["brief"]["run_notes"]["assumptions"])


def test_missing_role_is_asked_without_llm(graph, fake_api, install_llm):
    install_llm()
    c = cfg()
    graph.invoke({"role": "  ", "location": "Pune"}, c)
    _, ints = _interrupts(graph, c)
    assert ints[0]["questions"] == ["What job title or role are you hiring for?"]


def test_too_few_postings_broadens_at_most_twice_then_continues(graph, monkeypatch, install_llm):
    api = FakeJSearch(total=5)
    monkeypatch.setattr(jsearch, "_fetch_with_retry", api)
    install_llm()
    # make every tool round re-issue calls so each retry actually fetches
    from scout import llm
    from langchain_core.messages import AIMessage
    state = {"n": 0}
    def calls(tools, messages):
        state["n"] += 1
        if state["n"] % 2 == 0:
            return AIMessage(content="done")
        return AIMessage(content="", tool_calls=[{"name": "search_jobs", "id": f"x{state['n']}", "type": "tool_call",
                                                  "args": {"what": "Data Analyst", "where": "Bangalore", "country": "in", "page": 1}}])
    monkeypatch.setattr(llm, "invoke_with_tools", calls)
    c = cfg()
    out = graph.invoke({"role": "Data Analyst", "location": "Bangalore"}, c)
    brief = out["brief"]
    assert brief["run_notes"]["search_retries_used"] == settings.max_retries == 2
    assert brief["run_notes"]["postings_analysed"] == 5
    assert any("directional" in w for w in brief["run_notes"]["warnings"])
    assert any("Retry 1" in a for a in brief["run_notes"]["assumptions"])
    assert any("Karnataka" in a for a in brief["run_notes"]["assumptions"])   # retry 2 widened location
    assert all(i["confidence"] == "Low" for i in brief["insights"] if i["category"] == "demand")


def test_over_200_postings_are_batched_in_parallel(graph, monkeypatch, install_llm):
    api = FakeJSearch(total=250)
    monkeypatch.setattr(jsearch, "_fetch_with_retry", api)
    monkeypatch.setattr(settings, "max_pages_per_query", 5)
    fake = install_llm(tool_pages=5, title_variants=[
        "Data Analyst", "Business Data Analyst", "Data Analytics Analyst", "BI Data Analyst", "Data Analyst Specialist"])
    c = cfg()
    out = graph.invoke({"role": "Data Analyst", "location": "Bangalore"}, c)
    assert out["brief"]["run_notes"]["postings_analysed"] == 250
    assert fake.extract_calls == 7                           # ceil(250 / 40) parallel batches
    assert len(out["batch_results"]) == 7


def test_irrelevant_and_duplicate_postings_are_dropped(graph, monkeypatch, install_llm):
    api = FakeJSearch(total=60, titles=["Data Analyst", "Head Chef"])
    monkeypatch.setattr(jsearch, "_fetch_with_retry", api)
    install_llm(tool_pages=3)
    out = graph.invoke({"role": "Data Analyst", "location": "Bangalore"}, cfg())
    assert out["brief"]["run_notes"]["postings_analysed"] == 30  # chefs removed
    assert all("Chef" not in p["title"] for p in out["postings"])


def test_api_down_completes_with_warning_and_no_retry_storm(graph, monkeypatch, install_llm):
    def boom(url, params):
        raise jsearch.JSearchError("HTTP 429 (rate limit)", retryable=False, status=429)
    monkeypatch.setattr(jsearch, "_fetch_with_retry", boom)
    install_llm()
    out = graph.invoke({"role": "Data Analyst", "location": "Bangalore"}, cfg())
    b = out["brief"]
    assert b["run_notes"]["postings_analysed"] == 0 and b["run_notes"]["search_retries_used"] == 0
    assert any("jobs-API calls failed" in w for w in b["run_notes"]["warnings"])
    assert b["hiring_outlook"]["rating"] in ("Favourable", "Competitive", "Hard to fill")


def test_full_llm_outage_still_produces_a_valid_brief(graph, fake_api, install_llm):
    install_llm(fail_all=True)
    out = graph.invoke({"role": "Data Analyst", "location": "Bangalore"}, cfg())
    brief = MarketBrief.model_validate(out["brief"])
    assert brief.run_notes.postings_analysed > 0              # deterministic fetch + lexicon + rule-based outlook
    assert "rule-based" in brief.hiring_outlook.reason
    assert any("unavailable" in a or "keyword" in a for a in brief.run_notes.assumptions)


def test_extraction_failure_falls_back_to_lexicon(graph, fake_api, install_llm):
    install_llm(fail_extraction=True, tool_pages=1)
    out = graph.invoke({"role": "Data Analyst", "location": "Bangalore"}, cfg())
    top = {s["skill"] for s in out["brief"]["metrics"]["skills"]["top"]}
    assert {"Python", "PostgreSQL", "Power BI"} <= top


def test_second_pause_plan_approval_with_edit(graph, fake_api, install_llm):
    install_llm()
    c = cfg()
    graph.invoke({"role": "Data Analyst", "location": "Bangalore", "require_plan_approval": True}, c)
    snap, ints = _interrupts(graph, c)
    assert snap.next == ("plan_approval",) and ints[0]["type"] == "plan_approval"
    out = graph.invoke(Command(resume={"title_variants": ["Data Analyst"], "target_postings": 50}), c)
    assert out["search_plan"]["target_postings"] == 50
    assert "The user edited the search plan before fetching." in out["brief"]["run_notes"]["assumptions"]


def test_currency_mismatch_is_disclosed(graph, fake_api, install_llm):
    install_llm()
    out = graph.invoke({"role": "Data Analyst", "location": "Bangalore", "details": {"currency": "usd"}}, cfg())
    assert any("no FX conversion" in a for a in out["brief"]["run_notes"]["assumptions"])


def test_narrative_with_invented_numbers_is_rejected_and_replaced(graph, fake_api, install_llm):
    fake = install_llm(bad_narrative=True)
    out = graph.invoke({"role": "Data Analyst", "location": "Bangalore"}, cfg())
    b = out["brief"]
    assert fake.narrative_calls == 2                               # one retry with feedback, then give up
    assert "987,654" not in b["summary"] and "rule-based" in b["hiring_outlook"]["reason"]
    assert any("do not appear in the computed metrics" in w for w in b["run_notes"]["warnings"])
