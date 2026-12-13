"""Builds the StateGraph.

    START -> intake -> assess_request --(unclear)--> clarify [interrupt] -> assess_request
                              |(clear)
                              v
                         plan_search --(optional)--> plan_approval [interrupt]
                              v                              |
                        fetch_postings <---------------------+
                              |  too few & retries left --> broaden_search --> fetch_postings
                              v  enough / retries used up
                      dispatch_analysis --Send x N--> analyse_batch --> merge_analysis
                              |(no postings)------------------------------^
                                                                           v
                                                                      write_brief -> END
"""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from .nodes import (analyse_batch, assess_request, broaden_search, clarify, dispatch_analysis, fetch_postings,
                    intake, merge_analysis, plan_approval, plan_search, write_brief)
from .routing import fan_out_batches, route_after_assess, route_after_fetch, route_after_plan
from .state import ScoutState


def build_graph(checkpointer=None):
    g = StateGraph(ScoutState)
    for name, fn in [("intake", intake), ("assess_request", assess_request), ("clarify", clarify),
                     ("plan_search", plan_search), ("plan_approval", plan_approval),
                     ("fetch_postings", fetch_postings), ("broaden_search", broaden_search),
                     ("dispatch_analysis", dispatch_analysis), ("analyse_batch", analyse_batch),
                     ("merge_analysis", merge_analysis), ("write_brief", write_brief)]:
        g.add_node(name, fn)

    g.add_edge(START, "intake")
    g.add_edge("intake", "assess_request")
    g.add_conditional_edges("assess_request", route_after_assess,
                            {"clarify": "clarify", "plan_search": "plan_search", "write_brief": "write_brief"})
    g.add_edge("clarify", "assess_request")  # resume, then re-check clarity with the answers
    g.add_conditional_edges("plan_search", route_after_plan,
                            {"plan_approval": "plan_approval", "fetch_postings": "fetch_postings"})
    g.add_edge("plan_approval", "fetch_postings")
    g.add_conditional_edges("fetch_postings", route_after_fetch,
                            {"broaden_search": "broaden_search", "dispatch_analysis": "dispatch_analysis"})
    g.add_edge("broaden_search", "fetch_postings")
    g.add_conditional_edges("dispatch_analysis", fan_out_batches, ["analyse_batch", "merge_analysis"])
    g.add_edge("analyse_batch", "merge_analysis")
    g.add_edge("merge_analysis", "write_brief")
    g.add_edge("write_brief", END)
    return g.compile(checkpointer=checkpointer)
