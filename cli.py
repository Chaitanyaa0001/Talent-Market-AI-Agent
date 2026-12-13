"""Command-line runner. Demonstrates the pause: it prints the agent's questions, reads your answers,
and resumes the SAME thread with Command(resume=...).

Examples:
  python cli.py --role "Data Analyst" --location "Bangalore" --save samples/01_clear_data_analyst_bangalore
  python cli.py --role "Engineer" --location "Texas" --save samples/02_ambiguous_engineer_texas
  python cli.py --role "Data Analyst" --location "Bangalore" --approve-plan
"""
from __future__ import annotations

import argparse
import json
import logging
import sys

from scout.output import save_run
from scout.runner import RunStatus, resume_run, start_run


def _ask_clarifications(payload: dict) -> list[str]:
    print(f"\nThe agent needs a few details (round {payload.get('round', 1)}):")
    answers = []
    for i, q in enumerate(payload["questions"], 1):
        answers.append(input(f"  {i}. {q}\n     > ").strip())
    return answers


def _ask_plan_approval(payload: dict):
    print("\nProposed search plan:\n" + json.dumps(payload["plan"], indent=2))
    raw = input("Press Enter to approve, or paste a JSON object with edited fields:\n> ").strip()
    return True if not raw else json.loads(raw)


def main() -> int:
    ap = argparse.ArgumentParser(description="Talent Market Scout Agent")
    ap.add_argument("--role", required=True)
    ap.add_argument("--location", required=True)
    ap.add_argument("--seniority")
    ap.add_argument("--work-mode", help="remote | on-site | hybrid")
    ap.add_argument("--currency")
    ap.add_argument("--notes")
    ap.add_argument("--approve-plan", action="store_true", help="enable the 2nd pause: approve/edit the search plan")
    ap.add_argument("--save", help="directory to write brief.json, brief.md, questions.md, evidence")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    details = {k: v for k, v in {"seniority": args.seniority, "work_mode": args.work_mode,
                                 "currency": args.currency, "notes": args.notes}.items() if v}
    status: RunStatus = start_run(args.role, args.location, details, require_plan_approval=args.approve_plan)
    while status.status == "needs_input":
        payload = status.interrupt or {}
        reply = _ask_plan_approval(payload) if payload.get("type") == "plan_approval" else _ask_clarifications(payload)
        status = resume_run(status.thread_id, reply)

    if status.status == "error":
        print(f"\nRun failed: {status.error}", file=sys.stderr)
        return 1
    print("\n" + (status.markdown or ""))
    if args.save:
        print(f"Saved run to {save_run(status, args.save)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
