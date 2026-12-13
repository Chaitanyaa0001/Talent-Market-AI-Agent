"""Persist a finished run to disk (used for the samples/ folder)."""
from __future__ import annotations

import json
from pathlib import Path

from .runner import RunStatus


def save_run(status: RunStatus, directory: str | Path) -> Path:
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    (out / "brief.json").write_text(json.dumps(status.brief, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "brief.md").write_text(status.markdown or "", encoding="utf-8")
    qa = (status.brief or {}).get("run_notes", {}).get("questions_and_answers", [])
    lines = ["# Clarifying questions", ""]
    if qa:
        for item in qa:
            lines += [f"- **Q (round {item['round']}):** {item['question']}", f"  **A:** {item['answer'] or '(no answer)'}"]
    else:
        lines.append("No questions were asked: the request was clear and the graph skipped the pause.")
    (out / "questions.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    # Evidence: the exact postings behind every number, so each claim is traceable.
    (out / "evidence_postings.json").write_text(json.dumps(status.postings, indent=2, ensure_ascii=False), encoding="utf-8")
    return out
