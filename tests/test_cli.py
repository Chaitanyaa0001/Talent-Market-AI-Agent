import json
import sys

from langgraph.checkpoint.memory import MemorySaver

import cli
from scout import runner


def test_cli_handles_pause_and_saves_sample(monkeypatch, tmp_path, fake_api, install_llm, capsys):
    runner.get_graph.cache_clear()
    monkeypatch.setattr(runner, "make_checkpointer", lambda: MemorySaver())
    install_llm(ambiguous_until_answered=True, tool_pages=2)
    answers = iter(["Software engineer", "Austin"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    out_dir = tmp_path / "sample"
    monkeypatch.setattr(sys, "argv", ["cli.py", "--role", "Engineer", "--location", "Texas", "--save", str(out_dir)])
    assert cli.main() == 0
    assert "Talent Market Brief" in capsys.readouterr().out
    brief = json.loads((out_dir / "brief.json").read_text())
    assert brief["run_notes"]["questions_and_answers"][0]["answer"] == "Software engineer"
    assert "Which type of engineer" in (out_dir / "questions.md").read_text()
    assert len(json.loads((out_dir / "evidence_postings.json").read_text())) == 40
    runner.get_graph.cache_clear()
