"""Run once from the project root (the folder that contains scout/): python apply_fixes.py"""
from pathlib import Path

FIXES = [
    ("scout/analysis/postings.py", '[:600]', '[:3000]'),
    ("scout/nodes/analyse.py", "p['description'][:450]", "p['description'][:1500]"),
    ("scout/nodes/brief.py", "(rule-based, LLM unavailable)", "(rule-based fallback)"),
    ("scout/nodes/brief.py", ", {e['total_available']} total)", ")"),
    ("tests/conftest.py", "    jsearch._cache.clear()\n    yield",
     '    monkeypatch.setattr(settings, "batch_size", 40)\n    jsearch._cache.clear()\n    yield'),
]

for name, old, new in FIXES:
    path = Path(name)
    text = path.read_text(encoding="utf-8")
    if new in text and (old not in text or old in new):
        print("already fixed:", name)
    elif old in text:
        path.write_text(text.replace(old, new, 1), encoding="utf-8")
        print("fixed:", name)
    else:
        print("NOT FOUND, edit by hand:", name, repr(old))