"""Programmatic check that numbers in LLM-written text come from the computed metrics.

Heuristic by design: it catches invented statistics ("1,200 postings" when the metrics say 87), not
every possible misstatement. It understands commas, percentages and k / lakh / crore / million suffixes.
"""
from __future__ import annotations

import re

_NUM = re.compile(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)\s*(%|k\b|lakhs?\b|lacs?\b|crores?\b|million\b|m\b)?", re.IGNORECASE)
_SUFFIX = {"k": 1e3, "lakh": 1e5, "lakhs": 1e5, "lac": 1e5, "lacs": 1e5, "crore": 1e7, "crores": 1e7, "million": 1e6, "m": 1e6}


def _collect(node, out: set[float]) -> None:
    if isinstance(node, bool):
        return
    if isinstance(node, (int, float)):
        out.add(float(node))
        if 0 <= node <= 1:
            out.add(round(float(node) * 100, 4))  # shares are quoted as percentages
    elif isinstance(node, dict):
        for v in node.values():
            _collect(v, out)
    elif isinstance(node, (list, tuple)):
        for v in node:
            _collect(v, out)


def _close(a: float, b: float, rel: float = 0.011) -> bool:
    return abs(a - b) <= max(abs(b) * rel, 0.051)


def ungrounded_numbers(text: str, metrics: dict) -> list[str]:
    """Numbers in `text` that match no value in `metrics` (within ~1%). Empty list = grounded."""
    allowed: set[float] = set()
    _collect(metrics, allowed)
    bad: list[str] = []
    for match in _NUM.finditer(text or ""):
        raw, suffix = match.group(1), (match.group(2) or "").lower()
        try:
            value = float(raw.replace(",", ""))
        except ValueError:
            continue
        if suffix and suffix != "%":
            value *= _SUFFIX[suffix]
        if suffix != "%" and float(value).is_integer() and (1 <= value <= 10 or 1900 <= value <= 2100):
            continue  # list sizes ("top 3") and years are not statistics
        if not any(_close(value, a) for a in allowed):
            bad.append(match.group(0).strip())
    return bad
