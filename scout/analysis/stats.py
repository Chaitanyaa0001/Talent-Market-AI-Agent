"""Plain-Python descriptive statistics."""
from __future__ import annotations

import statistics


def summarize(values: list[float]) -> dict | None:
    """Median and middle-50% (p25-p75) range. Returns None for an empty list."""
    if not values:
        return None
    vals = sorted(values)
    if len(vals) == 1:
        p25 = p75 = vals[0]
    else:
        q = statistics.quantiles(vals, n=4, method="inclusive")
        p25, p75 = q[0], q[2]
    return {"n": len(vals), "median": statistics.median(vals), "p25": p25, "p75": p75,
            "min": vals[0], "max": vals[-1]}


def share(part: int, whole: int) -> float:
    return round(part / whole, 4) if whole else 0.0
