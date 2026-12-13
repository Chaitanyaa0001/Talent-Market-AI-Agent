"""Salary normalisation: one currency (the market's), one period (per year).

Job sources may report annual figures, but other sources (and text hints) may be hourly or monthly.
We (1) trust an explicit period hint if the number is plausible for it, otherwise (2) infer the
period from the magnitude, and flag every inferred value so the brief can disclose it.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..config import FX_TO_USD

# Plausible size of one pay figure, in USD-equivalent, for each period.
_PLAUSIBLE_USD: dict[str, tuple[float, float]] = {
    "year": (2_000, 3_000_000),
    "month": (150, 250_000),
    "week": (40, 60_000),
    "day": (8, 10_000),
    "hour": (3, 800),
}
_MULTIPLIER = {"year": 1, "month": 12, "week": 52, "day": 260, "hour": 2080}
_INFER_ORDER = ["year", "month", "hour", "week", "day"]
_ANNUAL_BOUNDS_USD = (2_000, 3_000_000)  # outside this after annualising = outlier


@dataclass
class AnnualSalary:
    low: float
    high: float
    mid: float
    period_used: str
    inferred: bool  # True if the period was guessed from magnitude or a text hint rather than assumed annual


def _usd(value: float, currency: str) -> float:
    return value * FX_TO_USD.get(currency, 1.0)


def _fits(value: float, period: str, currency: str) -> bool:
    lo, hi = _PLAUSIBLE_USD[period]
    return lo <= _usd(value, currency) <= hi


def annualize(salary_min: float | None, salary_max: float | None, currency: str,
              hint: str | None = None) -> AnnualSalary | None:
    """Return an annual salary, or None if the data is missing, invalid or an outlier."""
    values = [v for v in (salary_min, salary_max) if v is not None and v > 0]
    if not values:
        return None
    low, high = min(values), max(values)
    mid = (low + high) / 2

    period, inferred = None, False
    if hint in _MULTIPLIER and hint != "year" and _fits(mid, hint, currency):
        period, inferred = hint, True
    elif _fits(mid, "year", currency):
        period = "year"
    else:
        for candidate in _INFER_ORDER[1:]:
            if _fits(mid, candidate, currency):
                period, inferred = candidate, True
                break
    if period is None:
        return None

    m = _MULTIPLIER[period]
    ann_low, ann_high, ann_mid = low * m, high * m, mid * m
    if not (_ANNUAL_BOUNDS_USD[0] <= _usd(ann_mid, currency) <= _ANNUAL_BOUNDS_USD[1]):
        return None
    return AnnualSalary(low=ann_low, high=ann_high, mid=ann_mid, period_used=period, inferred=inferred)
