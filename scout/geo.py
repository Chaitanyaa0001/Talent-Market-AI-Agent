"""Tiny deterministic location helpers used when the LLM is unavailable or unsure."""
from __future__ import annotations

from .config import COUNTRIES

_HINTS: dict[str, str] = {
    # India
    "india": "in", "bangalore": "in", "bengaluru": "in", "mumbai": "in", "delhi": "in", "new delhi": "in",
    "hyderabad": "in", "pune": "in", "chennai": "in", "kolkata": "in", "gurgaon": "in", "gurugram": "in",
    "noida": "in", "ahmedabad": "in", "karnataka": "in", "maharashtra": "in", "haryana": "in",
    # United States
    "usa": "us", "united states": "us", "texas": "us", "california": "us", "new york": "us", "florida": "us",
    "austin": "us", "dallas": "us", "houston": "us", "seattle": "us", "chicago": "us", "boston": "us",
    "san francisco": "us", "washington": "us", "atlanta": "us", "denver": "us",
    # United Kingdom
    "uk": "gb", "united kingdom": "gb", "england": "gb", "london": "gb", "manchester": "gb",
    "birmingham": "gb", "scotland": "gb", "glasgow": "gb", "leeds": "gb",
    # Others
    "canada": "ca", "toronto": "ca", "vancouver": "ca", "australia": "au", "sydney": "au", "melbourne": "au",
    "singapore": "sg", "germany": "de", "berlin": "de", "munich": "de", "france": "fr", "paris": "fr",
    "netherlands": "nl", "amsterdam": "nl", "new zealand": "nz", "auckland": "nz",
}


def guess_country(location: str) -> str | None:
    """Best-effort country code from a free-text location, or None if unknown."""
    text = (location or "").lower().strip()
    if not text:
        return None
    parts = [p.strip() for p in text.replace("/", ",").split(",") if p.strip()]
    for part in reversed(parts):  # "Austin, Texas, USA" -> check USA first
        if part in COUNTRIES:
            return part
        if part in _HINTS:
            return _HINTS[part]
    for key, code in _HINTS.items():
        if key in text:
            return code
    return None


def currency_for(country: str) -> str:
    return COUNTRIES.get(country, ("", "USD"))[1]


def country_name(country: str) -> str:
    return COUNTRIES.get(country, (country, ""))[0]
