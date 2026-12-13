"""Central configuration. Every tunable lives here and can be overridden by env vars."""
from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()

# Supported market country code -> (country name, ISO currency)
COUNTRIES: dict[str, tuple[str, str]] = {
    "at": ("Austria", "EUR"), "au": ("Australia", "AUD"), "be": ("Belgium", "EUR"),
    "br": ("Brazil", "BRL"), "ca": ("Canada", "CAD"), "ch": ("Switzerland", "CHF"),
    "de": ("Germany", "EUR"), "es": ("Spain", "EUR"), "fr": ("France", "EUR"),
    "gb": ("United Kingdom", "GBP"), "in": ("India", "INR"), "it": ("Italy", "EUR"),
    "mx": ("Mexico", "MXN"), "nl": ("Netherlands", "EUR"), "nz": ("New Zealand", "NZD"),
    "pl": ("Poland", "PLN"), "sg": ("Singapore", "SGD"), "us": ("United States", "USD"),
    "za": ("South Africa", "ZAR"),
}

# Rough USD value of one unit of currency. ONLY used for plausibility checks on salary
# magnitudes (is 50,000 a monthly or yearly figure?). Never used to convert reported pay.
FX_TO_USD: dict[str, float] = {
    "USD": 1.0, "EUR": 1.08, "GBP": 1.27, "INR": 0.012, "AUD": 0.66, "CAD": 0.74,
    "CHF": 1.13, "BRL": 0.20, "MXN": 0.055, "NZD": 0.60, "PLN": 0.25, "SGD": 0.74, "ZAR": 0.055,
}


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


@dataclass
class Settings:
    # --- LLM (NVIDIA NIM / build.nvidia.com). NVIDIA_API_KEY is read by the SDK from env.
    nvidia_model: str = os.getenv("NVIDIA_MODEL", "meta/llama-3.3-70b-instruct")
    nvidia_fallback_model: str = os.getenv("NVIDIA_FALLBACK_MODEL", "meta/llama-3.1-70b-instruct")
    llm_max_tokens: int = _int("LLM_MAX_TOKENS", 4096)
    llm_attempts: int = _int("LLM_ATTEMPTS", 3)

    # --- OpenWebNinja JSearch (~10 postings per page, 1 request credit per page)
    jsearch_api_key: str = os.getenv("JSEARCH_API_KEY", "")
    jsearch_base_url: str = os.getenv("JSEARCH_BASE_URL", "https://api.openwebninja.com/jsearch")
    jsearch_path: str = os.getenv("JSEARCH_PATH", "/search-v2")
    jsearch_call_budget: int = _int("JSEARCH_CALL_BUDGET", 0)

    # --- JSearch request/cache controls
    jobs_timeout: float = _float("JOBS_TIMEOUT", 20.0)
    jobs_concurrency: int = _int("JOBS_CONCURRENCY", 3)
    jobs_cache_ttl: int = _int("JOBS_CACHE_TTL", 86400)  # seconds (24h)
    jobs_cache_dir: str = os.getenv("JOBS_CACHE_DIR", ".cache/jsearch")
    max_pages_per_query: int = _int("MAX_PAGES_PER_QUERY", 4)

    # --- Agent behaviour
    default_country: str = os.getenv("DEFAULT_COUNTRY", "us")
    default_target_postings: int = _int("TARGET_POSTINGS", 100)
    max_postings: int = _int("MAX_POSTINGS", 400)
    min_postings: int = _int("MIN_POSTINGS", 20)       # "enough postings?" threshold
    max_retries: int = min(max(_int("MAX_RETRIES", 2), 0), 2)  # assessment allows at most 2 broadening retries
    max_tool_rounds: int = _int("MAX_TOOL_ROUNDS", 6)
    max_title_variants: int = _int("MAX_TITLE_VARIANTS", 5)  # each variant costs at least one API call per fetch round
    max_clarify_rounds: int = _int("MAX_CLARIFY_ROUNDS", 2)
    batch_size: int = _int("BATCH_SIZE", 40)
    max_concurrency: int = _int("MAX_CONCURRENCY", 4)  # parallel batch fan-out limit

    # --- Confidence thresholds (number of postings behind an insight)
    conf_high: int = _int("CONF_HIGH", 30)
    conf_medium: int = _int("CONF_MEDIUM", 10)

    # --- Persistence (unset = in-memory checkpointer; set = Postgres, enables horizontal scale)
    database_url: str = os.getenv("DATABASE_URL", "")

    page_size: int = 10


settings = Settings()
