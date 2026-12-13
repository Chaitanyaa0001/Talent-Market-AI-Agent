"""Skill canonicalisation (spelling-variant merging) and a deterministic lexicon fallback."""
from __future__ import annotations

import re
from collections import Counter

# canonical name -> aliases (lowercase). Aliases shorter than 3 chars are only used for merging,
# never for free-text scanning (too many false positives).
SKILL_GROUPS: dict[str, list[str]] = {
    "Python": ["python", "python3", "py"],
    "SQL": ["sql", "t-sql", "tsql", "pl/sql", "plsql", "structured query language"],
    "PostgreSQL": ["postgresql", "postgres", "psql", "postgre sql"],
    "MySQL": ["mysql", "my sql"],
    "MongoDB": ["mongodb", "mongo db", "mongo"],
    "Excel": ["excel", "microsoft excel", "ms excel", "advanced excel"],
    "Power BI": ["power bi", "powerbi", "microsoft power bi"],
    "Tableau": ["tableau"],
    "Looker": ["looker", "looker studio"],
    "R": ["r", "r programming", "r language", "rstudio"],
    "JavaScript": ["javascript", "js", "ecmascript", "es6"],
    "TypeScript": ["typescript", "ts"],
    "Java": ["java", "core java"],
    "C++": ["c++", "cpp"],
    "C#": ["c#", "csharp", "c sharp"],
    "Go": ["go", "golang"],
    "React": ["react", "reactjs", "react.js"],
    "Node.js": ["node.js", "nodejs", "node js", "node"],
    "Angular": ["angular", "angularjs"],
    "Vue.js": ["vue", "vue.js", "vuejs"],
    "Django": ["django"],
    "Flask": ["flask"],
    "FastAPI": ["fastapi", "fast api"],
    "Spring Boot": ["spring boot", "springboot", "spring"],
    ".NET": [".net", "dotnet", ".net core", "asp.net"],
    "AWS": ["aws", "amazon web services"],
    "Azure": ["azure", "microsoft azure"],
    "GCP": ["gcp", "google cloud", "google cloud platform"],
    "Docker": ["docker"],
    "Kubernetes": ["kubernetes", "k8s"],
    "Terraform": ["terraform"],
    "Git": ["git"],
    "CI/CD": ["ci/cd", "cicd", "ci cd", "continuous integration"],
    "Linux": ["linux", "unix"],
    "Apache Spark": ["apache spark", "spark"],
    "PySpark": ["pyspark"],
    "Hadoop": ["hadoop"],
    "Kafka": ["kafka", "apache kafka"],
    "Airflow": ["airflow", "apache airflow"],
    "dbt": ["dbt"],
    "Snowflake": ["snowflake"],
    "BigQuery": ["bigquery", "big query"],
    "Redshift": ["redshift", "amazon redshift"],
    "Databricks": ["databricks"],
    "ETL": ["etl", "elt", "etl/elt"],
    "Data Modeling": ["data modeling", "data modelling"],
    "Statistics": ["statistics", "statistical analysis", "statistical modeling", "statistical modelling"],
    "Machine Learning": ["machine learning", "ml"],
    "Deep Learning": ["deep learning"],
    "NLP": ["nlp", "natural language processing"],
    "TensorFlow": ["tensorflow"],
    "PyTorch": ["pytorch"],
    "scikit-learn": ["scikit-learn", "sklearn", "scikit learn"],
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],
    "Data Visualization": ["data visualization", "data visualisation", "data viz"],
    "A/B Testing": ["a/b testing", "ab testing", "a/b tests", "experimentation"],
    "REST APIs": ["rest api", "rest apis", "restful", "restful apis", "rest"],
    "GraphQL": ["graphql"],
    "Microservices": ["microservices", "micro services"],
    "Agile": ["agile", "scrum"],
    "JIRA": ["jira"],
    "SAP": ["sap"],
    "Salesforce": ["salesforce"],
    "Communication": ["communication", "communication skills", "verbal communication", "written communication"],
    "Problem Solving": ["problem solving", "problem-solving", "analytical skills", "analytical thinking"],
    "Stakeholder Management": ["stakeholder management", "stakeholder engagement"],
    "Project Management": ["project management", "pmp"],
    "AutoCAD": ["autocad", "auto cad"],
    "SolidWorks": ["solidworks", "solid works"],
    "MATLAB": ["matlab"],
    "Revit": ["revit"],
}

_ALIAS_TO_CANON: dict[str, str] = {}
for _canon, _aliases in SKILL_GROUPS.items():
    _ALIAS_TO_CANON[_canon.lower()] = _canon
    for _a in _aliases:
        _ALIAS_TO_CANON[_a] = _canon

_PREFIX = re.compile(r"^(proficiency in|experience (?:with|in)|knowledge of|expertise in|strong|advanced|basic)\s+")
_SUFFIX = re.compile(r"\s+(skills?|experience|proficiency|knowledge)$")
_GENERIC = {"experience", "team", "work", "skills", "knowledge", "ability", "degree", "company", "role", "job"}


def canonicalize(skill: str) -> str | None:
    """Map a raw skill string to its canonical name; None if it is junk."""
    s = re.sub(r"\s+", " ", (skill or "").strip().lower()).strip(" .,;:-()[]\"'")
    s = _SUFFIX.sub("", _PREFIX.sub("", s)).strip()
    if len(s) < 1 or len(s) > 40 or s in _GENERIC or s.isdigit():
        return None
    if s in _ALIAS_TO_CANON:
        return _ALIAS_TO_CANON[s]
    return s.upper() if len(s) <= 4 and s.isalnum() else s.title()


def canonical_set(skills: list[str]) -> set[str]:
    """Canonical skills of ONE posting as a set, so each skill counts once per posting."""
    return {c for c in (canonicalize(s) for s in skills) if c}


def count_skills(per_posting: list[list[str]]) -> Counter:
    counter: Counter = Counter()
    for skills in per_posting:
        counter.update(canonical_set(skills))
    return counter


# Ordinary English words that are also skill aliases: fine for merging LLM output, but they would
# cause false positives when scanning free text, so the fallback lexicon skips them.
_AMBIGUOUS = {"rest", "node", "spring", "mongo", "spark", "react", "experimentation", "scrum", "unix"}


def _build_lexicon() -> list[tuple[str, re.Pattern]]:
    patterns = []
    for canon, aliases in SKILL_GROUPS.items():
        words = {a for a in aliases + [canon.lower()] if len(a) >= 3 and a not in _AMBIGUOUS}
        if not words:
            continue
        alt = "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True))
        patterns.append((canon, re.compile(rf"(?<![a-z0-9])(?:{alt})(?![a-z0-9+#])", re.IGNORECASE)))
    return patterns


_LEXICON = _build_lexicon()


def extract_skills_lexicon(text: str) -> list[str]:
    """Deterministic fallback used when the LLM extraction fails for a posting."""
    return [canon for canon, pat in _LEXICON if pat.search(text or "")]
