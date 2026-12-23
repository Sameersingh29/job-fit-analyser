"""Central configuration for job-fit-analyser.

Every value can be overridden with an environment variable so the same code
runs locally (default Ollama) or against a different host/model.
"""

from __future__ import annotations

import os

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "job-fit-model")
OLLAMA_KEEP_ALIVE = int(os.getenv("OLLAMA_KEEP_ALIVE", "-1"))

LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.1"))
LLM_TIMEOUT_SECONDS = int(os.getenv("LLM_TIMEOUT_SECONDS", "600"))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "2048"))
LLM_THINK = os.getenv("LLM_THINK", "false").lower() in {"1", "true", "yes"}
MAX_EXTRACTION_ATTEMPTS = int(os.getenv("MAX_EXTRACTION_ATTEMPTS", "3"))

MIN_RESUME_WORDS = int(os.getenv("MIN_RESUME_WORDS", "80"))
MIN_JD_WORDS = int(os.getenv("MIN_JD_WORDS", "30"))

EXPERIENCE_LEVEL_BANDS: list[tuple[int | None, str]] = [
    (11, "Intern / Entry-level"),
    (23, "Junior"),
    (59, "Mid-level"),
    (95, "Senior"),
    (None, "Lead / Principal"),
]

SCORING_WEIGHTS: dict[str, float] = {
    "technical_skills": 0.35,
    "experience": 0.20,
    "projects": 0.15,
    "education": 0.10,
    "certifications": 0.05,
    "responsibilities": 0.15,
}

COMPONENT_LABELS: dict[str, str] = {
    "technical_skills": "Technical skills",
    "experience": "Experience",
    "projects": "Project relevance",
    "education": "Education",
    "certifications": "Certifications",
    "responsibilities": "Responsibilities",
}

FIT_LABEL_BANDS: list[tuple[int, str]] = [
    (80, "Good match"),
    (60, "Moderate match"),
    (40, "Weak match"),
    (0, "Poor match"),
]

RECOMMENDATION_BANDS: list[tuple[int, str, str]] = [
    (90, "Strong match", "Apply"),
    (80, "Good match", "Apply after minor improvements"),
    (60, "Moderate match", "Apply if interested, but address gaps"),
    (0, "Weak match", "Consider other roles or build relevant experience first"),
]

PARTIAL_CREDIT = 0.5
MANDATORY_SHARE = 0.75

MAX_PROJECT_HIGHLIGHTS = int(os.getenv("MAX_PROJECT_HIGHLIGHTS", "3"))
WEAK_BULLET_MAX_WORDS = int(os.getenv("WEAK_BULLET_MAX_WORDS", "8"))
MAX_WEAK_CANDIDATES = int(os.getenv("MAX_WEAK_CANDIDATES", "8"))
MAX_ACHIEVEMENT_OPPORTUNITIES = int(os.getenv("MAX_ACHIEVEMENT_OPPORTUNITIES", "6"))
