"""Central configuration for job-fit-analyser.

Every value can be overridden with an environment variable so the same code
runs locally (default Ollama) or against a different host/model.
"""

from __future__ import annotations

import os

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "job-fit-model")

LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.1"))
LLM_TIMEOUT_SECONDS = int(os.getenv("LLM_TIMEOUT_SECONDS", "240"))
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
