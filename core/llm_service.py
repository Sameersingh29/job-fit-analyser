"""Ollama-backed LLM service for structured extraction.

Builds extraction prompts (resume / job description), calls the local Ollama
model in JSON mode, and repairs/parses the response. Parsing helpers are pure
functions so they can be unit tested without a live model. If Ollama is
unreachable or every attempt returns unusable JSON, a clear LLMError is raised
(V1 has no offline fallback).
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path

from config import settings

BASE_DIR = Path(__file__).resolve().parent.parent
RESUME_PROMPT_PATH = BASE_DIR / "prompts" / "resume_extraction.txt"
JD_PROMPT_PATH = BASE_DIR / "prompts" / "jd_extraction.txt"
IMPROVEMENT_PROMPT_PATH = BASE_DIR / "prompts" / "improvement_suggestions.txt"
RESUME_PLACEHOLDER = "__RESUME_TEXT__"
JD_PLACEHOLDER = "__JOB_DESCRIPTION_TEXT__"

RESUME_EXPECTED_KEYS = {
    "technical_skills",
    "soft_skills",
    "experience",
    "education",
    "projects",
    "certifications",
}

JD_EXPECTED_KEYS = {
    "job_title",
    "location",
    "salary",
    "experience",
    "education",
    "technical_skills",
    "responsibilities",
    "certifications",
    "domain_knowledge",
    "other_requirements",
}

RESUME_RETRY_INSTRUCTION = (
    "Your previous response was not valid JSON matching the required resume schema. "
    "Return ONLY the JSON object, nothing else."
)

JD_RETRY_INSTRUCTION = (
    "Your previous response was not valid JSON matching the required job description schema. "
    "Return ONLY the JSON object, nothing else."
)

IMPROVEMENT_EXPECTED_KEYS = {
    "irrelevant_content",
    "bullet_rewrites",
}

IMPROVEMENT_RETRY_INSTRUCTION = (
    "Your previous response was not valid JSON matching the required improvement suggestions schema. "
    "Return ONLY the JSON object, nothing else."
)

THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)
TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")

CONNECTION_HINTS = ("connect", "refused", "unreachable", "timed out", "timeout", "connection")


class LLMError(RuntimeError):
    """Raised when the LLM cannot be reached or keeps returning invalid JSON."""


def load_prompt_template(path: Path = RESUME_PROMPT_PATH) -> str:
    return path.read_text(encoding="utf-8")


def build_extraction_prompt(resume_text: str) -> str:
    return load_prompt_template(RESUME_PROMPT_PATH).replace(RESUME_PLACEHOLDER, resume_text)


def build_jd_extraction_prompt(jd_text: str) -> str:
    return load_prompt_template(JD_PROMPT_PATH).replace(JD_PLACEHOLDER, jd_text)


def build_improvement_prompt(
    resume_text: str,
    resume_json: str,
    jd_json: str,
    gap_json: str,
    weak_bullets: str,
) -> str:
    prompt = load_prompt_template(IMPROVEMENT_PROMPT_PATH)
    for placeholder, value in (
        ("__RESUME_TEXT__", resume_text),
        ("__RESUME_JSON__", resume_json),
        ("__JD_JSON__", jd_json),
        ("__GAP_JSON__", gap_json),
        ("__WEAK_BULLETS__", weak_bullets),
    ):
        prompt = prompt.replace(placeholder, value)
    return prompt


def get_client():
    import ollama

    return ollama.Client(host=settings.OLLAMA_HOST, timeout=settings.LLM_TIMEOUT_SECONDS)


def _chat(messages: list[dict]) -> str:
    options = {
        "temperature": settings.LLM_TEMPERATURE,
        "num_predict": settings.LLM_MAX_TOKENS,
    }
    kwargs = {} if settings.LLM_THINK else {"think": False}
    try:
        response = get_client().chat(
            model=settings.OLLAMA_MODEL,
            messages=messages,
            format="json",
            options=options,
            keep_alive=settings.OLLAMA_KEEP_ALIVE,
            **kwargs,
        )
    except TypeError:
        response = get_client().chat(
            model=settings.OLLAMA_MODEL,
            messages=messages,
            format="json",
            options=options,
            keep_alive=settings.OLLAMA_KEEP_ALIVE,
        )
    message = getattr(response, "message", None)
    content = getattr(message, "content", None)
    if content is None and isinstance(response, dict):
        content = response.get("message", {}).get("content")
    return content or ""


def _loads_lenient(candidate: str) -> dict | None:
    try:
        cleaned = TRAILING_COMMA_RE.sub(r"\1", candidate.strip())
        data = json.loads(cleaned)
    except (json.JSONDecodeError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _scan_balanced_object(text: str, start: int) -> str | None:
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return None


def extract_json_object(text: str) -> dict | None:
    """Return the first JSON object found in a raw LLM response.

    Tolerates markdown code fences, <think> blocks, prose around the JSON,
    and trailing commas. Returns None when no valid JSON object is present.
    """
    if not text:
        return None
    cleaned = THINK_BLOCK_RE.sub("", text).strip()
    candidates: list[str] = [match.group(1) for match in FENCE_RE.finditer(cleaned)]
    candidates.append(cleaned)
    first_brace = cleaned.find("{")
    if first_brace != -1:
        scanned = _scan_balanced_object(cleaned, first_brace)
        if scanned:
            candidates.append(scanned)
    for candidate in candidates:
        data = _loads_lenient(candidate)
        if data is not None:
            return data
    return None


def _has_expected_keys(data: dict, expected_keys: set[str] = RESUME_EXPECTED_KEYS) -> bool:
    return any(key in data for key in expected_keys)


def _connection_message(error: Exception) -> str:
    text = str(error).lower()
    if isinstance(error, (ConnectionError, TimeoutError, OSError)) or any(
        hint in text for hint in CONNECTION_HINTS
    ):
        return (
            f"Cannot reach Ollama at {settings.OLLAMA_HOST}. Start it with `ollama serve` "
            f"and make sure the model is available: `ollama run {settings.OLLAMA_MODEL}`."
        )
    return f"Ollama call failed: {error}"


def _extract_structured(
    source_text: str,
    build_prompt: Callable[[str], str],
    expected_keys: set[str],
    retry_instruction: str,
    label: str,
) -> dict:
    """Shared retry loop: ask the model, repair JSON, retry, or raise LLMError."""
    messages: list[dict] = [{"role": "user", "content": build_prompt(source_text)}]
    last_raw = ""
    for _ in range(settings.MAX_EXTRACTION_ATTEMPTS):
        try:
            last_raw = _chat(messages)
        except Exception as error:
            raise LLMError(_connection_message(error)) from error
        data = extract_json_object(last_raw)
        if data is not None and _has_expected_keys(data, expected_keys):
            return data
        messages.append({"role": "assistant", "content": last_raw})
        messages.append({"role": "user", "content": retry_instruction})
    snippet = last_raw[:300].replace("\n", " ")
    raise LLMError(
        f"LLM did not return valid {label} JSON after {settings.MAX_EXTRACTION_ATTEMPTS} "
        f"attempts. Last output: {snippet!r}"
    )


def extract_resume_profile(resume_text: str) -> dict:
    """Ask the model for the structured resume JSON, retrying on invalid output.

    Raises LLMError when Ollama is unreachable, or when every attempt returns
    JSON that is missing the expected resume keys.
    """
    return _extract_structured(
        resume_text,
        build_extraction_prompt,
        RESUME_EXPECTED_KEYS,
        RESUME_RETRY_INSTRUCTION,
        "resume",
    )


def extract_job_requirements(jd_text: str) -> dict:
    """Ask the model for the structured job description JSON, retrying on invalid output.

    Raises LLMError when Ollama is unreachable, or when every attempt returns
    JSON that is missing the expected job description keys.
    """
    return _extract_structured(
        jd_text,
        build_jd_extraction_prompt,
        JD_EXPECTED_KEYS,
        JD_RETRY_INSTRUCTION,
        "job description",
    )


def extract_improvement_suggestions(
    resume_text: str,
    resume_json: str,
    jd_json: str,
    gap_json: str,
    weak_bullets: str,
) -> dict:
    """Ask the model for grounded improvement suggestions, retrying on invalid output.

    Raises LLMError when Ollama is unreachable, or when every attempt returns
    JSON missing both expected keys.
    """
    prompt = build_improvement_prompt(resume_text, resume_json, jd_json, gap_json, weak_bullets)
    return _extract_structured(
        prompt,
        lambda text: text,
        IMPROVEMENT_EXPECTED_KEYS,
        IMPROVEMENT_RETRY_INSTRUCTION,
        "improvement suggestion",
    )
