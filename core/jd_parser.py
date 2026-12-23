"""Module 2 pipeline: pasted job description -> LLM extraction -> validated JobDescription.

Public API:
    parse_job_description(text) -> JobDescription

The LLM extracts raw facts only (Rule 1: evidence per requirement; Rule 2:
null / [] for anything the posting does not state). extraction_warnings are
computed deterministically from the validated model, which keeps them testable
without a live model.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from config import settings
from core import llm_service
from models.job_schema import IMPORTANCE_MANDATORY, IMPORTANCE_PREFERRED, JobDescription

__all__ = [
    "JobDescriptionError",
    "EmptyJobDescriptionError",
    "validate_job_description_text",
    "parse_job_description",
    "build_job_description",
    "build_extraction_warnings",
    "split_skills_by_importance",
]


class JobDescriptionError(RuntimeError):
    """Base error for job description parsing failures."""


class EmptyJobDescriptionError(JobDescriptionError):
    """Raised when the pasted job description is empty or too short to analyse."""


def validate_job_description_text(text: str | None) -> str:
    cleaned = (text or "").strip()
    word_count = len(cleaned.split())
    if word_count < settings.MIN_JD_WORDS:
        raise EmptyJobDescriptionError(
            f"Job description is too short ({word_count} words); paste the full posting."
        )
    return cleaned


def _normalise_years(jd: JobDescription) -> list[str]:
    warnings: list[str] = []
    experience = jd.experience
    minimum = experience.minimum_years
    maximum = experience.maximum_years
    if minimum is not None and maximum is not None and minimum > maximum:
        experience.minimum_years, experience.maximum_years = maximum, minimum
        warnings.append(
            f"experience minimum_years ({minimum}) exceeded maximum_years ({maximum}); values swapped"
        )
    return warnings


def _title_only(jd: JobDescription, jd_text: str) -> str:
    """Return the JD text with the job title removed, for grounding checks."""
    if not jd.job_title:
        return jd_text
    pattern = re.compile(re.escape(jd.job_title), re.IGNORECASE)
    return pattern.sub("", jd_text)


def build_extraction_warnings(jd: JobDescription, jd_text: str) -> list[str]:
    """Deterministically flag fields the posting did not specify (Rule 2)."""
    warnings = _normalise_years(jd)
    if not jd.location:
        warnings.append("location not specified")
    if not jd.salary:
        warnings.append("salary not specified")
    if jd.experience.minimum_years is None and jd.experience.maximum_years is None:
        warnings.append("experience not specified")
    if not jd.education.qualifications and not jd.education.required:
        warnings.append("education not specified")
    if not jd.technical_skills:
        warnings.append("technical_skills not specified")
    if not jd.responsibilities:
        warnings.append("responsibilities not listed")
    if not jd.certifications:
        warnings.append("certifications not listed")
    if not jd.domain_knowledge:
        warnings.append("domain_knowledge not specified")
    for skill in jd.technical_skills:
        if not skill.evidence:
            warnings.append(f"technical skill '{skill.skill}' has no evidence")
    for certification in jd.certifications:
        if not certification.evidence:
            warnings.append(f"certification '{certification.name}' has no evidence")
    if jd.education.qualifications and not jd.education.evidence:
        warnings.append("education requirements have no evidence")
    body = _title_only(jd, jd_text)
    body_lower = body.casefold()
    if jd.domain_knowledge and jd.job_title:
        grounded = any(term.casefold() in body_lower for term in jd.domain_knowledge)
        if not grounded:
            warnings.append("domain_knowledge derived from job_title")
    return warnings


def split_skills_by_importance(
    jd: JobDescription,
) -> tuple[list[str], list[str]]:
    """Split extracted skills into (mandatory, preferred) name lists for scoring."""
    mandatory = [s.skill for s in jd.technical_skills if s.importance == IMPORTANCE_MANDATORY]
    preferred = [s.skill for s in jd.technical_skills if s.importance == IMPORTANCE_PREFERRED]
    return mandatory, preferred


def build_job_description(raw: dict) -> JobDescription:
    """Validate raw LLM output into the JobDescription contract."""
    return JobDescription.model_validate(raw)


def parse_job_description(
    text: str | None,
    progress: Callable[[float, str], None] | None = None,
) -> JobDescription:
    """Full Module 2 pipeline: pasted text -> LLM -> validated JobDescription.

    ``progress`` optionally receives ``(fraction, label)`` updates at each
    real pipeline stage boundary.
    """

    def report(fraction: float, label: str) -> None:
        if progress is not None:
            progress(fraction, label)

    jd_text = validate_job_description_text(text)
    report(0.10, "Job description validated — analysing it with the local LLM (this can take a couple of minutes)…")
    raw = llm_service.extract_job_requirements(jd_text)
    report(0.88, "LLM analysis finished — validating the extracted requirements…")
    jd = build_job_description(raw)
    report(0.96, "Computing extraction warnings…")
    jd.extraction_warnings = build_extraction_warnings(jd, jd_text)
    return jd