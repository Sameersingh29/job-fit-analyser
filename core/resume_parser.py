"""Module 1 pipeline: resume file -> text -> LLM extraction -> validated profile.

Public API:
    parse_resume(source, filename) -> ResumeProfile

The LLM extracts raw facts only. estimated_experience_level and
weak_or_missing_sections are computed deterministically from the extracted
evidence, which keeps both testable without a live model.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import date

import docx
import pdfplumber

from config import settings
from core import llm_service
from models.resume_schema import ExperienceEntry, ResumeProfile

__all__ = [
    "ResumeParserError",
    "UnsupportedFileFormatError",
    "TextExtractionError",
    "extract_text",
    "parse_resume",
    "parse_resume_with_text",
    "build_profile",
    "total_experience_months",
    "estimate_experience_level",
    "detect_weak_or_missing_sections",
    "parse_date_token",
    "PRESENT",
]


class ResumeParserError(RuntimeError):
    """Base error for resume parsing failures."""


class UnsupportedFileFormatError(ResumeParserError):
    """Raised for files that are not PDF or DOCX."""


class TextExtractionError(ResumeParserError):
    """Raised when text cannot be extracted from a supported file."""


def _pdf_text(source) -> str:
    try:
        with pdfplumber.open(source) as pdf:
            pages = [page.extract_text() or "" for page in pdf.pages]
    except Exception as error:
        raise TextExtractionError(f"Could not read PDF resume: {error}") from error
    text = "\n\n".join(pages).strip()
    if not text:
        raise TextExtractionError(
            "No text found in the PDF (scanned/image-only resumes are not supported in V1)."
        )
    return text


def _docx_text(source) -> str:
    try:
        document = docx.Document(source)
    except Exception as error:
        raise TextExtractionError(f"Could not read DOCX resume: {error}") from error
    parts = [paragraph.text for paragraph in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            parts.extend(cell.text for cell in row.cells)
    text = "\n".join(part for part in parts if part and part.strip()).strip()
    if not text:
        raise TextExtractionError("No text found in the DOCX resume.")
    return text


_HANDLERS = {".pdf": _pdf_text, ".docx": _docx_text}


def extract_text(source, filename: str | None = None) -> str:
    """Extract plain text from a PDF/DOCX file path or binary file object."""
    name = filename or getattr(source, "name", "") or ""
    suffix = "." + name.rsplit(".", 1)[-1].lower() if "." in name else ""
    handler = _HANDLERS.get(suffix)
    if handler is None:
        raise UnsupportedFileFormatError(
            f"Unsupported resume format {suffix or name!r}: upload a PDF or DOCX file."
        )
    return handler(source)


PRESENT = "present"

_MONTH_NUMBERS = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}
_PRESENT_RE = re.compile(r"^(present|current|now|today|ongoing|till\s*date|so\s*far)$")
_MONTH_YEAR_RE = re.compile(
    r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?[\s,./-]*((?:19|20)\d{2})\b",
    re.IGNORECASE,
)
_NUMERIC_RE = re.compile(r"^(\d{1,2})[/-](\d{4})$")
_ISO_RE = re.compile(r"^((?:19|20)\d{2})-(\d{1,2})$")
_YEAR_RE = re.compile(r"^((?:19|20)\d{2})$")


def parse_date_token(raw: str | None):
    """Parse a single date token to (year, month), PRESENT, or None.

    Accepts "Jan 2023", "September 2024", "01/2023", "2023-07", "2020"
    (mapped to mid-year), and Present-like tokens.
    """
    if raw is None:
        return None
    value = str(raw).strip().lower().strip(".,")
    if not value:
        return None
    if _PRESENT_RE.match(value):
        return PRESENT
    match = _MONTH_YEAR_RE.search(value)
    if match:
        return int(match.group(2)), _MONTH_NUMBERS[match.group(1).lower()[:3]]
    match = _NUMERIC_RE.match(value)
    if match and 1 <= int(match.group(1)) <= 12:
        return int(match.group(2)), int(match.group(1))
    match = _ISO_RE.match(value)
    if match and 1 <= int(match.group(2)) <= 12:
        return int(match.group(1)), int(match.group(2))
    match = _YEAR_RE.match(value)
    if match:
        return int(match.group(1)), 6
    return None


MAX_ENTRY_MONTHS = 600


def _entry_months(entry: ExperienceEntry, reference: date) -> int | None:
    start = parse_date_token(entry.start_date)
    if start is None or start == PRESENT:
        return None
    end = parse_date_token(entry.end_date) if entry.end_date else None
    if end == PRESENT:
        end_date = reference
    elif isinstance(end, tuple):
        end_date = date(end[0], end[1], 1)
    else:
        return 1
    months = (end_date.year - start[0]) * 12 + (end_date.month - start[1]) + 1
    return max(1, min(months, MAX_ENTRY_MONTHS))


def total_experience_months(
    experience: list[ExperienceEntry], reference_date: date | None = None
) -> float:
    """Sum dated month spans across experience entries (internships included).

    Entries without a parseable start date contribute nothing. Used by the
    Module 3 scoring engine for the experience component.
    """
    reference = reference_date or date.today()
    months = [
        value
        for value in (_entry_months(entry, reference) for entry in experience or [])
        if value is not None
    ]
    return float(sum(months))


def estimate_experience_level(experience: list[ExperienceEntry], reference_date: date | None = None) -> str:
    """Map extracted experience evidence onto the level taxonomy.

    Rules:
    - No experience entries -> Intern / Entry-level.
    - Only internships -> Intern / Entry-level regardless of duration.
    - Otherwise sum dated month spans; entries without dates earn 1 month
      minimum and trigger a weak-section flag elsewhere.
    - No parseable dates at all -> fall back to entry count.
    """
    reference = reference_date or date.today()
    entries = list(experience or [])
    if not entries:
        return "Intern / Entry-level"
    if all(entry.is_internship for entry in entries):
        return "Intern / Entry-level"
    dated = [months for months in (_entry_months(entry, reference) for entry in entries) if months is not None]
    if not dated:
        count = len(entries)
        if count == 1:
            return "Junior"
        if count == 2:
            return "Mid-level"
        return "Senior"
    total_months = sum(dated)
    for max_months, label in settings.EXPERIENCE_LEVEL_BANDS:
        if max_months is None or total_months <= max_months:
            return label
    return settings.EXPERIENCE_LEVEL_BANDS[-1][1]


def detect_weak_or_missing_sections(profile: ResumeProfile, resume_text: str) -> list[str]:
    """Deterministically flag missing or weak resume sections."""
    flags: list[str] = []
    word_count = len(resume_text.split())
    if word_count < settings.MIN_RESUME_WORDS:
        flags.append(f"Resume is very short ({word_count} words); sections may be missing or under-written")
    if not profile.technical_skills:
        flags.append("No technical skills identified")
    if not profile.experience:
        flags.append("No work or internship experience listed")
    elif any(not entry.start_date and not entry.end_date for entry in profile.experience):
        flags.append("Some experience entries are missing dates")
    if not profile.education:
        flags.append("No education information found")
    if not profile.projects:
        flags.append("No projects listed")
    if not profile.certifications:
        flags.append("No certifications listed")
    if not any(char.isdigit() for char in resume_text):
        flags.append("No quantified achievements (numbers/metrics) detected in the resume")
    return flags


def build_profile(raw: dict) -> ResumeProfile:
    """Validate raw LLM output and compute the estimated experience level."""
    profile = ResumeProfile.model_validate(raw)
    profile.estimated_experience_level = estimate_experience_level(profile.experience)
    return profile


def parse_resume_with_text(
    source,
    filename: str | None = None,
    progress: Callable[[float, str], None] | None = None,
) -> tuple[ResumeProfile, str]:
    """Module 1 pipeline that also returns the extracted resume text.

    Module 5 needs the raw text for line-level suggestion analysis; this
    avoids extracting the document twice. ``progress`` optionally receives
    ``(fraction, label)`` updates at each real pipeline stage boundary.
    """
    name = filename or getattr(source, "name", "") or "resume"

    def report(fraction: float, label: str) -> None:
        if progress is not None:
            progress(fraction, label)

    report(0.05, "Extracting text from the resume file…")
    resume_text = extract_text(source, name)
    report(0.15, "Analysing the resume with the local LLM (this can take a couple of minutes)…")
    raw = llm_service.extract_resume_profile(resume_text)
    report(0.85, "LLM analysis finished — validating the extracted profile…")
    profile = build_profile(raw)
    report(0.95, "Checking for weak or missing sections…")
    profile.weak_or_missing_sections = detect_weak_or_missing_sections(profile, resume_text)
    return profile, resume_text


def parse_resume(source, filename: str | None = None) -> ResumeProfile:
    """Full Module 1 pipeline: file -> text -> LLM -> validated ResumeProfile."""
    profile, _ = parse_resume_with_text(source, filename)
    return profile
