"""Pydantic models for the Module 2 job description profile.

The LLM returns the raw extraction shape defined in prompts/jd_extraction.txt.
JobDescription is the module contract consumed by Module 3's scoring engine.
Validators are deliberately lenient (same policy as resume_schema): odd LLM
formats are coerced or dropped, unknown fields end up as null or [], and the
mandatory/preferred distinction is normalised to exactly two values.
extraction_warnings is NOT taken from the LLM; it is computed deterministically
in core/jd_parser.py.
"""

from __future__ import annotations

import re

from pydantic import BaseModel, ConfigDict, Field, field_validator

from models._coercion import coerce_bool, coerce_obj_list, coerce_str, coerce_str_list

__all__ = [
    "IMPORTANCE_MANDATORY",
    "IMPORTANCE_PREFERRED",
    "CertificationRequirement",
    "EducationRequirement",
    "ExperienceRequirement",
    "JobDescription",
    "SkillRequirement",
]

IMPORTANCE_MANDATORY = "mandatory"
IMPORTANCE_PREFERRED = "preferred"

_PREFERRED_RE = re.compile(
    r"\b(?:preferred|prefer|nice[- ]to[- ]have|desirable|advantage|plus|bonus|optional|good[- ]to[- ]have)\b"
)

_YEARS_RE = re.compile(r"\d+(?:\.\d+)?")


def coerce_importance(value: object) -> str:
    text = coerce_str(value)
    if text is None:
        return IMPORTANCE_MANDATORY
    normalised = text.strip().lower()
    if _PREFERRED_RE.search(normalised):
        return IMPORTANCE_PREFERRED
    return IMPORTANCE_MANDATORY


def coerce_years(value: object) -> int | None:
    number = coerce_str(value)
    if number is None:
        return None
    match = _YEARS_RE.search(number)
    if match is None:
        return None
    return int(float(match.group(0)))


class ExperienceRequirement(BaseModel):
    model_config = ConfigDict(extra="ignore")

    minimum_years: int | None = None
    maximum_years: int | None = None

    @field_validator("minimum_years", "maximum_years", mode="before")
    @classmethod
    def _as_years(cls, value: object) -> int | None:
        return coerce_years(value)


class EducationRequirement(BaseModel):
    model_config = ConfigDict(extra="ignore")

    required: bool = False
    qualifications: list[str] = Field(default_factory=list)
    evidence: str | None = None

    @field_validator("required", mode="before")
    @classmethod
    def _as_bool(cls, value: object) -> bool:
        return coerce_bool(value)

    @field_validator("qualifications", mode="before")
    @classmethod
    def _as_list(cls, value: object) -> list[str]:
        return coerce_str_list(value)

    @field_validator("evidence", mode="before")
    @classmethod
    def _as_str(cls, value: object) -> str | None:
        return coerce_str(value)


class SkillRequirement(BaseModel):
    model_config = ConfigDict(extra="ignore")

    skill: str | None = None
    importance: str = IMPORTANCE_MANDATORY
    evidence: str | None = None

    @field_validator("skill", "evidence", mode="before")
    @classmethod
    def _as_str(cls, value: object) -> str | None:
        return coerce_str(value)

    @field_validator("importance", mode="before")
    @classmethod
    def _as_importance(cls, value: object) -> str:
        return coerce_importance(value)


class CertificationRequirement(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str | None = None
    importance: str = IMPORTANCE_MANDATORY
    evidence: str | None = None

    @field_validator("name", "evidence", mode="before")
    @classmethod
    def _as_str(cls, value: object) -> str | None:
        return coerce_str(value)

    @field_validator("importance", mode="before")
    @classmethod
    def _as_importance(cls, value: object) -> str:
        return coerce_importance(value)


def _coerce_experience(value: object) -> dict:
    if value is None:
        return {}
    if isinstance(value, ExperienceRequirement):
        return value.model_dump()
    if isinstance(value, dict):
        return value
    if isinstance(value, bool):
        return {}
    if isinstance(value, (int, float)):
        return {"minimum_years": value}
    if isinstance(value, str):
        numbers = _YEARS_RE.findall(value)
        if not numbers:
            return {}
        data = {"minimum_years": numbers[0]}
        if len(numbers) > 1:
            data["maximum_years"] = numbers[-1]
        return data
    if isinstance(value, list):
        return _coerce_experience(value[0]) if value else {}
    return {}


def _coerce_education(value: object) -> dict:
    if value is None:
        return {}
    if isinstance(value, EducationRequirement):
        return value.model_dump()
    if isinstance(value, dict):
        return value
    if isinstance(value, bool):
        return {"required": value}
    if isinstance(value, str):
        return {"qualifications": [value]}
    if isinstance(value, list):
        return {"qualifications": value}
    return {}


def _dedupe_requirements(value: object, model: type[BaseModel], str_key: str) -> list[BaseModel]:
    if isinstance(value, str):
        value = [value]
    if isinstance(value, list):
        value = [
            _map_alt_key(str(item) if isinstance(item, (int, float)) and not isinstance(item, bool) else item, str_key)
            for item in value
        ]
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        value = [str(value)]
    elif isinstance(value, dict):
        value = [_map_alt_key(value, str_key)]
    items = coerce_obj_list(value, model, str_key)
    result: list[BaseModel] = []
    seen: set[str] = set()
    for item in items:
        label = getattr(item, str_key)
        if not label:
            continue
        key = label.casefold()
        if key in seen:
            continue
        seen.add(key)
        result.append(item)
    return result


def _map_alt_key(item: object, str_key: str, alt_key: str = "name") -> object:
    if isinstance(item, dict) and str_key not in item and alt_key in item:
        item = {str_key: item[alt_key], **{k: v for k, v in item.items() if k != alt_key}}
    return item


class JobDescription(BaseModel):
    model_config = ConfigDict(extra="ignore")

    job_title: str | None = None
    location: str | None = None
    salary: str | None = None
    experience: ExperienceRequirement = Field(default_factory=ExperienceRequirement)
    education: EducationRequirement = Field(default_factory=EducationRequirement)
    technical_skills: list[SkillRequirement] = Field(default_factory=list)
    responsibilities: list[str] = Field(default_factory=list)
    certifications: list[CertificationRequirement] = Field(default_factory=list)
    domain_knowledge: list[str] = Field(default_factory=list)
    other_requirements: list[str] = Field(default_factory=list)
    extraction_warnings: list[str] = Field(default_factory=list)

    @field_validator("job_title", "location", "salary", mode="before")
    @classmethod
    def _as_str(cls, value: object) -> str | None:
        return coerce_str(value)

    @field_validator("experience", mode="before")
    @classmethod
    def _as_experience(cls, value: object) -> dict:
        return _coerce_experience(value)

    @field_validator("education", mode="before")
    @classmethod
    def _as_education(cls, value: object) -> dict:
        return _coerce_education(value)

    @field_validator("technical_skills", mode="before")
    @classmethod
    def _as_skills(cls, value: object) -> list[SkillRequirement]:
        return _dedupe_requirements(value, SkillRequirement, "skill")  # type: ignore[arg-type,return-value]

    @field_validator("certifications", mode="before")
    @classmethod
    def _as_certifications(cls, value: object) -> list[CertificationRequirement]:
        return _dedupe_requirements(value, CertificationRequirement, "name")  # type: ignore[arg-type,return-value]

    @field_validator(
        "responsibilities",
        "domain_knowledge",
        "other_requirements",
        "extraction_warnings",
        mode="before",
    )
    @classmethod
    def _as_str_list(cls, value: object) -> list[str]:
        return coerce_str_list(value)