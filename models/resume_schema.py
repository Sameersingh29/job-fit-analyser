"""Pydantic models for the Module 1 resume profile.

The LLM returns the raw extraction shape defined in prompts/resume_extraction.txt.
ResumeProfile is the final module contract. Validators are deliberately lenient:
whatever the model formats oddly (dict entries, bools as strings, stray numbers,
None) is coerced or dropped, and every unlisted field ends up as null or [].
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator

__all__ = ["ExperienceEntry", "ProjectEntry", "ResumeProfile"]

_STRING_KEYS = ("name", "skill", "degree", "title", "technology", "issuer", "value", "text")


def _coerce_str(value: object) -> str | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str):
        cleaned = value.strip()
        return cleaned or None
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, dict):
        for key in _STRING_KEYS:
            if key in value:
                return _coerce_str(value[key])
        return None
    return str(value)


def _coerce_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"true", "yes", "y", "1"}
    if isinstance(value, (int, float)):
        return bool(value)
    return False


def _coerce_str_list(value: object) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (str, dict)):
        value = [value]
    if not isinstance(value, list):
        return []
    result: list[str] = []
    seen: set[str] = set()
    for item in value:
        text = _coerce_str(item)
        if not text:
            continue
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        result.append(text)
    return result


def _coerce_obj_list(value: object, model: type[BaseModel], str_key: str) -> list[BaseModel]:
    if value is None:
        return []
    if isinstance(value, dict):
        value = [value]
    if not isinstance(value, list):
        return []
    items: list[BaseModel] = []
    for item in value:
        if isinstance(item, model):
            items.append(item)
        elif isinstance(item, dict):
            items.append(model.model_validate(item))
        elif isinstance(item, str):
            items.append(model.model_validate({str_key: item}))
    return items


class ExperienceEntry(BaseModel):
    model_config = ConfigDict(extra="ignore")

    role: str | None = None
    company: str | None = None
    start_date: str | None = None
    end_date: str | None = None
    is_internship: bool = False
    technologies: list[str] = Field(default_factory=list)

    @field_validator("role", "company", "start_date", "end_date", mode="before")
    @classmethod
    def _as_str(cls, value: object) -> str | None:
        return _coerce_str(value)

    @field_validator("is_internship", mode="before")
    @classmethod
    def _as_bool(cls, value: object) -> bool:
        return _coerce_bool(value)

    @field_validator("technologies", mode="before")
    @classmethod
    def _as_list(cls, value: object) -> list[str]:
        return _coerce_str_list(value)


class ProjectEntry(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str | None = None
    description: str | None = None
    technologies: list[str] = Field(default_factory=list)

    @field_validator("name", "description", mode="before")
    @classmethod
    def _as_str(cls, value: object) -> str | None:
        return _coerce_str(value)

    @field_validator("technologies", mode="before")
    @classmethod
    def _as_list(cls, value: object) -> list[str]:
        return _coerce_str_list(value)


class ResumeProfile(BaseModel):
    model_config = ConfigDict(extra="ignore")

    technical_skills: list[str] = Field(default_factory=list)
    soft_skills: list[str] = Field(default_factory=list)
    experience: list[ExperienceEntry] = Field(default_factory=list)
    estimated_experience_level: str | None = None
    education: list[str] = Field(default_factory=list)
    projects: list[ProjectEntry] = Field(default_factory=list)
    certifications: list[str] = Field(default_factory=list)
    weak_or_missing_sections: list[str] = Field(default_factory=list)

    @field_validator(
        "technical_skills",
        "soft_skills",
        "education",
        "certifications",
        "weak_or_missing_sections",
        mode="before",
    )
    @classmethod
    def _as_str_list(cls, value: object) -> list[str]:
        return _coerce_str_list(value)

    @field_validator("estimated_experience_level", mode="before")
    @classmethod
    def _as_level(cls, value: object) -> str | None:
        return _coerce_str(value)

    @field_validator("experience", mode="before")
    @classmethod
    def _as_experience(cls, value: object) -> list[ExperienceEntry]:
        return _coerce_obj_list(value, ExperienceEntry, "role")  # type: ignore[arg-type,return-value]

    @field_validator("projects", mode="before")
    @classmethod
    def _as_projects(cls, value: object) -> list[ProjectEntry]:
        return _coerce_obj_list(value, ProjectEntry, "name")  # type: ignore[arg-type,return-value]
