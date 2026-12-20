"""Pydantic models for the Module 1 resume profile.

The LLM returns the raw extraction shape defined in prompts/resume_extraction.txt.
ResumeProfile is the final module contract. Validators are deliberately lenient:
whatever the model formats oddly (dict entries, bools as strings, stray numbers,
None) is coerced or dropped, and every unlisted field ends up as null or [].
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator

from models._coercion import coerce_bool, coerce_obj_list, coerce_str, coerce_str_list

__all__ = ["ExperienceEntry", "ProjectEntry", "ResumeProfile"]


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
        return coerce_str(value)

    @field_validator("is_internship", mode="before")
    @classmethod
    def _as_bool(cls, value: object) -> bool:
        return coerce_bool(value)

    @field_validator("technologies", mode="before")
    @classmethod
    def _as_list(cls, value: object) -> list[str]:
        return coerce_str_list(value)


class ProjectEntry(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str | None = None
    description: str | None = None
    technologies: list[str] = Field(default_factory=list)

    @field_validator("name", "description", mode="before")
    @classmethod
    def _as_str(cls, value: object) -> str | None:
        return coerce_str(value)

    @field_validator("technologies", mode="before")
    @classmethod
    def _as_list(cls, value: object) -> list[str]:
        return coerce_str_list(value)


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
        return coerce_str_list(value)

    @field_validator("estimated_experience_level", mode="before")
    @classmethod
    def _as_level(cls, value: object) -> str | None:
        return coerce_str(value)

    @field_validator("experience", mode="before")
    @classmethod
    def _as_experience(cls, value: object) -> list[ExperienceEntry]:
        return coerce_obj_list(value, ExperienceEntry, "role")  # type: ignore[arg-type,return-value]

    @field_validator("projects", mode="before")
    @classmethod
    def _as_projects(cls, value: object) -> list[ProjectEntry]:
        return coerce_obj_list(value, ProjectEntry, "name")  # type: ignore[arg-type,return-value]
