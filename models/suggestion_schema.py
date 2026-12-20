"""Pydantic models for the Module 5 resume improvement report.

ImprovementReport is the module contract. The LLM only produces free-text
suggestions (irrelevant content, bullet rewrites); everything else is computed
deterministically. A deterministic guardrail drops any LLM suggestion not
grounded in the resume before it reaches this schema, and records the drop in
guardrail_notes.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator

from models._coercion import coerce_obj_list, coerce_str, coerce_str_list

__all__ = [
    "AchievementOpportunity",
    "BulletRewrite",
    "ImprovementReport",
    "IrrelevantContent",
    "KeywordGap",
    "ProjectHighlight",
    "SectionOrderSuggestion",
]


class IrrelevantContent(BaseModel):
    model_config = ConfigDict(extra="ignore")

    content: str | None = None
    reason: str | None = None

    @field_validator("content", "reason", mode="before")
    @classmethod
    def _as_str(cls, value: object) -> str | None:
        return coerce_str(value)


class BulletRewrite(BaseModel):
    model_config = ConfigDict(extra="ignore")

    original: str | None = None
    suggested: str | None = None
    reason: str | None = None

    @field_validator("original", "suggested", "reason", mode="before")
    @classmethod
    def _as_str(cls, value: object) -> str | None:
        return coerce_str(value)


class KeywordGap(BaseModel):
    model_config = ConfigDict(extra="ignore")

    keyword: str | None = None
    importance: str = "mandatory"
    status: str = "missing"
    evidence: str | None = None
    where_to_add: str | None = None

    @field_validator("keyword", "evidence", "where_to_add", mode="before")
    @classmethod
    def _as_str(cls, value: object) -> str | None:
        return coerce_str(value)


class AchievementOpportunity(BaseModel):
    model_config = ConfigDict(extra="ignore")

    location: str | None = None
    original: str | None = None
    suggestion: str | None = None
    metric_hints: list[str] = Field(default_factory=list)

    @field_validator("location", "original", "suggestion", mode="before")
    @classmethod
    def _as_str(cls, value: object) -> str | None:
        return coerce_str(value)

    @field_validator("metric_hints", mode="before")
    @classmethod
    def _as_list(cls, value: object) -> list[str]:
        return coerce_str_list(value)


class ProjectHighlight(BaseModel):
    model_config = ConfigDict(extra="ignore")

    project: str | None = None
    reason: str | None = None
    relevant_skills: list[str] = Field(default_factory=list)
    matched_count: int = 0

    @field_validator("project", "reason", mode="before")
    @classmethod
    def _as_str(cls, value: object) -> str | None:
        return coerce_str(value)

    @field_validator("relevant_skills", mode="before")
    @classmethod
    def _as_list(cls, value: object) -> list[str]:
        return coerce_str_list(value)


class SectionOrderSuggestion(BaseModel):
    model_config = ConfigDict(extra="ignore")

    detected_order: list[str] = Field(default_factory=list)
    recommended_order: list[str] = Field(default_factory=list)
    reason: str | None = None

    @field_validator("detected_order", "recommended_order", mode="before")
    @classmethod
    def _as_list(cls, value: object) -> list[str]:
        return coerce_str_list(value)

    @field_validator("reason", mode="before")
    @classmethod
    def _as_str(cls, value: object) -> str | None:
        return coerce_str(value)


class ImprovementReport(BaseModel):
    model_config = ConfigDict(extra="ignore")

    irrelevant_content: list[IrrelevantContent] = Field(default_factory=list)
    missing_keywords: list[KeywordGap] = Field(default_factory=list)
    weak_bullet_candidates: list[str] = Field(default_factory=list)
    bullet_rewrites: list[BulletRewrite] = Field(default_factory=list)
    achievement_opportunities: list[AchievementOpportunity] = Field(default_factory=list)
    projects_to_highlight: list[ProjectHighlight] = Field(default_factory=list)
    section_order: SectionOrderSuggestion | None = None
    guardrail_notes: list[str] = Field(default_factory=list)

    @field_validator("weak_bullet_candidates", "guardrail_notes", mode="before")
    @classmethod
    def _as_str_list(cls, value: object) -> list[str]:
        return coerce_str_list(value)

    @field_validator("irrelevant_content", mode="before")
    @classmethod
    def _as_irrelevant(cls, value: object) -> list[IrrelevantContent]:
        return coerce_obj_list(value, IrrelevantContent, "content")  # type: ignore[arg-type,return-value]

    @field_validator("bullet_rewrites", mode="before")
    @classmethod
    def _as_rewrites(cls, value: object) -> list[BulletRewrite]:
        return coerce_obj_list(value, BulletRewrite, "original")  # type: ignore[arg-type,return-value]

    @field_validator("section_order", mode="before")
    @classmethod
    def _as_section_order(cls, value: object) -> dict | None:
        if value is None or isinstance(value, dict):
            return value
        if isinstance(value, SectionOrderSuggestion):
            return value.model_dump()
        return None