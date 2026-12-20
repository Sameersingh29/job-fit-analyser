"""Pydantic models for the Module 3 job fit analysis.

JobFitAnalysis is the module contract: a deterministic weighted score computed
in Python from the Module 1 ResumeProfile and Module 2 JobDescription JSON.
The LLM never produces the score. Component scores carry the match lists
(matched / partial / missing) that Module 4 will explain.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

__all__ = ["SkillMatch", "ComponentScore", "JobFitAnalysis"]


class SkillMatch(BaseModel):
    model_config = ConfigDict(extra="ignore")

    requirement: str
    evidence: str | None = None


class ComponentScore(BaseModel):
    model_config = ConfigDict(extra="ignore")

    component: str
    label: str
    weight: float
    effective_weight: float
    active: bool = True
    raw_score: float | None = None
    weighted_points: float = 0.0
    matched: list[SkillMatch] = Field(default_factory=list)
    partial: list[SkillMatch] = Field(default_factory=list)
    missing: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class JobFitAnalysis(BaseModel):
    model_config = ConfigDict(extra="ignore")

    overall_score: float
    fit_label: str
    weights_renormalised: bool = False
    components: list[ComponentScore] = Field(default_factory=list)

    def component(self, name: str) -> ComponentScore | None:
        for item in self.components:
            if item.component == name:
                return item
        return None