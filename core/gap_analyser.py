"""Module 4 pipeline: ResumeProfile + JobDescription -> skill gap report.

Pure Python, no LLM. Every JD skill lands in one of three buckets:
matched (evidenced in the resume), partial (related evidence only), or
missing (no evidence). Missing skills are further annotated with curated
knowledge (core/skill_knowledge.py): critical vs nice-to-have comes from the
JD importance, quick-to-learn vs needs-practical-practice from the learning
category of the skill.
"""

from __future__ import annotations

from core import skill_knowledge
from core.scoring_engine import resume_skill_pool
from core.skill_matcher import match_requirements
from models.analysis_schema import (
    STATUS_MATCHED,
    STATUS_MISSING,
    STATUS_PARTIAL,
    SkillGapItem,
    SkillGapReport,
)
from models.job_schema import JobDescription
from models.resume_schema import ResumeProfile

__all__ = ["analyse_skill_gaps"]


def _importance_map(jd: JobDescription) -> dict[str, str]:
    return {item.skill: item.importance for item in jd.technical_skills if item.skill}


def _classify_missing(
    skill: str, importance: str, pool: list[str]
) -> SkillGapItem:
    """A skill with no direct evidence: partial via a related family, else missing."""
    related = skill_knowledge.find_related_evidence(skill, pool)
    if related is not None:
        evidence, family = related
        label = skill_knowledge.FAMILY_LABELS.get(family, family.replace("_", " "))
        return SkillGapItem(
            skill=skill,
            importance=importance,
            status=STATUS_PARTIAL,
            related_evidence=evidence,
            related_family=family,
            reason=f"related {label} experience ('{evidence}')",
        )
    category = skill_knowledge.learning_category(skill)
    return SkillGapItem(
        skill=skill,
        importance=importance,
        status=STATUS_MISSING,
        critical=importance == "mandatory",
        quick_to_learn=category == "quick",
        needs_practice=category == "practice",
    )


def analyse_skill_gaps(profile: ResumeProfile, jd: JobDescription) -> SkillGapReport:
    """Categorise every JD technical skill into matched / partial / missing."""
    requirements = [item.skill for item in jd.technical_skills if item.skill]
    importance = _importance_map(jd)
    pool = resume_skill_pool(profile)

    base = match_requirements(requirements, pool)
    matched_items = [
        SkillGapItem(
            skill=item.requirement,
            importance=importance.get(item.requirement, "mandatory"),
            status=STATUS_MATCHED,
            evidence=item.evidence,
        )
        for item in base.matched
    ]
    partial_items = [
        SkillGapItem(
            skill=item.requirement,
            importance=importance.get(item.requirement, "mandatory"),
            status=STATUS_PARTIAL,
            evidence=item.evidence,
            reason=f"partial evidence in resume ('{item.evidence}')",
        )
        for item in base.partial
    ]
    missing_items: list[SkillGapItem] = []
    for skill in base.missing:
        item = _classify_missing(skill, importance.get(skill, "mandatory"), pool)
        if item.status == STATUS_PARTIAL:
            partial_items.append(item)
        else:
            missing_items.append(item)

    missing_names = [item.skill for item in missing_items]
    preferred_names = [
        item.skill
        for item in jd.technical_skills
        if item.skill and item.importance == "preferred"
    ]
    summary = (
        [
            f"{len(matched_items)} of {len(requirements)} required skills evidenced exactly",
            f"{len(partial_items)} partial matches",
            f"{len(missing_items)} missing",
        ]
        if requirements
        else []
    )
    mandatory_missing = [name for name in missing_names if importance.get(name) == "mandatory"]
    if mandatory_missing:
        summary.append(f"mandatory skills with no evidence: {', '.join(mandatory_missing)}")

    return SkillGapReport(
        matched=matched_items,
        partial=partial_items,
        missing=missing_items,
        critical_skills=[item.skill for item in missing_items if item.critical],
        quick_to_learn=[item.skill for item in missing_items if item.quick_to_learn],
        needs_practice=[item.skill for item in missing_items if item.needs_practice],
        nice_to_have=preferred_names,
        summary=summary,
    )