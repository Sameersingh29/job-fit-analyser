"""Module 7 pipeline: JobFitAnalysis (+ gap/improvement context) -> advisory verdict.

Pure Python, no LLM: the conclusion is assembled deterministically from the
Module 3 score, Module 4 gap report and Module 5 improvement report, so every
claim traces back to computed evidence. Band cutoffs live in
settings.RECOMMENDATION_BANDS; the output always carries the advisory
disclaimer.
"""

from __future__ import annotations

from config import settings
from models.analysis_schema import (
    ApplicationRecommendation,
    JobFitAnalysis,
    SkillGapReport,
)
from models.resume_schema import ResumeProfile
from models.suggestion_schema import ImprovementReport

__all__ = ["recommend_application", "band_for_score"]

DISCLAIMER = "This recommendation is an advisory assessment, not a prediction of shortlisting or hiring."

HEADLINE_PHRASES = {
    "Strong match": "Worth applying",
    "Good match": "Worth applying",
    "Moderate match": "Possible fit",
    "Weak match": "Not recommended yet",
}


def band_for_score(score: float) -> tuple[str, str]:
    """Map the overall score to (band, advice) via settings.RECOMMENDATION_BANDS."""
    for threshold, band, advice in settings.RECOMMENDATION_BANDS:
        if score >= threshold:
            return band, advice
    return settings.RECOMMENDATION_BANDS[-1][1], settings.RECOMMENDATION_BANDS[-1][2]


def _strengths(analysis: JobFitAnalysis, profile: ResumeProfile | None) -> list[str]:
    phrases: list[str] = []
    for component in analysis.components:
        if not component.active or component.raw_score is None:
            continue
        raw = component.raw_score
        name = component.component
        if name == "technical_skills" and raw >= 0.6:
            phrases.append(
                "strong technical skills alignment" if raw >= 0.8 else "good technical skills alignment"
            )
        elif name == "experience" and raw >= 0.6:
            if profile is not None and profile.experience and all(
                entry.is_internship for entry in profile.experience
            ):
                phrases.append("relevant internship experience")
            else:
                phrases.append("relevant experience")
        elif name == "projects" and raw >= 0.7:
            phrases.append("good project relevance")
        elif name == "education" and raw >= 0.99:
            phrases.append("education requirement met")
        elif name == "certifications" and raw >= 0.5:
            phrases.append("relevant certifications")
        elif name == "responsibilities" and raw >= 0.7:
            phrases.append("responsibilities overlap with the role")
    return phrases[:3]


def _gaps(gap_report: SkillGapReport | None, analysis: JobFitAnalysis) -> list[str]:
    if gap_report is None:
        gaps: list[str] = []
        for component in analysis.components:
            if component.missing:
                gaps.append(f"no evidence for {component.label.lower()}: {', '.join(component.missing[:3])}")
        return gaps[:3]
    gaps = []
    if gap_report.critical_skills:
        gaps.append(f"critical gap: {', '.join(gap_report.critical_skills[:3])}")
    partial_names = [item.skill for item in gap_report.partial]
    if partial_names:
        gaps.append(f"partially evidenced: {', '.join(partial_names[:3])}")
    preferred_missing = [item.skill for item in gap_report.missing if not item.critical]
    if preferred_missing:
        gaps.append(f"minor gaps in preferred skills ({', '.join(preferred_missing[:3])})")
    return gaps[:3]


def _action_items(
    gap_report: SkillGapReport | None,
    improvement_report: ImprovementReport | None,
    analysis: JobFitAnalysis,
) -> list[str]:
    items: list[str] = []
    if gap_report is not None:
        items.extend(f"improve {skill} fundamentals" for skill in gap_report.quick_to_learn[:2])
        items.extend(
            f"build a small hands-on project using {skill}" for skill in gap_report.needs_practice[:1]
        )
    if improvement_report is not None and len(items) < 3:
        if improvement_report.projects_to_highlight:
            items.append(f"add more detail about {improvement_report.projects_to_highlight[0].project}")
        elif improvement_report.achievement_opportunities:
            location = improvement_report.achievement_opportunities[0].location or "your resume"
            items.append(f"add measurable outcomes to your {location} bullets")
    if len(items) < 3:
        matched: list[str] = []
        if gap_report is not None:
            matched = [item.skill for item in gap_report.matched if item.importance == "mandatory"]
        else:
            skills_component = analysis.component("technical_skills")
            if skills_component is not None:
                matched = [item.requirement for item in skills_component.matched]
        if matched:
            items.append(f"prepare for interview questions on {matched[0]}")
    return items[:3] or ["tailor your resume to this posting before applying"]


def recommend_application(
    analysis: JobFitAnalysis,
    gap_report: SkillGapReport | None = None,
    improvement_report: ImprovementReport | None = None,
    profile: ResumeProfile | None = None,
) -> ApplicationRecommendation:
    """Deterministic advisory conclusion: whether to apply and what to fix first."""
    band, advice = band_for_score(analysis.overall_score)
    strengths = _strengths(analysis, profile)
    gaps = _gaps(gap_report, analysis)
    parts = strengths + gaps
    phrase = HEADLINE_PHRASES.get(band, "Consider")
    headline = f"{phrase} — {', '.join(parts)}." if parts else f"{phrase}."
    return ApplicationRecommendation(
        band=band,
        advice=advice,
        headline=headline,
        strengths=strengths,
        gaps=gaps,
        action_items=_action_items(gap_report, improvement_report, analysis),
        overall_score=analysis.overall_score,
        disclaimer=DISCLAIMER,
    )