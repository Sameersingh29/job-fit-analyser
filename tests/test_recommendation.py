"""Unit tests for Module 7: recommendation bands, strengths, gaps, action items.

Pure deterministic tests: no LLM, no Ollama.
"""

from __future__ import annotations

import pytest

from config import settings
from core.recommendation_engine import band_for_score, recommend_application
from models.analysis_schema import (
    ComponentScore,
    JobFitAnalysis,
    SkillGapItem,
    SkillGapReport,
)
from models.resume_schema import ResumeProfile
from models.suggestion_schema import AchievementOpportunity, ImprovementReport, ProjectHighlight


def _component(name, raw, weight, points=None) -> ComponentScore:
    points = raw * weight * 100 if points is None else points
    return ComponentScore(
        component=name,
        label=name.replace("_", " ").title(),
        weight=weight,
        effective_weight=weight,
        active=True,
        raw_score=raw,
        weighted_points=points,
    )


def _illustrative_analysis() -> JobFitAnalysis:
    """The Module 3 80/100 example: 90/70/85/100/40/65 percent components."""
    return JobFitAnalysis(
        overall_score=80.0,
        fit_label="Good match",
        components=[
            _component("technical_skills", 0.9, 0.35, 31.5),
            _component("experience", 0.7, 0.20, 14.0),
            _component("projects", 0.85, 0.15, 12.75),
            _component("education", 1.0, 0.10, 10.0),
            _component("certifications", 0.4, 0.05, 2.0),
            _component("responsibilities", 0.65, 0.15, 9.75),
        ],
    )


def _gap(**overrides) -> SkillGapReport:
    data = {
        "matched": [
            SkillGapItem(skill="Python", importance="mandatory", status="matched", evidence="Python")
        ],
        "missing": [
            SkillGapItem(
                skill="Docker",
                importance="preferred",
                status="missing",
                quick_to_learn=True,
            )
        ],
        "critical_skills": [],
        "quick_to_learn": ["Docker"],
        "needs_practice": [],
        "nice_to_have": ["Docker"],
        "summary": ["1 of 2 required skills evidenced exactly", "0 partial matches", "1 missing"],
    }
    data.update(overrides)
    return SkillGapReport.model_validate(data)


class TestBandSelection:
    @pytest.mark.parametrize(
        ("score", "band", "advice"),
        [
            (100.0, "Strong match", "Apply"),
            (90.0, "Strong match", "Apply"),
            (89.9, "Good match", "Apply after minor improvements"),
            (80.0, "Good match", "Apply after minor improvements"),
            (79.9, "Moderate match", "Apply if interested, but address gaps"),
            (60.0, "Moderate match", "Apply if interested, but address gaps"),
            (59.9, "Weak match", "Consider other roles or build relevant experience first"),
            (0.0, "Weak match", "Consider other roles or build relevant experience first"),
        ],
    )
    def test_cutoffs_align_with_module_3(self, score, band, advice):
        assert band_for_score(score) == (band, advice)

    def test_bands_come_from_settings(self):
        assert settings.RECOMMENDATION_BANDS[0] == (90, "Strong match", "Apply")
        assert settings.RECOMMENDATION_BANDS[-1] == (
            0,
            "Weak match",
            "Consider other roles or build relevant experience first",
        )


class TestStrengths:
    def test_illustrative_components_yield_expected_phrases(self):
        analysis = _illustrative_analysis()
        recommendation = recommend_application(analysis)
        assert recommendation.strengths == [
            "strong technical skills alignment",
            "relevant experience",
            "good project relevance",
        ]

    def test_internship_only_profile_phrasing(self):
        profile = ResumeProfile.model_validate(
            {"experience": [{"role": "Intern", "is_internship": True}]}
        )
        analysis = JobFitAnalysis(
            overall_score=80.0,
            fit_label="Good match",
            components=[_component("experience", 0.7, 0.20)],
        )
        recommendation = recommend_application(analysis, profile=profile)
        assert recommendation.strengths == ["relevant internship experience"]

    def test_weak_components_yield_no_strengths(self):
        analysis = JobFitAnalysis(
            overall_score=30.0,
            fit_label="Poor match",
            components=[
                _component("technical_skills", 0.2, 0.35),
                _component("experience", 0.3, 0.20),
            ],
        )
        assert recommend_application(analysis).strengths == []


class TestGaps:
    def test_preferred_missing_only_is_minor(self):
        gap_report = _gap()
        recommendation = recommend_application(_illustrative_analysis(), gap_report=gap_report)
        assert recommendation.gaps == ["minor gaps in preferred skills (Docker)"]

    def test_critical_and_partial_gaps(self):
        gap_report = _gap(
            missing=[
                SkillGapItem(skill="Linux", importance="mandatory", status="missing", critical=True),
                SkillGapItem(skill="Docker", importance="preferred", status="missing", quick_to_learn=True),
            ],
            partial=[
                SkillGapItem(
                    skill="Kubernetes",
                    importance="preferred",
                    status="partial",
                    related_evidence="Docker",
                )
            ],
            critical_skills=["Linux"],
        )
        recommendation = recommend_application(_illustrative_analysis(), gap_report=gap_report)
        assert recommendation.gaps == [
            "critical gap: Linux",
            "partially evidenced: Kubernetes",
            "minor gaps in preferred skills (Docker)",
        ]

    def test_no_gap_report_falls_back_to_component_missing(self):
        analysis = _illustrative_analysis()
        analysis.components[0].missing = ["Ansible"]
        recommendation = recommend_application(analysis)
        assert recommendation.gaps == ["no evidence for technical skills: Ansible"]


class TestActionItems:
    def test_quick_wins_first_then_practice(self):
        gap_report = _gap(
            quick_to_learn=["Docker", "Linux"],
            needs_practice=["Kubernetes"],
        )
        recommendation = recommend_application(_illustrative_analysis(), gap_report=gap_report)
        assert recommendation.action_items == [
            "improve Docker fundamentals",
            "improve Linux fundamentals",
            "build a small hands-on project using Kubernetes",
        ]

    def test_improvement_report_items_follow(self):
        improvement = ImprovementReport(
            projects_to_highlight=[ProjectHighlight(project="Portfolio", matched_count=3)]
        )
        recommendation = recommend_application(
            _illustrative_analysis(), gap_report=_gap(), improvement_report=improvement
        )
        assert recommendation.action_items == [
            "improve Docker fundamentals",
            "add more detail about Portfolio",
            "prepare for interview questions on Python",
        ]

    def test_interview_prep_fallback_uses_matched_mandatory_skill(self):
        gap_report = _gap(quick_to_learn=[], missing=[])
        recommendation = recommend_application(_illustrative_analysis(), gap_report=gap_report)
        assert recommendation.action_items == ["prepare for interview questions on Python"]

    def test_no_evidence_at_all_gives_generic_action(self):
        recommendation = recommend_application(JobFitAnalysis(overall_score=10.0, fit_label="Poor match"))
        assert recommendation.action_items == ["tailor your resume to this posting before applying"]


class TestRecommendationContract:
    def test_illustrative_good_match_output(self):
        recommendation = recommend_application(_illustrative_analysis(), gap_report=_gap())
        assert recommendation.band == "Good match"
        assert recommendation.advice == "Apply after minor improvements"
        assert recommendation.headline == (
            "Worth applying — strong technical skills alignment, relevant experience, "
            "good project relevance, minor gaps in preferred skills (Docker)."
        )
        assert recommendation.overall_score == 80.0
        assert recommendation.disclaimer == (
            "This recommendation is an advisory assessment, not a prediction of shortlisting or hiring."
        )

    def test_weak_match_headline(self):
        analysis = JobFitAnalysis(
            overall_score=35.0,
            fit_label="Poor match",
            components=[_component("technical_skills", 0.2, 0.35)],
        )
        recommendation = recommend_application(analysis)
        assert recommendation.band == "Weak match"
        assert recommendation.advice == "Consider other roles or build relevant experience first"
        assert recommendation.headline == "Not recommended yet."

    def test_shape(self):
        payload = recommend_application(_illustrative_analysis(), gap_report=_gap()).model_dump()
        assert set(payload) == {
            "band",
            "advice",
            "headline",
            "strengths",
            "gaps",
            "action_items",
            "overall_score",
            "disclaimer",
        }