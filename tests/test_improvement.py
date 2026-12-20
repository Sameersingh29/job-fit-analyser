"""Unit tests for Module 5: deterministic suggestions and the grounding guardrail.

LLM interaction is mocked; the guardrail and every deterministic section run
for real.
"""

from __future__ import annotations

import json

import pytest

from config import settings
from core import improvement_engine, llm_service
from core.gap_analyser import analyse_skill_gaps
from core.improvement_engine import (
    build_improvement_report,
    detect_sections,
    find_missing_keywords,
    find_projects_to_highlight,
    find_weak_bullet_candidates,
    recommend_section_order,
    suggest_resume_improvements,
)
from models.analysis_schema import SkillGapReport
from models.job_schema import JobDescription
from models.resume_schema import ResumeProfile

WEAK_RESUME_TEXT = """Alex Kumar
alex.kumar@example.com

SUMMARY
Final-year engineering student with hands-on cloud and automation
experience gained through internships and self-driven projects.

TECHNICAL SKILLS
Python, SQL, Docker, Git, Linux, AWS, Terraform

EXPERIENCE
Cloud Engineering Intern - NimbusWorks (Jun 2024 - Dec 2024)
Worked on AWS infrastructure.
Responsible for managing the internal ticket queue.
Provisioned 12 AWS resources with Terraform in Git-based CI pipelines.

EDUCATION
B.Tech Computer Science, XYZ Institute of Technology, 2026

PROJECTS
Personal portfolio site - built with Python (Flask) and Docker,
deployed on AWS with automated TLS renewals and 99% uptime.

CERTIFICATIONS
AWS Cloud Practitioner (Amazon, 2025)
"""

JD = JobDescription.model_validate(
    {
        "job_title": "Junior Cloud Engineer",
        "technical_skills": [
            {"skill": "Python", "importance": "mandatory"},
            {"skill": "AWS", "importance": "mandatory"},
            {"skill": "Linux", "importance": "mandatory"},
            {"skill": "Terraform", "importance": "mandatory"},
            {"skill": "Git", "importance": "mandatory"},
            {"skill": "Docker", "importance": "preferred"},
            {"skill": "Kubernetes", "importance": "preferred"},
        ],
    }
)

PROFILE = ResumeProfile.model_validate(
    {
        "technical_skills": ["Python", "SQL", "Docker", "Git", "Linux", "AWS", "Terraform"],
        "experience": [{"role": "Cloud Engineering Intern", "start_date": "Jun 2024", "end_date": "Dec 2024"}],
        "education": ["B.Tech Computer Science"],
        "projects": [{"name": "Portfolio", "technologies": ["Python", "Flask", "Docker", "AWS"]}],
        "certifications": ["AWS Cloud Practitioner"],
    }
)


class TestSectionDetection:
    def test_sample_headers_in_document_order(self):
        assert [label for _, label in detect_sections(WEAK_RESUME_TEXT)] == [
            "Summary",
            "Skills",
            "Experience",
            "Education",
            "Projects",
            "Certifications",
        ]

    def test_positions_point_at_header_lines(self):
        sections = detect_sections(WEAK_RESUME_TEXT)
        lines = [line.strip() for line in WEAK_RESUME_TEXT.splitlines() if line.strip()]
        for index, label in sections:
            assert lines[index].lower().rstrip(":") in {alias for alias, target in improvement_engine.SECTION_ALIASES if target == label}

    def test_no_headers_returns_empty(self):
        assert detect_sections("Just some free text without any headers at all.") == []


class TestSectionOrder:
    def test_entry_level_profile_moves_education_up(self):
        suggestion = recommend_section_order(PROFILE, WEAK_RESUME_TEXT)
        assert suggestion is not None
        assert suggestion.detected_order == ["Summary", "Skills", "Experience", "Education", "Projects", "Certifications"]
        assert suggestion.recommended_order == ["Summary", "Education", "Skills", "Experience", "Projects", "Certifications"]
        assert "entry-level" in suggestion.reason

    def test_experienced_profile_leads_with_experience(self):
        profile = ResumeProfile.model_validate(
            {
                "experience": [
                    {"role": "Engineer", "start_date": "Jan 2015", "end_date": "Dec 2024"},
                ]
            }
        )
        suggestion = recommend_section_order(profile, WEAK_RESUME_TEXT)
        assert suggestion is not None
        assert suggestion.recommended_order[0] == "Summary"
        assert suggestion.recommended_order[1] == "Experience"
        assert suggestion.detected_order[1] == "Skills"

    def test_matching_order_returns_none(self):
        text = "\n".join(
            [
                "SUMMARY",
                "EXPERIENCE",
                "PROJECTS",
                "SKILLS",
                "EDUCATION",
                "CERTIFICATIONS",
            ]
        )
        profile = ResumeProfile.model_validate(
            {"experience": [{"role": "Engineer", "start_date": "Jan 2015", "end_date": "Dec 2024"}]}
        )
        assert recommend_section_order(profile, text) is None

    def test_no_headers_returns_none(self):
        assert recommend_section_order(PROFILE, "free text only") is None


class TestWeakBullets:
    def _lines_and_headers(self, text):
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        sections = detect_sections(text)
        headers = {index for index, _ in sections}
        return lines, sections, headers

    def test_weak_markers_and_unquantified_short_lines(self):
        lines, sections, headers = self._lines_and_headers(WEAK_RESUME_TEXT)
        candidates = find_weak_bullet_candidates(lines, sections, headers)
        assert "Worked on AWS infrastructure." in candidates
        assert "Responsible for managing the internal ticket queue." in candidates

    def test_quantified_and_long_lines_are_not_weak(self):
        lines, sections, headers = self._lines_and_headers(WEAK_RESUME_TEXT)
        candidates = find_weak_bullet_candidates(lines, sections, headers)
        assert "Provisioned 12 AWS resources with Terraform in Git-based CI pipelines." not in candidates
        assert not any(candidate.startswith("Final-year") for candidate in candidates)
        assert not any("Alex Kumar" in candidate for candidate in candidates)

    def test_headers_and_other_sections_excluded(self):
        lines, sections, headers = self._lines_and_headers(WEAK_RESUME_TEXT)
        candidates = find_weak_bullet_candidates(lines, sections, headers)
        assert not any(candidate.strip(":").lower() in {"experience", "summary"} for candidate in candidates)
        assert not any("Python, SQL" in candidate for candidate in candidates)


class TestAchievementOpportunities:
    def test_unquantified_lines_get_hints(self):
        report = build_improvement_report(PROFILE, JD, WEAK_RESUME_TEXT, analyse_skill_gaps(PROFILE, JD), {})
        opportunities = report.achievement_opportunities
        originals = [item.original for item in opportunities]
        assert "Worked on AWS infrastructure." in originals
        assert "Responsible for managing the internal ticket queue." in originals
        managed = [item for item in opportunities if item.original.startswith("Responsible")][0]
        assert managed.location == "Experience"
        assert managed.metric_hints == ["scale (systems, servers or users)"]
        assert managed.suggestion.startswith("Quantify the outcome")

    def test_quantified_lines_excluded(self):
        report = build_improvement_report(PROFILE, JD, WEAK_RESUME_TEXT, analyse_skill_gaps(PROFILE, JD), {})
        originals = [item.original for item in report.achievement_opportunities]
        assert "Provisioned 12 AWS resources with Terraform in Git-based CI pipelines." not in originals
        assert not any("99%" in original for original in originals)


class TestMissingKeywords:
    def test_missing_and_partial_become_keywords(self):
        gap_report = analyse_skill_gaps(PROFILE, JD)
        keywords = find_missing_keywords(gap_report)
        by_keyword = {item.keyword: item for item in keywords}
        assert by_keyword["Kubernetes"].status == "partial"
        assert by_keyword["Kubernetes"].evidence == "Docker"
        assert "related 'Docker' experience" in by_keyword["Kubernetes"].where_to_add
        assert all(item.keyword != "Python" for item in keywords)

    def test_clean_gap_report_gives_no_keywords(self):
        assert find_missing_keywords(SkillGapReport()) == []


class TestProjectsToHighlight:
    def test_ranked_by_relevance(self):
        highlights = find_projects_to_highlight(PROFILE, JD)
        assert highlights[0].project == "Portfolio"
        assert highlights[0].matched_count >= 3
        assert "Python" in highlights[0].relevant_skills
        assert len(highlights) <= settings.MAX_PROJECT_HIGHLIGHTS

    def test_no_jd_skills_gives_nothing(self):
        assert find_projects_to_highlight(PROFILE, JobDescription()) == []

    def test_irrelevant_project_excluded(self):
        profile = ResumeProfile.model_validate(
            {
                "projects": [
                    {"name": "Portfolio", "technologies": ["Python", "Docker"]},
                    {"name": "Cooking blog", "technologies": ["WordPress"]},
                ]
            }
        )
        highlights = find_projects_to_highlight(profile, JD)
        assert [item.project for item in highlights] == ["Portfolio"]


class TestGuardrail:
    def _raw(self, original, suggested, reason=None):
        return {"bullet_rewrites": [{"original": original, "suggested": suggested, "reason": reason}]}

    def test_grounded_rewrite_survives(self):
        raw = self._raw(
            "Worked on AWS infrastructure.",
            "Managed AWS cloud infrastructure and automated deployment workflows using Terraform.",
            "weak opener",
        )
        report = build_improvement_report(PROFILE, JD, WEAK_RESUME_TEXT, analyse_skill_gaps(PROFILE, JD), raw)
        assert len(report.bullet_rewrites) == 1
        rewrite = report.bullet_rewrites[0]
        assert rewrite.suggested == raw["bullet_rewrites"][0]["suggested"]
        assert rewrite.original == "Worked on AWS infrastructure."
        assert report.guardrail_notes == []

    def test_fabricated_metric_is_dropped(self):
        raw = self._raw(
            "Worked on AWS infrastructure.",
            "Managed AWS infrastructure and cut costs by 35% using Terraform.",
        )
        report = build_improvement_report(PROFILE, JD, WEAK_RESUME_TEXT, analyse_skill_gaps(PROFILE, JD), raw)
        assert report.bullet_rewrites == []
        assert any("metric 35" in note for note in report.guardrail_notes)

    def test_existing_numbers_may_be_reused(self):
        raw = self._raw(
            "Worked on AWS infrastructure.",
            "Managed the AWS infrastructure behind 12 provisioned resources.",
        )
        report = build_improvement_report(PROFILE, JD, WEAK_RESUME_TEXT, analyse_skill_gaps(PROFILE, JD), raw)
        assert len(report.bullet_rewrites) == 1

    def test_unknown_technology_is_dropped(self):
        raw = self._raw(
            "Worked on AWS infrastructure.",
            "Migrated services to Kafka streams and GraphQL federation.",
        )
        report = build_improvement_report(PROFILE, JD, WEAK_RESUME_TEXT, analyse_skill_gaps(PROFILE, JD), raw)
        assert report.bullet_rewrites == []
        assert any("no skill or term evidenced" in note for note in report.guardrail_notes)

    def test_original_not_in_resume_is_dropped(self):
        raw = self._raw(
            "Led a 50-engineer platform team.",
            "Led a 50-engineer platform team delivering cloud migrations.",
        )
        report = build_improvement_report(PROFILE, JD, WEAK_RESUME_TEXT, analyse_skill_gaps(PROFILE, JD), raw)
        assert report.bullet_rewrites == []
        assert any("original not found in resume" in note for note in report.guardrail_notes)

    def test_irrelevant_content_must_quote_the_resume(self):
        raw = {
            "irrelevant_content": [
                {"content": "Responsible for managing the internal ticket queue.", "reason": "not relevant to cloud work"},
                {"content": "Once won a baking contest.", "reason": "irrelevant"},
            ]
        }
        report = build_improvement_report(PROFILE, JD, WEAK_RESUME_TEXT, analyse_skill_gaps(PROFILE, JD), raw)
        assert [item.content for item in report.irrelevant_content] == ["Responsible for managing the internal ticket queue."]
        assert any("quote not found in resume" in note for note in report.guardrail_notes)

    def test_empty_llm_items_ignored(self):
        raw = {"bullet_rewrites": [{"original": None, "suggested": "x"}], "irrelevant_content": [{"content": " "}]}
        report = build_improvement_report(PROFILE, JD, WEAK_RESUME_TEXT, analyse_skill_gaps(PROFILE, JD), raw)
        assert report.bullet_rewrites == [] and report.irrelevant_content == []


class TestFullPipeline:
    def test_suggest_resume_improvements_merges_everything(self, monkeypatch):
        raw = {
            "irrelevant_content": [
                {"content": "Responsible for managing the internal ticket queue.", "reason": "not relevant"}
            ],
            "bullet_rewrites": [
                {
                    "original": "Worked on AWS infrastructure.",
                    "suggested": "Managed AWS cloud infrastructure and automated deployment workflows using Terraform.",
                    "reason": "weak opener",
                }
            ],
        }
        monkeypatch.setattr(llm_service, "extract_improvement_suggestions", lambda *args: raw)
        gap_report = analyse_skill_gaps(PROFILE, JD)
        report = suggest_resume_improvements(WEAK_RESUME_TEXT, PROFILE, JD, gap_report)
        assert isinstance(report, type(report))
        assert report.bullet_rewrites[0].suggested.startswith("Managed AWS cloud infrastructure")
        assert report.irrelevant_content[0].reason == "not relevant"
        assert report.missing_keywords[0].keyword == "Kubernetes"
        assert report.weak_bullet_candidates == [
            "Worked on AWS infrastructure.",
            "Responsible for managing the internal ticket queue.",
        ]
        assert report.projects_to_highlight[0].project == "Portfolio"
        assert report.section_order is not None
        assert report.guardrail_notes == []

    def test_prompt_contains_all_context(self):
        prompt = llm_service.build_improvement_prompt(
            "RESUME", "RESUME_JSON", "JD_JSON", "GAP_JSON", "- weak bullet"
        )
        for fragment in ("RESUME", "RESUME_JSON", "JD_JSON", "GAP_JSON", "- weak bullet"):
            assert fragment in prompt
        for placeholder in ("__RESUME_TEXT__", "__RESUME_JSON__", "__JD_JSON__", "__GAP_JSON__", "__WEAK_BULLETS__"):
            assert placeholder not in prompt

    def test_extraction_retries_then_succeeds(self, monkeypatch):
        raw = json.dumps({"irrelevant_content": [], "bullet_rewrites": []})
        responses = iter(["nope", raw])
        monkeypatch.setattr(
            llm_service,
            "_chat",
            lambda messages: next(responses),
        )
        result = llm_service.extract_improvement_suggestions("r", "rj", "j", "g", "w")
        assert result == {"irrelevant_content": [], "bullet_rewrites": []}

    def test_extraction_unrelated_json_rejected(self, monkeypatch):
        monkeypatch.setattr(llm_service, "_chat", lambda messages: '{"unrelated": true}')
        monkeypatch.setattr(llm_service.settings, "MAX_EXTRACTION_ATTEMPTS", 1)
        with pytest.raises(llm_service.LLMError, match="improvement suggestion"):
            llm_service.extract_improvement_suggestions("r", "rj", "j", "g", "w")


class TestOutputContract:
    def test_report_shape(self):
        report = build_improvement_report(PROFILE, JD, WEAK_RESUME_TEXT, analyse_skill_gaps(PROFILE, JD), {})
        payload = report.model_dump()
        assert set(payload) == {
            "irrelevant_content",
            "missing_keywords",
            "weak_bullet_candidates",
            "bullet_rewrites",
            "achievement_opportunities",
            "projects_to_highlight",
            "section_order",
            "guardrail_notes",
        }
        assert payload["projects_to_highlight"][0]["matched_count"] >= 3
        assert set(payload["projects_to_highlight"][0]) == {
            "project",
            "reason",
            "relevant_skills",
            "matched_count",
        }