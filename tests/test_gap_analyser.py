"""Unit tests for Module 4: skill gap categorisation and annotations.

Pure deterministic tests: no LLM, no Ollama, no files.
"""

from __future__ import annotations

import pytest

from core.gap_analyser import analyse_skill_gaps
from core.skill_knowledge import families_for, find_related_evidence, learning_category
from models.analysis_schema import SkillGapReport
from models.job_schema import JobDescription
from models.resume_schema import ResumeProfile


def _jd(raw: dict) -> JobDescription:
    return JobDescription.model_validate(raw)


def _profile(raw: dict | None = None) -> ResumeProfile:
    return ResumeProfile.model_validate(raw or {})


def _sample_jd() -> JobDescription:
    return _jd(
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


def _status_map(report: SkillGapReport) -> dict[str, str]:
    statuses = {}
    for bucket in ("matched", "partial", "missing"):
        for item in getattr(report, bucket):
            statuses[item.skill] = bucket
    return statuses


class TestSpecExampleTable:
    def test_resume_with_only_core_skills(self):
        profile = _profile({"technical_skills": ["Python", "AWS", "Terraform", "Git"]})
        report = analyse_skill_gaps(profile, _sample_jd())
        statuses = _status_map(report)
        assert statuses == {
            "Python": "matched",
            "AWS": "matched",
            "Terraform": "matched",
            "Git": "matched",
            "Linux": "missing",
            "Docker": "missing",
            "Kubernetes": "missing",
        }
        assert report.critical_skills == ["Linux"]
        assert report.quick_to_learn == ["Linux", "Docker"]
        assert report.needs_practice == ["Kubernetes"]
        assert report.nice_to_have == ["Docker", "Kubernetes"]

    def test_kubernetes_partial_only_with_container_experience(self):
        profile = _profile(
            {
                "technical_skills": ["Python", "AWS", "Terraform", "Git"],
                "projects": [{"name": "Container lab", "technologies": ["Docker"]}],
            }
        )
        report = analyse_skill_gaps(profile, _sample_jd())
        statuses = _status_map(report)
        assert statuses["Docker"] == "matched"
        assert statuses["Kubernetes"] == "partial"
        kubernetes = report.partial[0]
        assert kubernetes.related_evidence == "Docker"
        assert kubernetes.related_family == "containers"
        assert kubernetes.reason == "related container experience ('Docker')"
        assert "Kubernetes" not in report.critical_skills
        assert "Kubernetes" not in report.needs_practice

    def test_real_sample_resume_matches_most_of_the_jd(self):
        profile = _profile(
            {
                "technical_skills": ["Python", "SQL", "Docker", "Git", "Linux", "AWS", "Terraform"],
                "projects": [{"name": "Portfolio", "technologies": ["Python", "Flask", "Docker", "AWS"]}],
            }
        )
        report = analyse_skill_gaps(profile, _sample_jd())
        statuses = _status_map(report)
        assert statuses["Linux"] == "matched"
        assert statuses["Docker"] == "matched"
        assert statuses["Kubernetes"] == "partial"
        assert report.missing == []
        assert report.critical_skills == []
        assert report.nice_to_have == ["Docker", "Kubernetes"]


class TestBucketAssignment:
    def test_importance_is_preserved_on_items(self):
        profile = _profile({"technical_skills": ["Python"]})
        report = analyse_skill_gaps(profile, _sample_jd())
        python = report.matched[0]
        assert python.importance == "mandatory"
        assert python.evidence == "Python"
        docker_missing = [item for item in report.missing if item.skill == "Docker"][0]
        assert docker_missing.importance == "preferred"
        assert docker_missing.critical is False

    def test_partial_from_the_base_matcher_keeps_evidence(self):
        jd = _jd({"technical_skills": [{"skill": "Terraform", "importance": "mandatory"}]})
        profile = _profile({"technical_skills": ["Terraform CLI"]})
        report = analyse_skill_gaps(profile, jd)
        item = report.partial[0]
        assert item.evidence == "Terraform CLI"
        assert item.reason == "partial evidence in resume ('Terraform CLI')"
        assert item.related_family is None

    def test_matched_preferred_is_nice_to_have(self):
        profile = _profile({"technical_skills": ["Python", "Docker"]})
        report = analyse_skill_gaps(profile, _sample_jd())
        assert "Docker" in report.nice_to_have
        assert all("Kubernetes" not in bucket for bucket in (report.matched,))

    def test_mandatory_partial_is_not_critical_but_summary_mentions_gaps(self):
        jd = _jd(
            {
                "technical_skills": [
                    {"skill": "Python", "importance": "mandatory"},
                    {"skill": "Kubernetes", "importance": "mandatory"},
                ]
            }
        )
        profile = _profile({"technical_skills": ["Python", "Docker"]})
        report = analyse_skill_gaps(profile, jd)
        assert report.critical_skills == []
        assert any("mandatory skills with no evidence" not in line for line in report.summary)

    def test_summary_counts(self):
        profile = _profile({"technical_skills": ["Python", "AWS", "Terraform", "Git"]})
        report = analyse_skill_gaps(profile, _sample_jd())
        assert report.summary[0] == "4 of 7 required skills evidenced exactly"
        assert report.summary[1] == "0 partial matches"
        assert report.summary[2] == "3 missing"
        assert report.summary[3] == "mandatory skills with no evidence: Linux"


class TestMissingAnnotations:
    def test_critical_is_mandatory_only(self):
        jd = _jd(
            {
                "technical_skills": [
                    {"skill": "Kafka", "importance": "mandatory"},
                    {"skill": "Redis", "importance": "preferred"},
                ]
            }
        )
        report = analyse_skill_gaps(_profile(), jd)
        assert report.critical_skills == ["Kafka"]
        kafka = report.missing[0]
        assert kafka.critical is True
        assert kafka.needs_practice is True
        redis = report.missing[1]
        assert redis.critical is False
        assert redis.needs_practice is True

    def test_quick_to_learn_and_practice_split(self):
        jd = _jd(
            {
                "technical_skills": [
                    {"skill": "Git", "importance": "mandatory"},
                    {"skill": "Docker", "importance": "preferred"},
                    {"skill": "Kubernetes", "importance": "mandatory"},
                    {"skill": "Rust", "importance": "mandatory"},
                ]
            }
        )
        report = analyse_skill_gaps(_profile(), jd)
        assert report.quick_to_learn == ["Git", "Docker"]
        assert report.needs_practice == ["Kubernetes"]
        assert report.critical_skills == ["Git", "Kubernetes", "Rust"]
        rust = [item for item in report.missing if item.skill == "Rust"][0]
        assert rust.quick_to_learn is False
        assert rust.needs_practice is False
        assert rust.critical is True

    def test_family_default_learning_applies_without_override(self):
        jd = _jd({"technical_skills": [{"skill": "CircleCI", "importance": "mandatory"}]})
        report = analyse_skill_gaps(_profile(), jd)
        assert report.needs_practice == ["CircleCI"]
        assert report.quick_to_learn == []


class TestKnowledgeBase:
    @pytest.mark.parametrize(
        ("skill", "expected"),
        [
            ("K8s", {"containers"}),
            ("EC2", {"cloud_aws"}),
            ("Terraform", {"infrastructure_as_code"}),
            ("Rust", set()),
        ],
    )
    def test_families_for(self, skill, expected):
        assert families_for(skill) == expected

    @pytest.mark.parametrize(
        ("skill", "expected"),
        [
            ("Git", "quick"),
            ("docker", "quick"),
            ("linux", "quick"),
            ("Kubernetes", "practice"),
            ("Terraform", "practice"),
            ("CircleCI", "practice"),
            ("Rust", None),
            ("totally-unknown-skill", None),
        ],
    )
    def test_learning_category(self, skill, expected):
        assert learning_category(skill) == expected

    def test_related_evidence_uses_family_membership(self):
        evidence, family = find_related_evidence("Kubernetes", ["Python", "Docker", "AWS"])
        assert (evidence, family) == ("Docker", "containers")

    def test_related_evidence_none_without_family(self):
        assert find_related_evidence("Linux", ["Python", "AWS", "Docker"]) is None
        assert find_related_evidence("Rust", ["Python", "AWS"]) is None

    def test_related_evidence_skips_identical_skill(self):
        assert find_related_evidence("Docker", ["Docker"]) is None


class TestOutputContract:
    def test_report_shape(self):
        report = analyse_skill_gaps(_profile({"technical_skills": ["Python"]}), _sample_jd())
        payload = report.model_dump()
        assert set(payload) == {
            "matched",
            "partial",
            "missing",
            "critical_skills",
            "quick_to_learn",
            "needs_practice",
            "nice_to_have",
            "summary",
        }
        item = payload["matched"][0]
        assert set(item) == {
            "skill",
            "importance",
            "status",
            "evidence",
            "related_evidence",
            "related_family",
            "reason",
            "critical",
            "quick_to_learn",
            "needs_practice",
        }

    def test_empty_jd_gives_empty_report(self):
        report = analyse_skill_gaps(_profile(), _jd({}))
        assert report == SkillGapReport()