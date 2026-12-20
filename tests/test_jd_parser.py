"""Unit tests for Module 2: schema normalisation, warnings, skill split, pipeline.

No live Ollama server is needed. LLM interaction lives in llm_service and is
covered (with mocks) here and in test_llm_output.py.
"""

from __future__ import annotations

import json

import pytest

from config import settings
from core import jd_parser, llm_service
from core.jd_parser import (
    EmptyJobDescriptionError,
    build_extraction_warnings,
    build_job_description,
    parse_job_description,
    split_skills_by_importance,
    validate_job_description_text,
)
from models.job_schema import (
    IMPORTANCE_MANDATORY,
    IMPORTANCE_PREFERRED,
    JobDescription,
)

JD_SAMPLE = (
    "We are looking for a Junior Cloud Engineer with 0-2 years of experience. "
    "Candidates should have knowledge of Python, AWS, Linux, Terraform and Git. "
    "Experience with Docker and Kubernetes is preferred. "
    "A B.Tech in Computer Science or a related field is required."
)

SKILLS_EVIDENCE = "Candidates should have knowledge of Python, AWS, Linux, Terraform and Git."
PREFERRED_EVIDENCE = "Experience with Docker and Kubernetes is preferred."
EDUCATION_EVIDENCE = "A B.Tech in Computer Science or a related field is required."


def spec_example_raw() -> dict:
    return {
        "job_title": "Junior Cloud Engineer",
        "location": None,
        "salary": None,
        "experience": {"minimum_years": 0, "maximum_years": 2},
        "education": {
            "required": True,
            "qualifications": ["B.Tech Computer Science", "B.Tech related field"],
            "evidence": EDUCATION_EVIDENCE,
        },
        "technical_skills": [
            {"skill": "Python", "importance": "mandatory", "evidence": SKILLS_EVIDENCE},
            {"skill": "AWS", "importance": "mandatory", "evidence": SKILLS_EVIDENCE},
            {"skill": "Linux", "importance": "mandatory", "evidence": SKILLS_EVIDENCE},
            {"skill": "Terraform", "importance": "mandatory", "evidence": SKILLS_EVIDENCE},
            {"skill": "Git", "importance": "mandatory", "evidence": SKILLS_EVIDENCE},
            {"skill": "Docker", "importance": "preferred", "evidence": PREFERRED_EVIDENCE},
            {"skill": "Kubernetes", "importance": "preferred", "evidence": PREFERRED_EVIDENCE},
        ],
        "responsibilities": [],
        "certifications": [],
        "domain_knowledge": ["Cloud Engineering"],
        "other_requirements": [],
    }


class TestSchemaDefaults:
    def test_empty_model_has_null_and_empty_lists(self):
        jd = JobDescription()
        assert jd.job_title is None
        assert jd.location is None
        assert jd.salary is None
        assert jd.experience.minimum_years is None
        assert jd.experience.maximum_years is None
        assert jd.education.required is False
        assert jd.education.qualifications == []
        assert jd.education.evidence is None
        assert jd.technical_skills == []
        assert jd.responsibilities == []
        assert jd.certifications == []
        assert jd.domain_knowledge == []
        assert jd.other_requirements == []
        assert jd.extraction_warnings == []

    def test_unknown_fields_never_invented(self):
        raw = spec_example_raw()
        del raw["location"]
        del raw["salary"]
        del raw["certifications"]
        jd = JobDescription.model_validate(raw)
        assert jd.location is None
        assert jd.salary is None
        assert jd.certifications == []


class TestSchemaNormalisation:
    def test_lenient_raw_output_is_normalised(self):
        raw = {
            "job_title": {"value": "Data Engineer"},
            "location": 42,
            "experience": "0-2 years of experience",
            "education": "B.Tech Computer Science",
            "technical_skills": [{"name": "Python"}, "aws", "Python", None, 7, ""],
            "certifications": "AWS Solutions Architect",
            "responsibilities": "Deploy and maintain services",
            "unknown_field": "ignored",
        }
        jd = JobDescription.model_validate(raw)
        assert jd.job_title == "Data Engineer"
        assert jd.location == "42"
        assert jd.experience.minimum_years == 0
        assert jd.experience.maximum_years == 2
        assert jd.education.qualifications == ["B.Tech Computer Science"]
        assert [item.skill for item in jd.technical_skills] == ["Python", "aws", "7"]
        assert jd.certifications[0].name == "AWS Solutions Architect"
        assert jd.responsibilities == ["Deploy and maintain services"]

    @pytest.mark.parametrize(
        ("raw_importance", "expected"),
        [
            ("mandatory", IMPORTANCE_MANDATORY),
            ("Mandatory", IMPORTANCE_MANDATORY),
            ("required", IMPORTANCE_MANDATORY),
            ("Must have", IMPORTANCE_MANDATORY),
            ("preferred", IMPORTANCE_PREFERRED),
            ("Preferred.", IMPORTANCE_PREFERRED),
            ("NICE TO HAVE", IMPORTANCE_PREFERRED),
            ("a plus", IMPORTANCE_PREFERRED),
            ("strongly preferred", IMPORTANCE_PREFERRED),
            ("bananas", IMPORTANCE_MANDATORY),
            (None, IMPORTANCE_MANDATORY),
        ],
    )
    def test_importance_normalised_to_two_values(self, raw_importance, expected):
        jd = JobDescription.model_validate(
            {"technical_skills": [{"skill": "AWS", "importance": raw_importance}]}
        )
        assert jd.technical_skills[0].importance == expected

    def test_skill_dedup_is_case_insensitive(self):
        jd = JobDescription.model_validate(
            {"technical_skills": ["Docker", "docker", "DOCKER", {"skill": "Docker", "importance": "preferred"}]}
        )
        assert len(jd.technical_skills) == 1
        assert jd.technical_skills[0].skill == "Docker"
        assert jd.technical_skills[0].importance == IMPORTANCE_MANDATORY

    def test_certification_dedup_is_case_insensitive(self):
        jd = JobDescription.model_validate(
            {"certifications": ["AWS CCP", {"name": "aws ccp", "importance": "preferred"}]}
        )
        assert len(jd.certifications) == 1
        assert jd.certifications[0].name == "AWS CCP"
        assert jd.certifications[0].importance == IMPORTANCE_MANDATORY

    def test_nameless_skill_items_dropped(self):
        jd = JobDescription.model_validate(
            {"technical_skills": [{"importance": "preferred"}, {"skill": "  "}, "Kafka"]}
        )
        assert [item.skill for item in jd.technical_skills] == ["Kafka"]

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            (3, 3),
            (2.9, 2),
            ("5", 5),
            ("at least 3 years", 3),
            ("no clue", None),
            (None, None),
            (True, None),
        ],
    )
    def test_years_coerced(self, raw, expected):
        jd = JobDescription.model_validate({"experience": {"minimum_years": raw}})
        assert jd.experience.minimum_years == expected

    def test_experience_string_range(self):
        jd = JobDescription.model_validate({"experience": "2-4 years"})
        assert jd.experience.minimum_years == 2
        assert jd.experience.maximum_years == 4

    def test_education_bool_and_list_forms(self):
        as_bool = JobDescription.model_validate({"education": True})
        assert as_bool.education.required is True
        as_list = JobDescription.model_validate({"education": ["B.Sc", "B.Sc", "M.Sc"]})
        assert as_list.education.qualifications == ["B.Sc", "M.Sc"]
        assert as_list.education.required is False


class TestBuildJobDescription:
    def test_min_max_years_are_swapped_in_warning_pass(self):
        raw = spec_example_raw()
        raw["experience"] = {"minimum_years": 5, "maximum_years": 2}
        jd = build_job_description(raw)
        assert jd.experience.minimum_years == 5
        build_extraction_warnings(jd, JD_SAMPLE)
        assert jd.experience.minimum_years == 2
        assert jd.experience.maximum_years == 5

    def test_spec_example_builds_expected_model(self):
        jd = build_job_description(spec_example_raw())
        assert jd.job_title == "Junior Cloud Engineer"
        assert jd.experience.minimum_years == 0
        assert jd.experience.maximum_years == 2
        assert jd.education.required is True
        mandatory, preferred = split_skills_by_importance(jd)
        assert mandatory == ["Python", "AWS", "Linux", "Terraform", "Git"]
        assert preferred == ["Docker", "Kubernetes"]


class TestSplitSkillsByImportance:
    def test_empty_jd(self):
        assert split_skills_by_importance(JobDescription()) == ([], [])

    def test_unknown_importance_counts_as_mandatory(self):
        jd = JobDescription.model_validate(
            {"technical_skills": [{"skill": "Git", "importance": "weird"}]}
        )
        assert split_skills_by_importance(jd) == (["Git"], [])


class TestExtractionWarnings:
    def test_empty_jd_flags_everything(self):
        jd = JobDescription()
        warnings = build_extraction_warnings(jd, "irrelevant")
        assert warnings == [
            "location not specified",
            "salary not specified",
            "experience not specified",
            "education not specified",
            "technical_skills not specified",
            "responsibilities not listed",
            "certifications not listed",
            "domain_knowledge not specified",
        ]

    def test_spec_example_matches_expected_warnings(self):
        jd = build_job_description(spec_example_raw())
        warnings = build_extraction_warnings(jd, JD_SAMPLE)
        assert warnings == [
            "location not specified",
            "salary not specified",
            "responsibilities not listed",
            "certifications not listed",
            "domain_knowledge derived from job_title",
        ]

    def test_complete_jd_has_no_warnings(self):
        raw = spec_example_raw()
        raw["location"] = "Bengaluru, India"
        raw["salary"] = "₹6-10 LPA"
        raw["responsibilities"] = ["Provision cloud infrastructure"]
        raw["certifications"] = [
            {"name": "AWS Solutions Architect", "importance": "preferred", "evidence": "certification preferred"}
        ]
        jd = build_job_description(raw)
        warnings = build_extraction_warnings(jd, JD_SAMPLE + " The team owns cloud engineering across the stack.")
        assert warnings == []

    def test_missing_evidence_is_flagged(self):
        raw = spec_example_raw()
        raw["technical_skills"][0]["evidence"] = None
        raw["education"]["evidence"] = None
        jd = build_job_description(raw)
        warnings = build_extraction_warnings(jd, JD_SAMPLE)
        assert "technical skill 'Python' has no evidence" in warnings
        assert "education requirements have no evidence" in warnings

    def test_domain_knowledge_in_body_is_not_flagged(self):
        raw = spec_example_raw()
        jd = build_job_description(raw)
        text = JD_SAMPLE + " The team owns cloud engineering across the stack."
        warnings = build_extraction_warnings(jd, text)
        assert "domain_knowledge derived from job_title" not in warnings

    def test_inverted_years_warning(self):
        raw = spec_example_raw()
        raw["experience"] = {"minimum_years": 5, "maximum_years": 2}
        jd = build_job_description(raw)
        warnings = build_extraction_warnings(jd, JD_SAMPLE)
        assert "values swapped" in warnings[0]


class TestValidateJdText:
    def test_short_text_raises(self):
        with pytest.raises(EmptyJobDescriptionError, match="too short"):
            validate_job_description_text("Hiring dev. Must know Python.")

    def test_none_raises(self):
        with pytest.raises(EmptyJobDescriptionError):
            validate_job_description_text(None)

    def test_sample_passes(self):
        assert validate_job_description_text(JD_SAMPLE) == JD_SAMPLE

    def test_min_words_setting_is_respected(self, monkeypatch):
        monkeypatch.setattr(settings, "MIN_JD_WORDS", 1000)
        with pytest.raises(EmptyJobDescriptionError):
            validate_job_description_text(JD_SAMPLE)


class TestPrompt:
    def test_prompt_contains_schema_and_jd_text(self):
        prompt = llm_service.build_jd_extraction_prompt("MY JOB DESCRIPTION")
        assert "MY JOB DESCRIPTION" in prompt
        assert "job_title" in prompt
        assert "importance" in prompt
        assert "__JOB_DESCRIPTION_TEXT__" not in prompt

    def test_resume_prompt_builder_unchanged(self):
        prompt = llm_service.build_extraction_prompt("MY RESUME")
        assert "MY RESUME" in prompt
        assert "__RESUME_TEXT__" not in prompt


def _fake_chat(responses):
    calls = {"count": 0}

    def fake_chat(messages):
        calls["count"] += 1
        return responses[min(calls["count"] - 1, len(responses) - 1)]

    return fake_chat, calls


VALID_JD_JSON = json.dumps(spec_example_raw())


class TestExtractJobRequirements:
    def test_valid_first_response(self, monkeypatch):
        fake, calls = _fake_chat([VALID_JD_JSON])
        monkeypatch.setattr(llm_service, "_chat", fake)
        assert llm_service.extract_job_requirements("jd text") == spec_example_raw()
        assert calls["count"] == 1

    def test_retry_recovers_from_invalid_json(self, monkeypatch):
        fake, calls = _fake_chat(["no json here", VALID_JD_JSON])
        monkeypatch.setattr(llm_service, "_chat", fake)
        result = llm_service.extract_job_requirements("jd text")
        assert result["job_title"] == "Junior Cloud Engineer"
        assert calls["count"] == 2

    def test_retry_exhaustion_raises(self, monkeypatch):
        monkeypatch.setattr(llm_service, "_chat", _fake_chat(["still not json"])[0])
        monkeypatch.setattr(llm_service.settings, "MAX_EXTRACTION_ATTEMPTS", 2)
        with pytest.raises(llm_service.LLMError, match="2 attempts"):
            llm_service.extract_job_requirements("jd text")

    def test_unrelated_json_is_rejected(self, monkeypatch):
        monkeypatch.setattr(llm_service, "_chat", _fake_chat(['{"unrelated": true}'])[0])
        with pytest.raises(llm_service.LLMError):
            llm_service.extract_job_requirements("jd text")

    def test_connection_error_raises_clear_message(self, monkeypatch):
        def boom(messages):
            raise ConnectionError("connection refused")

        monkeypatch.setattr(llm_service, "_chat", boom)
        with pytest.raises(llm_service.LLMError, match="Ollama"):
            llm_service.extract_job_requirements("jd text")


class TestParseJobDescription:
    def test_full_pipeline(self, monkeypatch):
        monkeypatch.setattr(llm_service, "extract_job_requirements", lambda text: spec_example_raw())
        jd = parse_job_description(JD_SAMPLE)
        assert isinstance(jd, JobDescription)
        assert jd.job_title == "Junior Cloud Engineer"
        assert len(jd.technical_skills) == 7
        assert jd.extraction_warnings == [
            "location not specified",
            "salary not specified",
            "responsibilities not listed",
            "certifications not listed",
            "domain_knowledge derived from job_title",
        ]

    def test_short_input_raises_before_llm_call(self, monkeypatch):
        def explode(text):
            raise AssertionError("LLM must not be called for invalid input")

        monkeypatch.setattr(llm_service, "extract_job_requirements", explode)
        with pytest.raises(EmptyJobDescriptionError):
            parse_job_description("too short")

    def test_model_dump_shape(self):
        jd = JobDescription.model_validate(spec_example_raw())
        payload = jd.model_dump()
        assert set(payload) == {
            "job_title",
            "location",
            "salary",
            "experience",
            "education",
            "technical_skills",
            "responsibilities",
            "certifications",
            "domain_knowledge",
            "other_requirements",
            "extraction_warnings",
        }
        assert payload["technical_skills"][0] == {
            "skill": "Python",
            "importance": "mandatory",
            "evidence": SKILLS_EVIDENCE,
        }