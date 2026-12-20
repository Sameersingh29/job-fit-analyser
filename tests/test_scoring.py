"""Unit tests for Module 3: skill matching, component scorers, weighted total.

Pure deterministic tests: no LLM, no Ollama, no files.
"""

from __future__ import annotations

import pytest

from core import skill_matcher
from core.scoring_engine import fit_label, normalise_education, score_resume_against_job
from core.skill_matcher import match_requirements, normalise_skill
from models.analysis_schema import JobFitAnalysis
from models.job_schema import JobDescription
from models.resume_schema import ExperienceEntry, ProjectEntry, ResumeProfile

RESUME_SKILLS = ["Python", "AWS", "Linux", "Terraform", "Git", "Docker", "SQL", "Bash", "Jenkins"]

RESPONSIBILITY_TOKENS = (
    "monitoring dashboards incident escalation rotation runbooks mentoring interns "
    "documentation audits budgeting vendor procurement compliance forecasts standups "
    "backlogs releases postmortems training"
)
EVIDENCE_TOKENS = (
    "monitoring dashboards incident escalation rotation runbooks mentoring interns "
    "documentation audits budgeting vendor procurement"
)


def _jd(raw: dict) -> JobDescription:
    return JobDescription.model_validate(raw)


def _profile(raw: dict | None = None) -> ResumeProfile:
    return ResumeProfile.model_validate(raw or {})


def _entry(role="Cloud Engineer", start=None, end=None, technologies=None) -> ExperienceEntry:
    return ExperienceEntry(role=role, start_date=start, end_date=end, technologies=technologies or [])


class TestNormaliseSkill:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("Docker", "docker"),
            ("  Kubernetes  ", "kubernetes"),
            ("Docker,", "docker"),
            ("k8s", "kubernetes"),
            ("K8s", "kubernetes"),
            ("Postgres", "postgresql"),
            ("Amazon Web Services", "aws"),
            ("Node.js", "nodejs"),
            ("Python3", "python"),
        ],
    )
    def test_normalisation_and_aliases(self, raw, expected):
        assert normalise_skill(raw) == expected

    def test_none_is_empty(self):
        assert normalise_skill(None) == ""


class TestTokenise:
    def test_keeps_technical_punctuation_and_lowercases(self):
        assert skill_matcher.tokenise("B.Tech CI/CD C++ F#") == ["b.tech", "ci/cd", "c++", "f#"]

    def test_short_tokens_kept_for_callers(self):
        assert skill_matcher.tokenise("go") == ["go"]


class TestMatchRequirements:
    def test_exact_and_missing(self):
        result = match_requirements(["Python", "Ansible"], RESUME_SKILLS)
        assert [item.requirement for item in result.matched] == ["Python"]
        assert result.missing == ["Ansible"]

    def test_alias_counts_as_exact(self):
        result = match_requirements(["Kubernetes", "PostgreSQL"], ["K8s", "Postgres"])
        assert len(result.matched) == 2
        assert result.matched[0].evidence == "K8s"

    def test_token_overlap_is_partial(self):
        result = match_requirements(["Terraform"], ["Terraform CLI"])
        assert len(result.partial) == 1
        assert result.partial[0].evidence == "Terraform CLI"

    def test_substring_is_partial(self):
        result = match_requirements(["Git"], ["GitHub", "Docker"])
        assert [item.evidence for item in result.partial] == ["GitHub"]

    def test_java_is_not_javascript(self):
        result = match_requirements(["Java"], ["JavaScript", "Spring"])
        assert result.matched == [] and result.partial == []
        assert result.missing == ["Java"]

    def test_two_letter_tokens_never_partial(self):
        result = match_requirements(["Go"], ["Django", "Golang"])
        assert [item.requirement for item in result.matched] == ["Go"]

    def test_exact_preferred_over_partial(self):
        result = match_requirements(["Docker"], ["Docker Compose", "Docker"])
        assert result.matched[0].evidence == "Docker"

    def test_credit_ratio_with_partial(self):
        result = match_requirements(["Aaa", "Bbb", "Ccc"], ["Aaa", "Bbb something"])
        assert result.credit_ratio(0.5) == pytest.approx((1 + 0.5) / 3)

    def test_empty_requirements(self):
        result = match_requirements([], RESUME_SKILLS)
        assert result.total == 0
        assert result.credit_ratio(0.5) == 0.0


class TestTechnicalSkillsScore:
    def test_mandatory_only_ratio(self):
        jd = _jd({"technical_skills": [{"skill": s, "importance": "mandatory"} for s in RESUME_SKILLS + ["Ansible"]]})
        profile = _profile({"technical_skills": RESUME_SKILLS})
        result = score_resume_against_job(profile, jd).component("technical_skills")
        assert result.raw_score == 0.9
        assert len(result.matched) == 9 and result.missing == ["Ansible"]

    def test_partial_earns_half_credit(self):
        jd = _jd({"technical_skills": [{"skill": s, "importance": "mandatory"} for s in ["Docker", "Terraform"]]})
        profile = _profile({"technical_skills": ["Docker", "Terraform CLI"]})
        result = score_resume_against_job(profile, jd).component("technical_skills")
        assert result.raw_score == pytest.approx((1 + 0.5) / 2)

    def test_mandatory_preferred_shares(self):
        jd = _jd(
            {
                "technical_skills": [
                    {"skill": "Python", "importance": "mandatory"},
                    {"skill": "AWS", "importance": "mandatory"},
                    {"skill": "Docker", "importance": "preferred"},
                    {"skill": "Git", "importance": "preferred"},
                ]
            }
        )
        profile = _profile({"technical_skills": ["Python", "Docker", "Git"]})
        raw = score_resume_against_job(profile, jd).component("technical_skills").raw_score
        assert raw == pytest.approx(0.75 * 0.5 + 0.25 * 1.0)

    def test_experience_technologies_feed_the_pool(self):
        jd = _jd({"technical_skills": [{"skill": "Terraform", "importance": "mandatory"}]})
        profile = _profile({"experience": [{"role": "Engineer", "technologies": ["Terraform"]}]})
        component = score_resume_against_job(profile, jd).component("technical_skills")
        assert component.raw_score == 1.0
        assert "skills matched only via experience or project technologies" in component.notes

    def test_no_jd_skills_is_inactive(self):
        analysis = score_resume_against_job(_profile(), _jd({}))
        assert analysis.component("technical_skills").active is False


class TestExperienceScore:
    def test_within_band_is_full_credit(self):
        jd = _jd({"experience": {"minimum_years": 2, "maximum_years": 5}})
        profile = _profile({"experience": [_entry(start="Jan 2020", end="Dec 2022")]})
        component = score_resume_against_job(profile, jd).component("experience")
        assert component.raw_score == 1.0

    def test_below_minimum_is_proportional(self):
        jd = _jd({"experience": {"minimum_years": 4, "maximum_years": None}})
        profile = _profile({"experience": [_entry(start="Jan 2023", end="Dec 2024")]})
        component = score_resume_against_job(profile, jd).component("experience")
        assert component.raw_score == pytest.approx(0.5)
        assert any("below" in note for note in component.notes)

    def test_above_maximum_is_still_full_credit(self):
        jd = _jd({"experience": {"minimum_years": 2, "maximum_years": 3}})
        profile = _profile({"experience": [_entry(start="Jan 2010", end="Dec 2019")]})
        component = score_resume_against_job(profile, jd).component("experience")
        assert component.raw_score == 1.0
        assert any("exceeds the maximum band" in note for note in component.notes)

    def test_no_experience_scores_zero(self):
        jd = _jd({"experience": {"minimum_years": 3, "maximum_years": None}})
        component = score_resume_against_job(_profile(), jd).component("experience")
        assert component.raw_score == 0.0

    def test_unspecified_experience_is_inactive(self):
        analysis = score_resume_against_job(_profile(), _jd({}))
        assert analysis.component("experience").active is False


class TestProjectScore:
    def _jd_with_skills(self):
        return _jd(
            {
                "technical_skills": [
                    {"skill": "Python", "importance": "mandatory"},
                    {"skill": "AWS", "importance": "preferred"},
                ]
            }
        )

    def test_relevance_ratio(self):
        projects = [
            ProjectEntry(name=f"Project {i}", technologies=["Python"] if i % 2 == 0 else ["Excel"])
            for i in range(4)
        ]
        profile = _profile({"projects": [project.model_dump() for project in projects]})
        component = score_resume_against_job(profile, self._jd_with_skills()).component("projects")
        assert component.raw_score == pytest.approx(0.5)
        assert component.matched[0].evidence == "Python"

    def test_description_mentions_count(self):
        projects = [ProjectEntry(name="Scraper", description="Built with python and requests")]
        profile = _profile({"projects": [project.model_dump() for project in projects]})
        component = score_resume_against_job(profile, self._jd_with_skills()).component("projects")
        assert component.raw_score == 1.0

    def test_no_projects_scores_zero_with_note(self):
        component = score_resume_against_job(_profile(), self._jd_with_skills()).component("projects")
        assert component.raw_score == 0.0
        assert component.notes == ["resume lists no projects"]

    def test_inactive_without_jd_skills(self):
        analysis = score_resume_against_job(_profile(), _jd({}))
        assert analysis.component("projects").active is False


class TestEducationScore:
    def test_required_qualification_matched(self):
        jd = _jd({"education": {"required": True, "qualifications": ["B.Tech Computer Science"]}})
        profile = _profile({"education": ["B.Tech in Computer Science"]})
        component = score_resume_against_job(profile, jd).component("education")
        assert component.raw_score == 1.0
        assert component.matched[0].evidence == "B.Tech in Computer Science"

    def test_degree_abbreviations_are_normalised(self):
        assert normalise_education("B.Tech") == normalise_education("BTech")
        jd = _jd({"education": {"required": True, "qualifications": ["BTech Computer Science"]}})
        profile = _profile({"education": ["B.Tech in Computer Science"]})
        component = score_resume_against_job(profile, jd).component("education")
        assert component.raw_score == 1.0

    def test_partial_qualification_overlap(self):
        jd = _jd({"education": {"required": True, "qualifications": ["M.Sc Data Science"]}})
        profile = _profile({"education": ["B.Tech Computer Science"]})
        component = score_resume_against_job(profile, jd).component("education")
        assert component.raw_score == pytest.approx(0.5)

    def test_required_but_missing_is_zero(self):
        jd = _jd({"education": {"required": True, "qualifications": ["PhD Physics"]}})
        profile = _profile({"education": ["B.A. History"]})
        component = score_resume_against_job(profile, jd).component("education")
        assert component.raw_score == 0.0
        assert component.missing == ["PhD Physics"]

    def test_not_required_is_lenient(self):
        jd = _jd({"education": {"required": False, "qualifications": ["M.Sc Data Science"]}})
        profile = _profile({"education": ["B.Tech Computer Science"]})
        component = score_resume_against_job(profile, jd).component("education")
        assert component.raw_score == pytest.approx(0.5)
        assert any("not explicitly required" in note for note in component.notes)

    def test_required_without_named_field(self):
        jd = _jd({"education": {"required": True, "qualifications": []}})
        component = score_resume_against_job(_profile({"education": ["B.Tech"]}), jd).component("education")
        assert component.raw_score == 1.0
        component_none = score_resume_against_job(_profile(), jd).component("education")
        assert component_none.raw_score == 0.0

    def test_unspecified_education_is_inactive(self):
        analysis = score_resume_against_job(_profile(), _jd({}))
        assert analysis.component("education").active is False


class TestCertificationScore:
    def test_mandatory_and_preferred_ratio(self):
        jd = _jd(
            {
                "certifications": [
                    {"name": "AWS Certified Solutions Architect", "importance": "mandatory"},
                    {"name": "Terraform Associate", "importance": "mandatory"},
                    {"name": "Azure Fundamentals", "importance": "preferred"},
                ]
            }
        )
        profile = _profile({"certifications": ["AWS Certified Solutions Architect"]})
        component = score_resume_against_job(profile, jd).component("certifications")
        assert component.raw_score == pytest.approx(0.75 * 0.5 + 0.25 * 0.0)
        assert component.missing == ["Terraform Associate", "Azure Fundamentals"]

    def test_no_resume_certifications(self):
        jd = _jd({"certifications": [{"name": "Terraform Associate", "importance": "mandatory"}]})
        component = score_resume_against_job(_profile(), jd).component("certifications")
        assert component.raw_score == 0.0
        assert "resume lists no certifications" in component.notes

    def test_unspecified_certifications_are_inactive(self):
        analysis = score_resume_against_job(_profile(), _jd({}))
        assert analysis.component("certifications").active is False


class TestResponsibilitiesScore:
    def test_average_keyword_coverage(self):
        jd = _jd({"responsibilities": [RESPONSIBILITY_TOKENS]})
        profile = _profile(
            {
                "technical_skills": RESUME_SKILLS,
                "projects": [{"name": "Ops", "description": EVIDENCE_TOKENS}],
            }
        )
        component = score_resume_against_job(profile, jd).component("responsibilities")
        assert component.raw_score == pytest.approx(13 / 20)

    def test_no_evidence_text_scores_zero(self):
        jd = _jd({"responsibilities": ["Deploy services to production"]})
        component = score_resume_against_job(_profile(), jd).component("responsibilities")
        assert component.raw_score == 0.0
        assert component.notes == ["resume provides no evidence text"]

    def test_no_jd_responsibilities_is_inactive(self):
        analysis = score_resume_against_job(_profile(), _jd({}))
        assert analysis.component("responsibilities").active is False


def _illustrative_profile() -> ResumeProfile:
    projects = [ProjectEntry(name=f"Project {i}", technologies=[RESUME_SKILLS[i % 9]]) for i in range(17)]
    projects.append(ProjectEntry(name="Ops wiki", description=EVIDENCE_TOKENS))
    projects.append(ProjectEntry(name="Side tool", technologies=["Excel"]))
    projects.append(ProjectEntry(name="Poster", technologies=["Figma"]))
    return ResumeProfile.model_validate(
        {
            "technical_skills": RESUME_SKILLS,
            "experience": [_entry(start="Jun 2018", end="May 2025")],
            "education": ["B.Tech in Computer Science"],
            "certifications": ["AWS Certified Solutions Architect", "Certified Kubernetes Administrator"],
            "projects": [project.model_dump() for project in projects],
        }
    )


def _illustrative_jd() -> JobDescription:
    return JobDescription.model_validate(
        {
            "job_title": "Senior Cloud Engineer",
            "technical_skills": [
                {"skill": skill, "importance": "mandatory", "evidence": "required"}
                for skill in RESUME_SKILLS + ["Ansible"]
            ],
            "experience": {"minimum_years": 10, "maximum_years": None},
            "education": {
                "required": True,
                "qualifications": ["B.Tech Computer Science"],
                "evidence": "B.Tech required",
            },
            "certifications": [
                {"name": "AWS Certified Solutions Architect", "importance": "mandatory", "evidence": "required"},
                {"name": "Certified Kubernetes Administrator", "importance": "mandatory", "evidence": "required"},
                {"name": "Terraform Associate", "importance": "mandatory", "evidence": "required"},
                {"name": "Azure Fundamentals", "importance": "mandatory", "evidence": "required"},
                {"name": "GCP Associate Cloud Engineer", "importance": "mandatory", "evidence": "required"},
            ],
            "responsibilities": [RESPONSIBILITY_TOKENS],
        }
    )


class TestIllustrativeScenario:
    def test_reproduces_the_80_of_100_example(self):
        analysis = score_resume_against_job(_illustrative_profile(), _illustrative_jd())
        expected = {
            "technical_skills": (0.9, 31.50),
            "experience": (0.7, 14.00),
            "projects": (0.85, 12.75),
            "education": (1.0, 10.00),
            "certifications": (0.4, 2.00),
            "responsibilities": (0.65, 9.75),
        }
        for name, (raw, points) in expected.items():
            component = analysis.component(name)
            assert component.raw_score == pytest.approx(raw), name
            assert component.weighted_points == pytest.approx(points), name
        assert analysis.overall_score == 80.0
        assert analysis.fit_label == "Good match"
        assert analysis.weights_renormalised is False


class TestRenormalisation:
    def test_single_active_category_takes_full_weight(self):
        jd = _jd({"experience": {"minimum_years": 2, "maximum_years": 5}})
        profile = _profile({"experience": [_entry(start="Jan 2020", end="Dec 2022")]})
        analysis = score_resume_against_job(profile, jd)
        assert analysis.weights_renormalised is True
        experience = analysis.component("experience")
        assert experience.effective_weight == pytest.approx(1.0)
        assert experience.weighted_points == pytest.approx(100.0)
        assert analysis.overall_score == 100.0
        for name in ("technical_skills", "projects", "education", "certifications", "responsibilities"):
            component = analysis.component(name)
            assert component.active is False
            assert component.raw_score is None
            assert component.weighted_points == 0.0
            assert component.notes == ["not specified in the job description"]

    def test_resume_side_emptiness_is_not_renormalised_away(self):
        jd = _jd({"technical_skills": [{"skill": "Python", "importance": "mandatory"}]})
        analysis = score_resume_against_job(_profile(), jd)
        active = {component.component for component in analysis.components if component.active}
        assert active == {"technical_skills", "projects"}
        assert analysis.component("projects").raw_score == 0.0
        assert analysis.weights_renormalised is True

    def test_effective_weights_sum_to_one(self):
        jd = _jd(
            {
                "technical_skills": [{"skill": "Python", "importance": "mandatory"}],
                "certifications": [{"name": "Terraform Associate", "importance": "mandatory"}],
            }
        )
        analysis = score_resume_against_job(_profile({"technical_skills": ["Python"]}), jd)
        active = [component for component in analysis.components if component.active]
        assert {component.component for component in active} == {
            "technical_skills",
            "projects",
            "certifications",
        }
        assert sum(component.effective_weight for component in active) == pytest.approx(1.0)
        assert analysis.component("technical_skills").effective_weight == pytest.approx(round(0.35 / 0.55, 4))

    def test_full_jd_does_not_renormalise(self):
        analysis = score_resume_against_job(_illustrative_profile(), _illustrative_jd())
        assert analysis.weights_renormalised is False
        assert sum(component.effective_weight for component in analysis.components) == pytest.approx(1.0)


class TestEdgeCases:
    def test_empty_jd_scores_zero(self):
        analysis = score_resume_against_job(_illustrative_profile(), JobDescription())
        assert analysis.overall_score == 0.0
        assert analysis.fit_label == "Poor match"
        assert analysis.weights_renormalised is False
        assert all(not component.active for component in analysis.components)

    def test_inactive_components_keep_configured_weight(self):
        jd = _jd({"technical_skills": [{"skill": "Python", "importance": "mandatory"}]})
        analysis = score_resume_against_job(_profile({"technical_skills": ["Python"]}), jd)
        inactive = analysis.component("experience")
        assert inactive.weight == 0.20
        assert inactive.effective_weight == 0.0


class TestFitLabel:
    @pytest.mark.parametrize(
        ("score", "expected"),
        [
            (100.0, "Good match"),
            (80.0, "Good match"),
            (79.9, "Moderate match"),
            (60.0, "Moderate match"),
            (40.0, "Weak match"),
            (39.9, "Poor match"),
            (0.0, "Poor match"),
        ],
    )
    def test_bands(self, score, expected):
        assert fit_label(score) == expected


class TestOutputContract:
    def test_analysis_shape(self):
        analysis = score_resume_against_job(_illustrative_profile(), _illustrative_jd())
        assert isinstance(analysis, JobFitAnalysis)
        assert [component.component for component in analysis.components] == [
            "technical_skills",
            "experience",
            "projects",
            "education",
            "certifications",
            "responsibilities",
        ]
        payload = analysis.model_dump()
        assert set(payload) == {"overall_score", "fit_label", "weights_renormalised", "components"}
        skills_payload = payload["components"][0]
        assert set(skills_payload) == {
            "component",
            "label",
            "weight",
            "effective_weight",
            "active",
            "raw_score",
            "weighted_points",
            "matched",
            "partial",
            "missing",
            "notes",
        }
        assert skills_payload["matched"][0] == {"requirement": "Python", "evidence": "Python"}