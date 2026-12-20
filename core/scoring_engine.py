"""Module 3 pipeline: ResumeProfile + JobDescription -> deterministic weighted score.

Pure Python, no LLM: the score is calculated from the structured JSON only, so
it is fully reproducible and testable. Each component returns a raw 0..1 score;
components whose requirements the job description leaves unspecified are
inactive and their weights are re-normalised across the remaining active
components, so missing JD sections do not distort the fit score.
"""

from __future__ import annotations

import re
from typing import Callable, NamedTuple

from config import settings
from core import skill_matcher
from core.resume_parser import total_experience_months
from models.analysis_schema import ComponentScore, JobFitAnalysis, SkillMatch
from models.job_schema import JobDescription
from models.resume_schema import ResumeProfile

__all__ = ["score_resume_against_job", "fit_label", "resume_skill_pool"]

DEGREE_NORMALISATIONS = [
    ("b.tech", "btech"),
    ("b. tech", "btech"),
    ("b tech", "btech"),
    ("m.tech", "mtech"),
    ("m. tech", "mtech"),
    ("m tech", "mtech"),
    ("b.sc", "bsc"),
    ("b. sc", "bsc"),
    ("b sc", "bsc"),
    ("m.sc", "msc"),
    ("m. sc", "msc"),
    ("m sc", "msc"),
    ("ph.d", "phd"),
]

STOPWORDS = {
    "the", "a", "an", "and", "or", "for", "with", "without", "to", "of", "in",
    "on", "at", "by", "as", "is", "are", "be", "been", "was", "were", "will",
    "shall", "must", "should", "can", "could", "may", "might", "their", "your",
    "our", "its", "this", "that", "these", "those", "than", "then", "them",
    "they", "from", "into", "over", "under", "about", "along", "also", "any",
    "all", "each", "per", "via", "using", "use", "used", "new", "not", "but",
}

MIN_CONTENT_TOKEN_LENGTH = 3


class _ComponentResult(NamedTuple):
    raw: float
    matched: list[SkillMatch]
    partial: list[SkillMatch]
    missing: list[str]
    notes: list[str]


def fit_label(score: float) -> str:
    for threshold, label in settings.FIT_LABEL_BANDS:
        if score >= threshold:
            return label
    return settings.FIT_LABEL_BANDS[-1][1]


def _dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        key = value.casefold()
        if value and key not in seen:
            seen.add(key)
            result.append(value)
    return result


def resume_skill_pool(profile: ResumeProfile) -> list[str]:
    """Every skill-like string the resume evidences, deduplicated, order-stable.

    Combines technical_skills with experience and project technologies so a
    skill demonstrated inside a role or project still counts as present.
    """
    pool = list(profile.technical_skills)
    for entry in profile.experience:
        pool.extend(entry.technologies)
    for project in profile.projects:
        pool.extend(project.technologies)
    return _dedupe(pool)


def _weighted_requirement_ratio(
    mandatory: list[str], preferred: list[str], pool: list[str]
) -> tuple[float, skill_matcher.MatchResult]:
    """Score a mandatory/preferred requirement pair against the evidence pool.

    Mandatory requirements carry MANDATORY_SHARE of the component weight when
    both kinds are present; partial matches earn PARTIAL_CREDIT.
    """
    mandatory_result = skill_matcher.match_requirements(mandatory, pool)
    preferred_result = skill_matcher.match_requirements(preferred, pool)
    if mandatory and preferred:
        mandatory_share = settings.MANDATORY_SHARE
    elif mandatory:
        mandatory_share = 1.0
    else:
        mandatory_share = 0.0
    raw = (
        mandatory_share * mandatory_result.credit_ratio(settings.PARTIAL_CREDIT)
        + (1.0 - mandatory_share) * preferred_result.credit_ratio(settings.PARTIAL_CREDIT)
    )
    combined = skill_matcher.MatchResult()
    combined.matched = mandatory_result.matched + preferred_result.matched
    combined.partial = mandatory_result.partial + preferred_result.partial
    combined.missing = mandatory_result.missing + preferred_result.missing
    return raw, combined


def _score_technical_skills(profile: ResumeProfile, jd: JobDescription) -> _ComponentResult | None:
    mandatory = [item.skill for item in jd.technical_skills if item.importance == "mandatory"]
    preferred = [item.skill for item in jd.technical_skills if item.importance == "preferred"]
    if not mandatory and not preferred:
        return None
    raw, combined = _weighted_requirement_ratio(mandatory, preferred, resume_skill_pool(profile))
    notes: list[str] = []
    if not profile.technical_skills and combined.matched:
        notes.append("skills matched only via experience or project technologies")
    return _ComponentResult(raw, combined.matched, combined.partial, combined.missing, notes)


def _score_experience(profile: ResumeProfile, jd: JobDescription) -> _ComponentResult | None:
    minimum = jd.experience.minimum_years
    maximum = jd.experience.maximum_years
    if minimum is None and maximum is None:
        return None
    years = total_experience_months(profile.experience) / 12.0
    lower = float(minimum) if minimum is not None else 0.0
    notes = [f"candidate evidence: {years:.1f} years of experience"]
    if years >= lower:
        raw = 1.0
        if maximum is not None and years > maximum:
            notes.append("candidate exceeds the maximum band; counted as full credit")
    else:
        raw = years / lower if lower > 0 else 1.0
        notes.append(f"below the required minimum of {minimum} years")
    return _ComponentResult(raw, [], [], [], notes)


def _score_projects(profile: ResumeProfile, jd: JobDescription) -> _ComponentResult | None:
    jd_skills = [item.skill for item in jd.technical_skills if item.skill]
    if not jd_skills:
        return None
    if not profile.projects:
        return _ComponentResult(0.0, [], [], [], ["resume lists no projects"])
    matched: list[SkillMatch] = []
    partial: list[SkillMatch] = []
    relevant = 0
    for project in profile.projects:
        evidence = _dedupe(
            list(project.technologies)
            + [text for text in (project.name, project.description) if text]
        )
        result = skill_matcher.match_requirements(jd_skills, evidence)
        if result.matched or result.partial:
            relevant += 1
            matched.extend(result.matched)
            partial.extend(result.partial)
    total = len(profile.projects)
    notes = [f"{relevant} of {total} projects relate to the required skills"]
    return _ComponentResult(relevant / total, matched, partial, [], notes)


def normalise_education(text: str) -> str:
    lowered = text.strip().lower()
    for abbreviation, canonical in DEGREE_NORMALISATIONS:
        lowered = lowered.replace(abbreviation, canonical)
    return lowered


def _education_match(
    jd_qualifications: list[str], resume_qualifications: list[str]
) -> tuple[float, list[SkillMatch], list[SkillMatch], list[str]]:
    resume_sets = [set(skill_matcher.tokenise(normalise_education(text))) for text in resume_qualifications]
    matched: list[SkillMatch] = []
    partial: list[SkillMatch] = []
    missing: list[str] = []
    for qualification in jd_qualifications:
        tokens = set(skill_matcher.tokenise(normalise_education(qualification)))
        exact = None
        overlap = None
        for index, resume_tokens in enumerate(resume_sets):
            if tokens and tokens <= resume_tokens:
                exact = index
                break
            if overlap is None and tokens & resume_tokens:
                overlap = index
        if exact is not None:
            matched.append(SkillMatch(requirement=qualification, evidence=resume_qualifications[exact]))
        elif overlap is not None:
            partial.append(SkillMatch(requirement=qualification, evidence=resume_qualifications[overlap]))
        else:
            missing.append(qualification)
    return (1.0 if matched else 0.5 if partial else 0.0), matched, partial, missing


def _score_education(profile: ResumeProfile, jd: JobDescription) -> _ComponentResult | None:
    required = jd.education.required
    qualifications = jd.education.qualifications
    if not required and not qualifications:
        return None
    if not qualifications:
        raw = 1.0 if profile.education else 0.0
        note = (
            "job requires education without naming a field"
            if raw == 1.0
            else "job requires education but the resume lists none"
        )
        return _ComponentResult(raw, [], [], [], [note])
    raw, matched, partial, missing = _education_match(qualifications, profile.education)
    notes: list[str] = []
    if not profile.education:
        notes.append("resume lists no education")
        if not required:
            raw = max(raw, 0.5)
    elif not required and raw < 1.0:
        raw = max(raw, 0.5)
        notes.append("qualification listed but not explicitly required")
    return _ComponentResult(raw, matched, partial, missing, notes)


def _score_certifications(profile: ResumeProfile, jd: JobDescription) -> _ComponentResult | None:
    mandatory = [item.name for item in jd.certifications if item.importance == "mandatory"]
    preferred = [item.name for item in jd.certifications if item.importance == "preferred"]
    if not mandatory and not preferred:
        return None
    raw, combined = _weighted_requirement_ratio(mandatory, preferred, list(profile.certifications))
    notes: list[str] = []
    if not profile.certifications:
        notes.append("resume lists no certifications")
    return _ComponentResult(raw, combined.matched, combined.partial, combined.missing, notes)


def _content_tokens(text: str) -> list[str]:
    tokens = []
    for token in skill_matcher.tokenise(text):
        if len(token) >= MIN_CONTENT_TOKEN_LENGTH and token not in STOPWORDS:
            tokens.append(token)
    return tokens


def _responsibilities_evidence_text(profile: ResumeProfile) -> str:
    parts: list[str] = []
    for entry in profile.experience:
        parts.append(entry.role or "")
        parts.extend(entry.technologies)
    for project in profile.projects:
        parts.append(project.name or "")
        parts.append(project.description or "")
    parts.extend(profile.technical_skills)
    return " ".join(part for part in parts if part).lower()


def _score_responsibilities(profile: ResumeProfile, jd: JobDescription) -> _ComponentResult | None:
    if not jd.responsibilities:
        return None
    evidence = _responsibilities_evidence_text(profile)
    if not evidence.strip():
        return _ComponentResult(0.0, [], [], [], ["resume provides no evidence text"])
    coverages: list[float] = []
    for responsibility in jd.responsibilities:
        tokens = _content_tokens(responsibility)
        if not tokens:
            continue
        hits = sum(
            1 for token in tokens if re.search(rf"\b{re.escape(token)}\b", evidence)
        )
        coverages.append(hits / len(tokens))
    if not coverages:
        return _ComponentResult(0.0, [], [], [], ["responsibilities contain no matchable terms"])
    raw = sum(coverages) / len(coverages)
    notes = [f"average keyword coverage across {len(coverages)} responsibilities"]
    return _ComponentResult(raw, [], [], [], notes)


_SCORERS: dict[str, Callable[[ResumeProfile, JobDescription], "_ComponentResult | None"]] = {
    "technical_skills": _score_technical_skills,
    "experience": _score_experience,
    "projects": _score_projects,
    "education": _score_education,
    "certifications": _score_certifications,
    "responsibilities": _score_responsibilities,
}


def score_resume_against_job(profile: ResumeProfile, jd: JobDescription) -> JobFitAnalysis:
    """Compute the weighted job fit score from the two structured JSON contracts."""
    computed: dict[str, _ComponentResult | None] = {
        name: scorer(profile, jd) for name, scorer in _SCORERS.items()
    }
    active = {name: result for name, result in computed.items() if result is not None}
    active_weight = sum(settings.SCORING_WEIGHTS[name] for name in active)
    weights_renormalised = bool(active) and len(active) < len(settings.SCORING_WEIGHTS)

    components: list[ComponentScore] = []
    for name in settings.SCORING_WEIGHTS:
        weight = settings.SCORING_WEIGHTS[name]
        label = settings.COMPONENT_LABELS[name]
        result = active.get(name)
        if result is None:
            components.append(
                ComponentScore(
                    component=name,
                    label=label,
                    weight=weight,
                    effective_weight=0.0,
                    active=False,
                    notes=["not specified in the job description"],
                )
            )
            continue
        effective = weight / active_weight
        components.append(
            ComponentScore(
                component=name,
                label=label,
                weight=weight,
                effective_weight=round(effective, 4),
                active=True,
                raw_score=round(result.raw, 4),
                weighted_points=round(result.raw * effective * 100, 2),
                matched=result.matched,
                partial=result.partial,
                missing=result.missing,
                notes=result.notes,
            )
        )

    if not active:
        return JobFitAnalysis(
            overall_score=0.0,
            fit_label=fit_label(0.0),
            weights_renormalised=False,
            components=components,
        )
    overall = round(sum(component.weighted_points for component in components if component.active), 1)
    return JobFitAnalysis(
        overall_score=overall,
        fit_label=fit_label(overall),
        weights_renormalised=weights_renormalised,
        components=components,
    )