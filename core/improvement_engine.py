"""Module 5 pipeline: resume + job description -> grounded improvement suggestions.

Split of responsibilities:
- Deterministic Python (testable without a model): missing keywords from the
  gap report, projects worth highlighting, weak bullet candidates, measurable-
  achievement opportunities, recommended section order.
- LLM (prompts/improvement_suggestions.txt): identifying irrelevant content
  and rewriting weak bullets into action-oriented lines.
- Deterministic guardrail: every LLM suggestion is verified against the
  resume before it enters the report (verbatim quote check, no numbers that
  are absent from the resume, at least one resume/JD-evidenced term). Dropped
  items are recorded in guardrail_notes, never silently published.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable

from config import settings
from core import llm_service, skill_matcher
from core.resume_parser import total_experience_months
from models.analysis_schema import SkillGapReport
from models.job_schema import JobDescription
from models.resume_schema import ResumeProfile
from models.suggestion_schema import (
    AchievementOpportunity,
    BulletRewrite,
    ImprovementReport,
    IrrelevantContent,
    KeywordGap,
    ProjectHighlight,
    SectionOrderSuggestion,
)

__all__ = ["suggest_resume_improvements", "build_improvement_report", "detect_sections"]

SECTION_ALIASES: list[tuple[str, str]] = [
    ("summary", "Summary"),
    ("profile", "Summary"),
    ("objective", "Summary"),
    ("work experience", "Experience"),
    ("professional experience", "Experience"),
    ("employment", "Experience"),
    ("experience", "Experience"),
    ("education", "Education"),
    ("technical skills", "Skills"),
    ("skills", "Skills"),
    ("projects", "Projects"),
    ("certifications", "Certifications"),
    ("certificates", "Certifications"),
    ("achievements", "Achievements"),
    ("awards", "Achievements"),
]

EXPERIENCED_ORDER = ["Summary", "Experience", "Projects", "Skills", "Education", "Certifications"]
ENTRY_LEVEL_ORDER = ["Summary", "Education", "Skills", "Experience", "Projects", "Certifications"]

WEAK_START_RE = re.compile(
    r"^(worked|helped|assisted|responsible|involved|participated|handled|made|used)\b",
    re.IGNORECASE,
)

VERB_METRIC_HINTS: dict[str, str] = {
    "provisioned": "how many resources you provisioned",
    "deployed": "how many services or deployments",
    "automated": "time saved per cycle",
    "built": "how many components or users served",
    "developed": "how many features or users served",
    "created": "how many artefacts or users",
    "managed": "scale (systems, servers or users)",
    "migrated": "how many workloads were migrated",
    "maintained": "uptime or reliability percentage",
    "monitored": "how many services or incidents",
    "configured": "how many environments or systems",
    "reduced": "before/after percentage",
    "improved": "before/after percentage",
    "optimised": "before/after percentage",
    "optimized": "before/after percentage",
    "cut": "percentage or time saved",
}

VERB_STEMS: dict[str, str] = {
    (verb[:-2] if verb.endswith("ed") else verb): hint for verb, hint in VERB_METRIC_HINTS.items()
}

BULLET_MARKER_RE = re.compile(r"^[-•*]\s+")

NUMBER_RE = re.compile(r"\d+")
MIN_LINE_WORDS = 4

EXPERIENCE_LIKE_SECTIONS = {"Experience", "Projects", "Achievements"}


def _lines(text: str) -> list[str]:
    return [line.strip() for line in (text or "").splitlines() if line.strip()]


def detect_sections(resume_text: str) -> list[tuple[int, str]]:
    """Return (line_index, canonical label) for every recognised section header."""
    found: list[tuple[int, str]] = []
    labels_seen: set[str] = set()
    for index, line in enumerate(_lines(resume_text)):
        normalised = line.lower().rstrip(":").strip()
        if not 0 < len(normalised) <= 40:
            continue
        for alias, label in SECTION_ALIASES:
            if normalised == alias and label not in labels_seen:
                labels_seen.add(label)
                found.append((index, label))
                break
    return found


def _section_for_line(sections: list[tuple[int, str]], index: int) -> str:
    label = "Top of resume"
    for position, name in sections:
        if position <= index:
            label = name
    return label


def recommend_section_order(profile: ResumeProfile, resume_text: str) -> SectionOrderSuggestion | None:
    detected = [label for _, label in detect_sections(resume_text)]
    if not detected:
        return None
    months = total_experience_months(profile.experience)
    template = ENTRY_LEVEL_ORDER if months < 12 else EXPERIENCED_ORDER
    recommended = [label for label in template if label in detected]
    recommended.extend(label for label in detected if label not in template)
    if recommended == detected:
        return None
    if template is ENTRY_LEVEL_ORDER:
        reason = "entry-level profile: surface Education and Skills ahead of Experience"
    else:
        reason = "experienced profile: lead with Experience and Projects"
    return SectionOrderSuggestion(
        detected_order=detected,
        recommended_order=recommended,
        reason=reason,
    )


def _in_bullet_context(line: str, section: str) -> bool:
    """Only experience-like sections (or explicit bullet lines) hold bullets."""
    return section in EXPERIENCE_LIKE_SECTIONS or bool(BULLET_MARKER_RE.match(line))


def find_weak_bullet_candidates(
    lines: list[str], sections: list[tuple[int, str]], headers: set[int]
) -> list[str]:
    candidates: list[str] = []
    for index, line in enumerate(lines):
        if index in headers or not _in_bullet_context(line, _section_for_line(sections, index)):
            continue
        words = len(line.split())
        if words < MIN_LINE_WORDS:
            continue
        lowered = line.lower()
        has_digit = any(character.isdigit() for character in line)
        if (
            WEAK_START_RE.match(lowered)
            or "responsible for" in lowered
            or (not has_digit and words <= settings.WEAK_BULLET_MAX_WORDS)
        ):
            candidates.append(line)
            if len(candidates) >= settings.MAX_WEAK_CANDIDATES:
                break
    return candidates


def find_achievement_opportunities(
    lines: list[str], sections: list[tuple[int, str]], headers: set[int]
) -> list[AchievementOpportunity]:
    opportunities: list[AchievementOpportunity] = []
    for index, line in enumerate(lines):
        if index in headers or not _in_bullet_context(line, _section_for_line(sections, index)):
            continue
        words = len(line.split())
        if words < MIN_LINE_WORDS:
            continue
        if any(character.isdigit() for character in line):
            continue
        lowered = line.lower()
        hints = [hint for stem, hint in VERB_STEMS.items() if re.search(rf"\b{stem}", lowered)]
        suggestion = (
            "Quantify the outcome: " + "; ".join(hints) + "."
            if hints
            else "Quantify the outcome (how many, how much time or money, what improved)."
        )
        opportunities.append(
            AchievementOpportunity(
                location=_section_for_line(sections, index),
                original=line,
                suggestion=suggestion,
                metric_hints=hints,
            )
        )
        if len(opportunities) >= settings.MAX_ACHIEVEMENT_OPPORTUNITIES:
            break
    return opportunities


def find_missing_keywords(gap_report: SkillGapReport) -> list[KeywordGap]:
    keywords: list[KeywordGap] = []
    for item in gap_report.missing:
        if item.importance == "mandatory":
            where = "skills section only if genuinely held; otherwise treat as a learning goal"
        else:
            where = "skills section only if genuinely held"
        keywords.append(
            KeywordGap(
                keyword=item.skill,
                importance=item.importance,
                status="missing",
                where_to_add=where,
            )
        )
    for item in gap_report.partial:
        evidence = item.related_evidence or item.evidence
        keywords.append(
            KeywordGap(
                keyword=item.skill,
                importance=item.importance,
                status="partial",
                evidence=evidence,
                where_to_add=f"clarify the related '{evidence}' experience in your experience or project bullets",
            )
        )
    return keywords


def find_projects_to_highlight(profile: ResumeProfile, jd: JobDescription) -> list[ProjectHighlight]:
    jd_skills = [item.skill for item in jd.technical_skills if item.skill]
    if not jd_skills:
        return []
    highlights: list[ProjectHighlight] = []
    for project in profile.projects:
        evidence = [text for text in (project.name, project.description) if text] + list(project.technologies)
        result = skill_matcher.match_requirements(jd_skills, evidence)
        relevant = [item.requirement for item in result.matched + result.partial]
        if not relevant:
            continue
        highlights.append(
            ProjectHighlight(
                project=project.name or "Unnamed project",
                reason=f"evidences {len(relevant)} skill(s) targeted by this job: {', '.join(relevant[:5])}",
                relevant_skills=relevant,
                matched_count=len(relevant),
            )
        )
    highlights.sort(key=lambda item: -item.matched_count)
    return highlights[: settings.MAX_PROJECT_HIGHLIGHTS]


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip().lower()


def _known_tokens(resume_text: str, jd: JobDescription) -> set[str]:
    jd_blob = " ".join(
        [item.skill for item in jd.technical_skills if item.skill]
        + jd.domain_knowledge
        + jd.responsibilities
        + [item.name for item in jd.certifications if item.name]
    )
    return skill_matcher.content_tokens(f"{resume_text} {jd_blob}")


def _ground_rewrite(
    rewrite: BulletRewrite, resume_text: str, known_tokens: set[str], notes: list[str]
) -> BulletRewrite | None:
    if not rewrite.original or not rewrite.suggested:
        return None
    if _normalise(rewrite.original) not in _normalise(resume_text):
        notes.append(
            f"dropped bullet rewrite: original not found in resume ({(rewrite.original or '')[:60]!r})"
        )
        return None
    for number in NUMBER_RE.findall(rewrite.suggested):
        if number not in set(NUMBER_RE.findall(resume_text)):
            notes.append(
                f"dropped bullet rewrite for {rewrite.original[:60]!r}: "
                f"metric {number} is not present in the resume"
            )
            return None
    if not skill_matcher.content_tokens(rewrite.suggested) & known_tokens:
        notes.append(
            f"dropped bullet rewrite for {rewrite.original[:60]!r}: "
            "no skill or term evidenced in the resume or job description"
        )
        return None
    return rewrite


def _ground_irrelevant(item: IrrelevantContent, resume_text: str, notes: list[str]) -> IrrelevantContent | None:
    if not item.content:
        return None
    if _normalise(item.content) not in _normalise(resume_text):
        notes.append(
            f"dropped irrelevant-content item: quote not found in resume ({item.content[:60]!r})"
        )
        return None
    return item


def build_improvement_report(
    profile: ResumeProfile,
    jd: JobDescription,
    resume_text: str,
    gap_report: SkillGapReport,
    raw_suggestions: dict,
) -> ImprovementReport:
    """Merge deterministic analysis with guardrail-checked LLM suggestions."""
    lines = _lines(resume_text)
    sections = detect_sections(resume_text)
    headers = {index for index, _ in sections}
    known_tokens = _known_tokens(resume_text, jd)

    notes: list[str] = []
    rewrites: list[BulletRewrite] = []
    for raw_item in raw_suggestions.get("bullet_rewrites") or []:
        item = BulletRewrite.model_validate(raw_item)
        grounded = _ground_rewrite(item, resume_text, known_tokens, notes)
        if grounded is not None:
            rewrites.append(grounded)

    irrelevant: list[IrrelevantContent] = []
    for raw_item in raw_suggestions.get("irrelevant_content") or []:
        item = IrrelevantContent.model_validate(raw_item)
        grounded = _ground_irrelevant(item, resume_text, notes)
        if grounded is not None:
            irrelevant.append(grounded)

    return ImprovementReport(
        irrelevant_content=irrelevant,
        missing_keywords=find_missing_keywords(gap_report),
        weak_bullet_candidates=find_weak_bullet_candidates(lines, sections, headers),
        bullet_rewrites=rewrites,
        achievement_opportunities=find_achievement_opportunities(lines, sections, headers),
        projects_to_highlight=find_projects_to_highlight(profile, jd),
        section_order=recommend_section_order(profile, resume_text),
        guardrail_notes=notes,
    )


def suggest_resume_improvements(
    resume_text: str,
    profile: ResumeProfile,
    jd: JobDescription,
    gap_report: SkillGapReport,
    progress: Callable[[float, str], None] | None = None,
) -> ImprovementReport:
    """Full Module 5 pipeline: deterministic analysis + LLM suggestions + guardrail.

    ``progress`` optionally receives ``(fraction, label)`` updates at each
    real pipeline stage boundary.
    """

    def report(fraction: float, label: str) -> None:
        if progress is not None:
            progress(fraction, label)

    lines = _lines(resume_text)
    sections = detect_sections(resume_text)
    headers = {index for index, _ in sections}
    weak_candidates = find_weak_bullet_candidates(lines, sections, headers)
    report(0.15, "Deterministic analysis finished — drafting suggestions with the local LLM (this can take a couple of minutes)…")
    raw = llm_service.extract_improvement_suggestions(
        resume_text,
        json.dumps(profile.model_dump(), indent=2),
        json.dumps(jd.model_dump(), indent=2),
        json.dumps(gap_report.model_dump(), indent=2),
        "\n".join(f"- {candidate}" for candidate in weak_candidates) or "(none)",
    )
    report(0.90, "LLM suggestions finished — applying the grounding guardrail…")
    return build_improvement_report(profile, jd, resume_text, gap_report, raw)