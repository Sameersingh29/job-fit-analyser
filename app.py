"""Streamlit UI for Module 1 (Resume Intelligence) and Module 2 (Job Description Intelligence)."""

from __future__ import annotations

import streamlit as st

from core.gap_analyser import analyse_skill_gaps
from core.improvement_engine import suggest_resume_improvements
from core.jd_parser import JobDescriptionError, parse_job_description, split_skills_by_importance
from core.llm_service import LLMError
from core.recommendation_engine import recommend_application
from core.resume_parser import ResumeParserError, parse_resume_with_text
from core.scoring_engine import score_resume_against_job


def render_results(profile) -> None:
    st.success(f"Estimated experience level: **{profile.estimated_experience_level}**")

    left, right = st.columns(2)

    with left:
        st.subheader("Technical skills")
        st.write(", ".join(profile.technical_skills) or "—")
        st.subheader("Soft skills")
        st.write(", ".join(profile.soft_skills) or "—")
        st.subheader("Education")
        for item in profile.education:
            st.write(f"- {item}")
        if not profile.education:
            st.write("—")
        st.subheader("Certifications")
        for item in profile.certifications:
            st.write(f"- {item}")
        if not profile.certifications:
            st.write("—")

    with right:
        st.subheader("Experience")
        for entry in profile.experience:
            company = f" — {entry.company}" if entry.company else ""
            dates = (
                f" ({entry.start_date or '?'} → {entry.end_date or '?'})"
                if (entry.start_date or entry.end_date)
                else ""
            )
            internship = " *(internship)*" if entry.is_internship else ""
            st.write(f"- **{entry.role or 'Unknown role'}**{company}{dates}{internship}")
            if entry.technologies:
                st.write("  Technologies: " + ", ".join(entry.technologies))
        if not profile.experience:
            st.write("—")
        st.subheader("Projects")
        for project in profile.projects:
            technologies = f" ({', '.join(project.technologies)})" if project.technologies else ""
            st.write(f"- **{project.name or 'Unnamed project'}**{technologies}")
            if project.description:
                st.write(f"  {project.description}")
        if not profile.projects:
            st.write("—")

    st.subheader("Weak or missing sections")
    if profile.weak_or_missing_sections:
        st.warning("\n".join(f"- {flag}" for flag in profile.weak_or_missing_sections))
    else:
        st.success("No weak or missing sections detected.")

    with st.expander("Raw JSON output"):
        st.json(profile.model_dump())


def render_resume_module() -> None:
    st.caption("Module 1 — Resume Intelligence: turn a resume (PDF/DOCX) into structured JSON.")

    uploaded = st.file_uploader("Upload a resume", type=["pdf", "docx"])
    if uploaded is None:
        st.info("Upload a PDF or DOCX resume to begin.")
        return

    st.write(f"**File:** {uploaded.name}")

    if not st.button("Analyse resume", type="primary"):
        st.info("Click **Analyse resume** to run the pipeline.")
        return

    try:
        with st.spinner("Extracting text and analysing with the local LLM…"):
            uploaded.seek(0)
            profile, _ = parse_resume_with_text(uploaded, uploaded.name)
    except (ResumeParserError, LLMError) as error:
        st.error(str(error))
        return

    render_results(profile)


def _requirement_line(item) -> str:
    importance = " *(preferred)*" if item.importance == "preferred" else ""
    return f"- **{item.skill or item.name}**{importance}"


def render_jd_results(jd) -> None:
    if jd.job_title:
        st.success(f"Job title: **{jd.job_title}**")
    else:
        st.warning("Job title not specified.")

    meta = []
    if jd.location:
        meta.append(f"**Location:** {jd.location}")
    if jd.salary:
        meta.append(f"**Salary:** {jd.salary}")
    years = jd.experience
    if years.minimum_years is not None or years.maximum_years is not None:
        low = years.minimum_years if years.minimum_years is not None else "?"
        high = years.maximum_years if years.maximum_years is not None else "?"
        meta.append(f"**Experience:** {low}–{high} years")
    if jd.education.qualifications or jd.education.required:
        st.write("**Education:** " + (", ".join(jd.education.qualifications) or "required (unspecified field)"))
    if meta:
        st.write(" · ".join(meta))

    mandatory, preferred = split_skills_by_importance(jd)

    left, right = st.columns(2)

    with left:
        st.subheader("Mandatory technical skills")
        st.write(", ".join(mandatory) or "—")
        st.subheader("Preferred technical skills")
        st.write(", ".join(preferred) or "—")
        st.subheader("Certifications")
        for item in jd.certifications:
            st.write(_requirement_line(item))
        if not jd.certifications:
            st.write("—")

    with right:
        st.subheader("Responsibilities")
        for item in jd.responsibilities:
            st.write(f"- {item}")
        if not jd.responsibilities:
            st.write("—")
        st.subheader("Domain knowledge")
        st.write(", ".join(jd.domain_knowledge) or "—")
        st.subheader("Other requirements")
        for item in jd.other_requirements:
            st.write(f"- {item}")
        if not jd.other_requirements:
            st.write("—")

    st.subheader("Extraction warnings")
    if jd.extraction_warnings:
        st.warning("\n".join(f"- {flag}" for flag in jd.extraction_warnings))
    else:
        st.success("Everything in the posting was extracted cleanly.")

    with st.expander("Raw JSON output"):
        st.json(jd.model_dump())


def render_jd_module() -> None:
    st.caption("Module 2 — Job Description Intelligence: paste a posting, get structured JSON.")

    jd_text = st.text_area(
        "Paste the job description",
        height=320,
        placeholder="Paste the full job description here…",
    )

    if not st.button("Analyse job description", type="primary"):
        st.info("Click **Analyse job description** to run the pipeline.")
        return

    try:
        with st.spinner("Analysing the job description with the local LLM…"):
            jd = parse_job_description(jd_text)
    except (JobDescriptionError, LLMError) as error:
        st.error(str(error))
        return

    render_jd_results(jd)


def render_fit_results(analysis) -> None:
    label_column, score_column = st.columns([3, 1])
    with score_column:
        st.metric("Overall job fit", f"{analysis.overall_score:g}/100")
    with label_column:
        st.subheader(analysis.fit_label)
        if analysis.weights_renormalised:
            inactive = [c.label for c in analysis.components if not c.active]
            st.caption(
                "Weights re-normalised across active categories; the posting leaves out: "
                + ", ".join(inactive)
            )

    for component in analysis.components:
        if not component.active:
            st.write(f"- **{component.label}** — not specified in the job description *(weight re-normalised)*")
            continue
        st.write(
            f"- **{component.label}** — {component.raw_score * 100:.0f}% "
            f"({component.weighted_points:.2f} of {component.effective_weight * 100:.2f})"
        )
        if component.matched:
            st.write("  Matched: " + ", ".join(item.requirement for item in component.matched))
        if component.partial:
            st.write("  Partial: " + ", ".join(item.requirement for item in component.partial))
        if component.missing:
            st.write("  Missing: " + ", ".join(component.missing))
        for note in component.notes:
            st.caption(note)

    with st.expander("Raw JSON output"):
        st.json(analysis.model_dump())


def _gap_line(item) -> str:
    importance = "mandatory" if item.importance == "mandatory" else "preferred"
    if item.status == "matched":
        return f"- ✓ **{item.skill}** ({importance}) — {item.evidence}"
    if item.status == "partial":
        return f"- ⚠ **{item.skill}** ({importance}) — {item.reason}"
    flags = []
    if item.critical:
        flags.append("critical")
    if item.quick_to_learn:
        flags.append("quick to learn")
    if item.needs_practice:
        flags.append("needs project practice")
    suffix = f" — {'; '.join(flags)}" if flags else ""
    return f"- ✗ **{item.skill}** ({importance}){suffix}"


def render_gap_results(report) -> None:
    st.subheader("Skill gap analysis")
    for line in report.summary:
        st.caption(line)

    matched_column, partial_column, missing_column = st.columns(3)
    with matched_column:
        st.write(f"**Matched ({len(report.matched)})**")
        for item in report.matched:
            st.write(_gap_line(item))
        if not report.matched:
            st.write("—")
    with partial_column:
        st.write(f"**Partial ({len(report.partial)})**")
        for item in report.partial:
            st.write(_gap_line(item))
        if not report.partial:
            st.write("—")
    with missing_column:
        st.write(f"**Missing ({len(report.missing)})**")
        for item in report.missing:
            st.write(_gap_line(item))
        if not report.missing:
            st.write("—")

    focus_column, nice_column = st.columns(2)
    with focus_column:
        st.write("**Critical gaps**")
        st.write(", ".join(report.critical_skills) or "—")
        st.write("**Learn quickly**")
        st.write(", ".join(report.quick_to_learn) or "—")
        st.write("**Needs project practice**")
        st.write(", ".join(report.needs_practice) or "—")
    with nice_column:
        st.write("**Nice-to-have (preferred)**")
        st.write(", ".join(report.nice_to_have) or "—")

    with st.expander("Skill gap JSON"):
        st.json(report.model_dump())


def render_fit_module() -> None:
    st.caption("Modules 3, 4 & 7 — Job Fit Scoring, Skill Gap Analysis and Application Recommendation.")

    left, right = st.columns(2)
    with left:
        uploaded = st.file_uploader("Upload a resume", type=["pdf", "docx"], key="fit_resume")
    with right:
        jd_text = st.text_area("Paste the job description", height=240, key="fit_jd")

    if not st.button("Calculate job fit", type="primary"):
        st.info("Upload a resume, paste a job description, then click **Calculate job fit**.")
        return
    if uploaded is None or not jd_text.strip():
        st.error("Both a resume file and a job description are required.")
        return

    try:
        with st.spinner("Parsing resume and job description, then scoring…"):
            uploaded.seek(0)
            profile = parse_resume(uploaded, uploaded.name)
            jd = parse_job_description(jd_text)
            analysis = score_resume_against_job(profile, jd)
            gaps = analyse_skill_gaps(profile, jd)
            recommendation = recommend_application(analysis, gap_report=gaps, profile=profile)
    except (ResumeParserError, JobDescriptionError, LLMError) as error:
        st.error(str(error))
        return

    render_recommendation(recommendation)
    render_fit_results(analysis)
    render_gap_results(gaps)


def render_recommendation(recommendation) -> None:
    st.subheader("Application recommendation")
    if recommendation.band == "Strong match":
        st.success(f"**{recommendation.band} — {recommendation.advice}**")
    elif recommendation.band == "Good match":
        st.success(f"**{recommendation.band} — {recommendation.advice}**")
    elif recommendation.band == "Moderate match":
        st.warning(f"**{recommendation.band} — {recommendation.advice}**")
    else:
        st.error(f"**{recommendation.band} — {recommendation.advice}**")

    st.write(recommendation.headline)
    if recommendation.action_items:
        st.write("**Before applying:**")
        for number, action in enumerate(recommendation.action_items, start=1):
            st.write(f"{number}. {action}")
    st.caption(recommendation.disclaimer)


def render_improvement_results(report) -> None:
    if report.guardrail_notes:
        st.caption("Guardrail: " + " · ".join(report.guardrail_notes))

    left, right = st.columns(2)
    with left:
        st.subheader("Missing keywords")
        for item in report.missing_keywords:
            evidence = f" *(related: {item.evidence})*" if item.evidence else ""
            st.write(f"- **{item.keyword}** ({item.importance}, {item.status}){evidence} — {item.where_to_add}")
        if not report.missing_keywords:
            st.write("—")
        st.subheader("Projects to highlight")
        for item in report.projects_to_highlight:
            st.write(f"- **{item.project}** — {item.reason}")
        if not report.projects_to_highlight:
            st.write("—")
        st.subheader("Recommended section order")
        if report.section_order:
            st.write(" → ".join(report.section_order.recommended_order))
            st.caption(f"Detected: {' → '.join(report.section_order.detected_order)}")
            if report.section_order.reason:
                st.caption(report.section_order.reason)
        else:
            st.write("—")

    with right:
        st.subheader("Irrelevant content")
        for item in report.irrelevant_content:
            st.write(f"- \"{item.content}\" — {item.reason}")
        if not report.irrelevant_content:
            st.write("—")
        st.subheader("Weak bullets found")
        for candidate in report.weak_bullet_candidates:
            st.write(f"- {candidate}")
        if not report.weak_bullet_candidates:
            st.write("—")

    st.subheader("Stronger bullet suggestions")
    for item in report.bullet_rewrites:
        st.write(f"- ~~{item.original}~~")
        st.write(f"  **→** {item.suggested}")
        if item.reason:
            st.caption(item.reason)
    if not report.bullet_rewrites:
        st.write("—")

    st.subheader("Where measurable achievements could be added")
    for item in report.achievement_opportunities:
        st.write(f"- **{item.location}**: \"{item.original}\" — {item.suggestion}")
        if item.metric_hints:
            st.caption("Hints: " + "; ".join(item.metric_hints))
    if not report.achievement_opportunities:
        st.write("—")

    with st.expander("Raw JSON output"):
        st.json(report.model_dump())


def render_improvement_module() -> None:
    st.caption("Module 5 — Resume Improvement Suggestions: grounded, job-tailored improvements.")

    left, right = st.columns(2)
    with left:
        uploaded = st.file_uploader("Upload a resume", type=["pdf", "docx"], key="improve_resume")
    with right:
        jd_text = st.text_area("Paste the job description", height=240, key="improve_jd")

    if not st.button("Suggest improvements", type="primary"):
        st.info("Upload a resume, paste a job description, then click **Suggest improvements**.")
        return
    if uploaded is None or not jd_text.strip():
        st.error("Both a resume file and a job description are required.")
        return

    try:
        with st.spinner("Parsing resume and job description, then drafting suggestions…"):
            uploaded.seek(0)
            profile, resume_text = parse_resume_with_text(uploaded, uploaded.name)
            jd = parse_job_description(jd_text)
            gap_report = analyse_skill_gaps(profile, jd)
            report = suggest_resume_improvements(resume_text, profile, jd, gap_report)
    except (ResumeParserError, JobDescriptionError, LLMError) as error:
        st.error(str(error))
        return

    render_improvement_results(report)


def main() -> None:
    st.set_page_config(page_title="Job Fit Analyser", page_icon="📄", layout="wide")
    st.title("Job Fit Analyser")

    resume_tab, jd_tab, fit_tab, improvement_tab = st.tabs(
        ["Resume Intelligence", "Job Description Intelligence", "Job Fit Score", "Resume Improvement"]
    )
    with resume_tab:
        render_resume_module()
    with jd_tab:
        render_jd_module()
    with fit_tab:
        render_fit_module()
    with improvement_tab:
        render_improvement_module()


if __name__ in {"__main__", "__page__"}:
    main()