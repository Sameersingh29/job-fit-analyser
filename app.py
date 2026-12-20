"""Streamlit UI for Module 1 (Resume Intelligence) and Module 2 (Job Description Intelligence)."""

from __future__ import annotations

import streamlit as st

from core.jd_parser import JobDescriptionError, parse_job_description, split_skills_by_importance
from core.llm_service import LLMError
from core.resume_parser import ResumeParserError, parse_resume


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
            profile = parse_resume(uploaded, uploaded.name)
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


def main() -> None:
    st.set_page_config(page_title="Job Fit Analyser", page_icon="📄", layout="wide")
    st.title("Job Fit Analyser")

    resume_tab, jd_tab = st.tabs(["Resume Intelligence", "Job Description Intelligence"])
    with resume_tab:
        render_resume_module()
    with jd_tab:
        render_jd_module()


if __name__ in {"__main__", "__page__"}:
    main()