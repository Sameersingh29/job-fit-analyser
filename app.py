"""Streamlit UI for Module 1: Resume Intelligence."""

from __future__ import annotations

import streamlit as st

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


def main() -> None:
    st.set_page_config(page_title="Job Fit Analyser", page_icon="📄", layout="wide")
    st.title("Job Fit Analyser")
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


if __name__ == "__page__":
    main()
