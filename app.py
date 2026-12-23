"""Streamlit UI for the Job Fit Analyser: a four-step sequential analysis wizard.

Step 1 (Module 1) Resume Intelligence: resume file -> structured resume JSON.
Step 2 (Module 2) Job Description Intelligence: pasted posting -> structured JD JSON.
Step 3 (Modules 3, 4 & 7) Job Fit Score: weighted score, skill gaps, application recommendation.
Step 4 (Module 5) Resume Improvement: grounded, job-tailored improvement suggestions.

Parsed results are kept in st.session_state and reused by later steps, so the
resume and job description are never uploaded or analysed twice. Each step is
locked until the previous one is complete, every LLM stage shows a live
progress bar and a completion message, and the sidebar offers a restart that
abandons the current sequence and starts a fresh one.
"""

from __future__ import annotations

import threading
import time

import streamlit as st

from core.gap_analyser import analyse_skill_gaps
from core.improvement_engine import suggest_resume_improvements
from core.jd_parser import JobDescriptionError, parse_job_description, split_skills_by_importance
from core.llm_service import LLMError
from core.recommendation_engine import recommend_application
from core.resume_parser import ResumeParserError, parse_resume_with_text
from core.scoring_engine import score_resume_against_job

_STEPS = ["Resume Intelligence", "Job Description Intelligence", "Job Fit Score", "Resume Improvement"]

_STEP_KEYS = {
    1: ("resume_profile", "resume_text", "resume_filename"),
    2: ("job_description",),
    3: ("fit_analysis", "gap_report", "recommendation"),
    4: ("improvement_report",),
}

_INPUT_KEYS = ("resume_upload", "jd_text")

_TAB_STATE_KEY = "step_tabs"
_SELECTED_STEP_KEY = "selected_step"

_TICK_SECONDS = 0.2
_JUMP_RATE = 0.35
_CREEP_RATE = 0.0006
_CREEP_SPAN = 0.5
_FINAL_CAP = 0.92


def _analysis_state() -> dict:
    if "analysis" not in st.session_state:
        st.session_state["analysis"] = {}
    return st.session_state["analysis"]


def _step_complete(step: int) -> bool:
    state = _analysis_state()
    return all(state.get(key) is not None for key in _STEP_KEYS[step])


def _store_step(step: int, **values) -> None:
    """Save a step's results and discard any now-stale downstream results."""
    state = _analysis_state()
    state.update(values)
    for later in range(step + 1, len(_STEPS) + 1):
        for key in _STEP_KEYS[later]:
            state.pop(key, None)


def restart_sequence() -> None:
    """Abandon the current sequence: clear all results and saved inputs."""
    st.session_state["analysis"] = {}
    for key in _INPUT_KEYS:
        st.session_state.pop(key, None)


def _render_locked(step: int) -> None:
    st.info(f"🔒 **Step {step} is locked.** Complete **Step {step - 1}: {_STEPS[step - 2]}** first.")


def _run_with_progress(work, bar, caption, initial_label: str):
    """Run ``work(on_progress)`` on a worker thread while animating the bar.

    ``on_progress(fraction, label)`` marks a real pipeline stage boundary: the
    bar moves to the fraction quickly, then creeps forward slowly while the
    current stage runs, never overtaking the next real milestone.
    """
    shared = {"anchor": 0.0, "label": initial_label, "error": None, "result": None, "done": False}

    def on_progress(fraction: float, label: str) -> None:
        shared["anchor"] = max(shared["anchor"], min(float(fraction), 1.0))
        shared["label"] = label

    def runner() -> None:
        try:
            shared["result"] = work(on_progress)
        except Exception as error:
            shared["error"] = error
        finally:
            shared["done"] = True

    threading.Thread(target=runner, daemon=True).start()

    shown = 0.02
    bar.progress(shown)
    caption.markdown(f"*{shared['label']}*")
    while not shared["done"]:
        time.sleep(_TICK_SECONDS)
        anchor = shared["anchor"]
        if shown < anchor:
            shown = min(anchor, shown + (anchor - shown) * _JUMP_RATE)
        else:
            creep_cap = min(anchor + _CREEP_SPAN, _FINAL_CAP)
            if creep_cap > shown:
                shown = min(shown + _CREEP_RATE, creep_cap)
        bar.progress(shown)
        caption.markdown(f"*{shared['label']}*")

    bar.progress(1.0)
    if shared["error"] is not None:
        raise shared["error"]
    return shared["result"]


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


def _render_resume_completed() -> None:
    state = _analysis_state()
    st.success(f"✅ Step 1 complete — resume **{state.get('resume_filename', 'resume')}** analysed and saved.")
    with st.expander("View resume analysis results"):
        render_results(state["resume_profile"])
    st.caption("➡️ Continue with **Step 2: Job Description Intelligence**.")


def render_resume_step() -> None:
    if _step_complete(1):
        _render_resume_completed()
        return

    st.caption("Step 1 of 4 — Module 1, Resume Intelligence: turn a resume (PDF/DOCX) into structured JSON.")

    uploaded = st.file_uploader("Upload a resume", type=["pdf", "docx"], key="resume_upload")
    if uploaded is None:
        st.info("Upload a PDF or DOCX resume to begin.")
        return

    st.write(f"**File:** {uploaded.name}")

    if not st.button("Analyse resume", type="primary"):
        st.info("Click **Analyse resume** to run the pipeline.")
        return

    bar = st.progress(0.0)
    caption = st.empty()
    uploaded.seek(0)
    try:
        profile, resume_text = _run_with_progress(
            lambda on_progress: parse_resume_with_text(uploaded, uploaded.name, progress=on_progress),
            bar,
            caption,
            "Preparing the resume analysis…",
        )
    except (ResumeParserError, LLMError) as error:
        st.error(str(error))
        return
    finally:
        bar.empty()
        caption.empty()

    _store_step(1, resume_profile=profile, resume_text=resume_text, resume_filename=uploaded.name)
    st.rerun()


def _requirement_line(item) -> str:
    importance = " *(preferred)*" if item.importance == "preferred" else ""
    label = getattr(item, "skill", None) or getattr(item, "name", None)
    return f"- **{label or '—'}**{importance}"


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


def _render_jd_completed() -> None:
    st.success("✅ Step 2 complete — job description analysed and saved.")
    with st.expander("View job description results"):
        render_jd_results(_analysis_state()["job_description"])
    st.caption("➡️ Continue with **Step 3: Job Fit Score**.")


def render_jd_step() -> None:
    if _step_complete(2):
        _render_jd_completed()
        return
    if not _step_complete(1):
        _render_locked(2)
        return

    st.caption("Step 2 of 4 — Module 2, Job Description Intelligence: paste a posting, get structured JSON.")

    jd_text = st.text_area(
        "Paste the job description",
        height=320,
        key="jd_text",
        placeholder="Paste the full job description here…",
    )

    if not st.button("Analyse job description", type="primary"):
        st.info("Paste the job description, then click **Analyse job description** to run the pipeline.")
        return

    bar = st.progress(0.0)
    caption = st.empty()
    try:
        jd = _run_with_progress(
            lambda on_progress: parse_job_description(jd_text, progress=on_progress),
            bar,
            caption,
            "Validating the job description text…",
        )
    except (JobDescriptionError, LLMError) as error:
        st.error(str(error))
        return
    finally:
        bar.empty()
        caption.empty()

    _store_step(2, job_description=jd)
    st.rerun()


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


def _render_fit_completed() -> None:
    state = _analysis_state()
    st.success("✅ Step 3 complete — job fit scored and saved.")
    render_recommendation(state["recommendation"])
    with st.expander("View detailed fit score"):
        render_fit_results(state["fit_analysis"])
    with st.expander("View skill gap analysis"):
        render_gap_results(state["gap_report"])
    st.caption("➡️ Continue with **Step 4: Resume Improvement**.")


def render_fit_step() -> None:
    if _step_complete(3):
        _render_fit_completed()
        return
    if not _step_complete(2):
        _render_locked(3)
        return

    st.caption(
        "Step 3 of 4 — Modules 3, 4 & 7: weighted fit score, skill gap analysis "
        "and the application recommendation."
    )
    state = _analysis_state()
    st.write(
        f"Using the resume from Step 1 (**{state.get('resume_filename', 'resume')}**) "
        "and the job description from Step 2 — no re-uploading needed."
    )

    if not st.button("Calculate job fit", type="primary"):
        st.info("Click **Calculate job fit** to score the resume against the job description.")
        return

    profile = state["resume_profile"]
    jd = state["job_description"]

    def score_pipeline(on_progress):
        on_progress(0.15, "Scoring the job fit…")
        analysis = score_resume_against_job(profile, jd)
        on_progress(0.55, "Analysing skill gaps…")
        gaps = analyse_skill_gaps(profile, jd)
        on_progress(0.90, "Building the application recommendation…")
        recommendation = recommend_application(analysis, gap_report=gaps, profile=profile)
        return analysis, gaps, recommendation

    bar = st.progress(0.0)
    caption = st.empty()
    try:
        analysis, gaps, recommendation = _run_with_progress(
            score_pipeline, bar, caption, "Preparing the job fit scoring…"
        )
    finally:
        bar.empty()
        caption.empty()

    _store_step(3, fit_analysis=analysis, gap_report=gaps, recommendation=recommendation)
    st.rerun()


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


def _render_improvement_completed() -> None:
    st.success("✅ Step 4 complete — improvement suggestions saved. The full sequence is finished.")
    with st.expander("View improvement suggestions"):
        render_improvement_results(_analysis_state()["improvement_report"])
    st.caption("🔄 Start a new analysis with **Start over** in the sidebar.")


def render_improvement_step() -> None:
    if _step_complete(4):
        _render_improvement_completed()
        return
    if not _step_complete(3):
        _render_locked(4)
        return

    st.caption("Step 4 of 4 — Module 5, Resume Improvement Suggestions: grounded, job-tailored improvements.")
    state = _analysis_state()
    st.write(
        f"Using the resume from Step 1 (**{state.get('resume_filename', 'resume')}**), "
        "the job description from Step 2 and the skill gap report from Step 3."
    )

    if not st.button("Suggest improvements", type="primary"):
        st.info("Click **Suggest improvements** to draft the suggestions.")
        return

    bar = st.progress(0.0)
    caption = st.empty()
    try:
        report = _run_with_progress(
            lambda on_progress: suggest_resume_improvements(
                state["resume_text"],
                state["resume_profile"],
                state["job_description"],
                state["gap_report"],
                progress=on_progress,
            ),
            bar,
            caption,
            "Preparing the improvement analysis…",
        )
    except (ResumeParserError, JobDescriptionError, LLMError) as error:
        st.error(str(error))
        return
    finally:
        bar.empty()
        caption.empty()

    _store_step(4, improvement_report=report)
    st.rerun()


def _render_sidebar() -> None:
    with st.sidebar:
        st.header("Analysis sequence")
        done = sum(1 for step in range(1, len(_STEPS) + 1) if _step_complete(step))
        st.progress(done / len(_STEPS))
        st.caption(f"{done} of {len(_STEPS)} steps complete")
        for number, title in enumerate(_STEPS, start=1):
            mark = "✅" if _step_complete(number) else "⬜"
            st.write(f"{mark} **Step {number}:** {title}")
        st.button("Start over", on_click=restart_sequence, use_container_width=True)
        st.caption("Restart abandons the current sequence and clears every saved result and input.")


def _tab_label(number: int, title: str) -> str:
    if _step_complete(number):
        mark = "✅"
    elif number == 1 or _step_complete(number - 1):
        mark = "▶️"
    else:
        mark = "🔒"
    return f"{number}. {title} {mark}"


def _on_tab_change() -> None:
    """Record which tab the user switched to (labels carry the step number)."""
    label = st.session_state[_TAB_STATE_KEY]
    st.session_state[_SELECTED_STEP_KEY] = int(label.split(".", 1)[0])


def main() -> None:
    st.set_page_config(page_title="Job Fit Analyser", page_icon="📄", layout="wide")
    st.title("Job Fit Analyser")
    _render_sidebar()

    labels = [_tab_label(number, title) for number, title in enumerate(_STEPS, start=1)]
    selected = st.session_state.get(_SELECTED_STEP_KEY, 1)
    # Tab labels change whenever a step completes (the emoji marks update), so
    # keep the tabs widget's stored selection aligned with the step the user is
    # on; otherwise a changed label resets the view back to the first tab.
    st.session_state[_TAB_STATE_KEY] = labels[selected - 1]
    tabs = st.tabs(labels, key=_TAB_STATE_KEY, on_change=_on_tab_change)

    renderers = (render_resume_step, render_jd_step, render_fit_step, render_improvement_step)
    with tabs[selected - 1]:
        renderers[selected - 1]()


if __name__ in {"__main__", "__page__"}:
    main()
