# job-fit-analyser

LLM-assisted job fit analysis. Compares a candidate's resume against a job
description using a local LLM (Ollama) and returns structured JSON at every step.

Currently implements **Module 1 (V1): Resume Intelligence**, **Module 2 (V1): Job
Description Intelligence**, **Module 3 (V1): Job Fit Scoring Engine**,
**Module 4 (V1): Skill Gap Analysis**, **Module 5 (V1): Resume Improvement
Suggestions** and **Module 7 (V1): Job Application Recommendation**
(Module 6 is skipped in V1).

## Module 1 — Resume Intelligence

Upload a resume (PDF/DOCX) → text extraction → local LLM → validated JSON:

```json
{
  "technical_skills": ["Python", "AWS", "Terraform", "Git"],
  "soft_skills": [],
  "experience": [
    {
      "role": "Cloud Engineering Intern",
      "company": "NimbusWorks",
      "start_date": "Jun 2024",
      "end_date": "Dec 2024",
      "is_internship": true,
      "technologies": ["AWS", "Terraform", "Git"]
    }
  ],
  "estimated_experience_level": "Intern / Entry-level",
  "education": ["B.Tech Computer Science"],
  "projects": [{"name": "Portfolio site", "description": null, "technologies": ["Python", "Docker", "AWS"]}],
  "certifications": ["AWS Cloud Practitioner (Amazon, 2025)"],
  "weak_or_missing_sections": []
}
```

- The LLM only extracts raw facts (`prompts/resume_extraction.txt`).
- `estimated_experience_level` and `weak_or_missing_sections` are computed
  deterministically from the extracted evidence (dates, internships, section
  presence), so both are testable without a live model.
- Unlisted fields return `null` or `[]`.
- The LLM is the only extraction path: if Ollama is unreachable or keeps
  returning invalid JSON, a clear error is raised.

## Module 2 — Job Description Intelligence

Paste a job description → local LLM → validated JSON (`models/job_schema.py`):

```json
{
  "job_title": "Junior Cloud Engineer",
  "location": null,
  "salary": null,
  "experience": {"minimum_years": 0, "maximum_years": 2},
  "education": {
    "required": true,
    "qualifications": ["B.Tech Computer Science", "B.Tech related field"],
    "evidence": "A B.Tech in Computer Science or a related field is required."
  },
  "technical_skills": [
    {"skill": "Python", "importance": "mandatory", "evidence": "Candidates should have knowledge of Python, AWS, Linux, Terraform and Git."},
    {"skill": "Docker", "importance": "preferred", "evidence": "Experience with Docker and Kubernetes is preferred."}
  ],
  "responsibilities": [],
  "certifications": [],
  "domain_knowledge": ["Cloud Engineering"],
  "other_requirements": [],
  "extraction_warnings": [
    "location not specified",
    "salary not specified",
    "responsibilities not listed",
    "certifications not listed",
    "domain_knowledge derived from job_title"
  ]
}
```

- Rule 1 — evidence: every `technical_skills` / `certifications` item and the
  `education` block carry an `evidence` quote from the original posting;
  items without one are flagged in `extraction_warnings`.
- Rule 2 — no invention: fields the posting does not state stay `null` / `[]`
  and are listed in `extraction_warnings` (computed deterministically, not by
  the LLM).
- `technical_skills` is a flat list; `split_skills_by_importance` in
  `core/jd_parser.py` splits it into mandatory/preferred name lists for Module 3
  scoring.
- See `sample_data/sample_job_description.txt` for the sample posting.

## Module 3 — Job Fit Scoring Engine

`ResumeProfile` + `JobDescription` → deterministic weighted score, pure Python,
no LLM involved in the arithmetic:

| Component | Weight |
| --- | --- |
| Technical skills match | 35% |
| Experience match | 20% |
| Project relevance | 15% |
| Education match | 10% |
| Certifications | 5% |
| Responsibilities match | 15% |

- Skill matching (`core/skill_matcher.py`) is exact-match after normalisation
  plus a small alias map (`k8s` → Kubernetes); partial matches (token overlap
  or safe substring, e.g. `Terraform CLI` vs Terraform) earn 0.5 credit.
- Mandatory requirements carry 75% of their component's weight when preferred
  ones are also present.
- Empty JD categories (e.g. `certifications: []`) are marked *inactive* and
  their weight is re-normalised across the active categories, so unspecified
  JD sections do not distort the score. Resume-side emptiness (no projects,
  no certifications) still scores 0 inside its active weight.
- Overall result: `overall_score` 0–100 with a fit label
  (≥80 Good match, ≥60 Moderate, ≥40 Weak, else Poor), plus per-component
  `raw_score`, `effective_weight`, `weighted_points` and the matched /
  partial / missing lists Module 4 will explain.

```json
{
  "overall_score": 80.0,
  "fit_label": "Good match",
  "weights_renormalised": false,
  "components": [
    {"component": "technical_skills", "label": "Technical skills", "weight": 0.35, "effective_weight": 0.35, "active": true, "raw_score": 0.9, "weighted_points": 31.5},
    {"component": "experience", "label": "Experience", "weight": 0.2, "effective_weight": 0.2, "active": true, "raw_score": 0.7, "weighted_points": 14.0},
    {"component": "projects", "label": "Project relevance", "weight": 0.15, "effective_weight": 0.15, "active": true, "raw_score": 0.85, "weighted_points": 12.75},
    {"component": "education", "label": "Education", "weight": 0.1, "effective_weight": 0.1, "active": true, "raw_score": 1.0, "weighted_points": 10.0},
    {"component": "certifications", "label": "Certifications", "weight": 0.05, "effective_weight": 0.05, "active": true, "raw_score": 0.4, "weighted_points": 2.0},
    {"component": "responsibilities", "label": "Responsibilities", "weight": 0.15, "effective_weight": 0.15, "active": true, "raw_score": 0.65, "weighted_points": 9.75}
  ]
}
```

## Module 4 — Skill Gap Analysis

`ResumeProfile` + `JobDescription` → `SkillGapReport` (`models/analysis_schema.py`),
pure Python, no LLM. Every JD skill lands in one of three buckets:

- **Matched** — evidenced in the resume (technical skills + experience/project
  technologies), with the evidence string.
- **Partial** — related evidence only, from two sources: token-level partials
  from `core/skill_matcher.py` (e.g. `Terraform CLI` vs Terraform) and family
  inference from `core/skill_knowledge.py` (Docker counts as related container
  experience for a Kubernetes requirement).
- **Missing** — no evidence at all.

Missing skills are annotated with a small curated knowledge base:

- `critical_skills` — missing **mandatory** skills.
- `quick_to_learn` — missing skills tagged *quick* (Git, Docker, Linux basics…).
- `needs_practice` — missing skills tagged *practice* (Kubernetes, Terraform,
  cloud platforms…): they require hands-on project experience.
- `nice_to_have` — every **preferred** JD skill, matched or not.

The knowledge base is static and easily editable; unmapped skills get no
annotation. The report is shown in the Job Fit tab alongside the score.

## Module 5 — Resume Improvement Suggestions

`ResumeProfile` + `JobDescription` + gap report → `ImprovementReport`
(`models/suggestion_schema.py`). The LLM only writes free-text suggestions;
everything checkable is computed deterministically, and a **guardrail** in
`core/improvement_engine.py` drops any LLM output not grounded in the resume:

- Deterministic: missing keywords (from the gap report, with honest
  where-to-add advice), projects to highlight (ranked by JD skill overlap),
  weak bullet candidates (weak openers / unquantified short lines in
  experience & projects), measurable-achievement opportunities (unquantified
  lines + verb-specific metric hints), recommended section order
  (entry-level vs experienced templates).
- LLM (`prompts/improvement_suggestions.txt`): irrelevant-content
  identification and stronger action-oriented bullet rewrites, under strict
  grounding rules.
- Guardrail (deterministic, applied to every LLM item): the quoted original
  must exist in the resume, no number may appear unless it is already in the
  resume, and the rewrite must reference at least one resume/JD-evidenced
  term. Dropped items are listed in `guardrail_notes`.

```
Original:  Worked on AWS infrastructure.
Suggested: Managed AWS cloud infrastructure and automated deployment
           workflows using Terraform.
```

## Module 7 — Job Application Recommendation

`JobFitAnalysis` (+ gap/improvement context) → `ApplicationRecommendation`
(`core/recommendation_engine.py`), fully deterministic, no LLM. Bands and
cutoffs live in `settings.RECOMMENDATION_BANDS`, aligned with the Module 3 fit
labels:

| Score | Band | Advice |
| --- | --- | --- |
| ≥90 | Strong match | Apply |
| ≥80 | Good match | Apply after minor improvements |
| ≥60 | Moderate match | Apply if interested, but address gaps |
| <60 | Weak match | Consider other roles or build relevant experience first |

The report contains a headline (e.g. "Worth applying — strong technical skills
alignment, relevant experience, good project relevance, minor gaps in
preferred skills (Docker)."), the strengths/gaps phrases behind it, up to
three prioritised action items (quick-to-learn skills first, then hands-on
practice, then resume-detail improvements, then interview prep on matched
mandatory skills), and the fixed disclaimer:

> This recommendation is an advisory assessment, not a prediction of
> shortlisting or hiring.

## Setup

### Prerequisites

- Python 3.10+ (developed on 3.12)
- [Ollama](https://ollama.com) installed locally

### Install and run

```bash
# 1. Get the code and enter it
git clone https://github.com/Sameersingh29/job-fit-analyser.git
cd job-fit-analyser

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate

# 3. Install the dependencies
pip install -r requirements.txt

# 4. Start Ollama (skip if it already runs as a service)
ollama serve

# 5. Pull the base model
ollama pull qwen3.5:2b

# 6. Create the tuned model the app expects by default (name: job-fit-model)
ollama create job-fit-model -f Modelfile
#    …or skip this and point the app at the raw model instead:
#    export OLLAMA_MODEL=qwen3.5:2b

# 7. Launch the UI (opens http://localhost:8501)
streamlit run app.py
```

### Using the app

The UI is a **four-step sequential wizard** (one tab per step). Each step is
locked until the previous one is complete, parsed results are reused by later
steps (no re-uploading), LLM stages show a live progress bar with a completion
message, and the sidebar tracks progress with a **Start over** button that
abandons the current sequence and starts a fresh one.

| Step | Tab | What it does |
| --- | --- | --- |
| 1 | Resume Intelligence | Upload a PDF/DOCX resume → structured resume JSON (saved for later steps) |
| 2 | Job Description Intelligence | Paste a job posting → structured JD JSON (locked until Step 1) |
| 3 | Job Fit Score | Uses Steps 1–2 → weighted score, skill gaps and the apply/no-apply recommendation |
| 4 | Resume Improvement | Uses Steps 1–3 → grounded bullet rewrites, missing keywords, section order |

Try it end to end with `sample_data/sample_resume.pdf` and
`sample_data/sample_job_description.txt`. Everything runs against your local
Ollama instance; no data leaves your machine.

## Configuration

Values live in `config/settings.py` and can be overridden with environment
variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama endpoint |
| `OLLAMA_MODEL` | `job-fit-model` | Model used for all extraction |
| `OLLAMA_KEEP_ALIVE` | `-1` | Keep the model loaded in memory (never unload) |
| `LLM_TEMPERATURE` | `0.1` | Sampling temperature |
| `LLM_TIMEOUT_SECONDS` | `600` | Per-call timeout |
| `LLM_MAX_TOKENS` | `2048` | Maximum output tokens |
| `LLM_THINK` | `false` | Thinking mode for reasoning models |
| `MAX_EXTRACTION_ATTEMPTS` | `3` | JSON repair retries per extraction |
| `MIN_RESUME_WORDS` | `80` | Resume too-short threshold |
| `MIN_JD_WORDS` | `30` | Job description too-short threshold |
| `MAX_PROJECT_HIGHLIGHTS` | `3` | Projects suggested in Module 5 |
| `WEAK_BULLET_MAX_WORDS` | `8` | Unquantified lines at/below this count are weak-bullet candidates |
| `MAX_WEAK_CANDIDATES` | `8` | Cap on weak bullet candidates |
| `MAX_ACHIEVEMENT_OPPORTUNITIES` | `6` | Cap on metric-hint suggestions |

Thinking mode is disabled by default (`LLM_THINK=false`) so the small model
spends its token budget on the JSON answer instead of reasoning. Scoring
weights, fit labels and recommendation cutoffs are plain constants in the same
file (`SCORING_WEIGHTS`, `FIT_LABEL_BANDS`, `RECOMMENDATION_BANDS`); the
skill-family and learning-category knowledge base is `core/skill_knowledge.py`.

## Tests

```bash
python3 -m pytest tests/ -v
```

No Ollama server required — all LLM calls are mocked. The suite covers schema
coercion, deterministic scoring/matching/gap logic, the Module 5 grounding
guardrail and the mocked LLM retry/error paths.

## Troubleshooting

- **"Cannot reach Ollama"** — start it with `ollama serve` (or the desktop
  app) and check that `curl http://localhost:11434` responds.
- **"model not found"** — run `ollama create job-fit-model -f Modelfile`, or
  point at a pulled model with `export OLLAMA_MODEL=qwen3.5:2b`.
- **Slow first answer** — the model loads into memory on the first call;
  subsequent calls are faster.
- **Invalid JSON errors after several retries** — the local model may be too
  small for a very long posting; try `LLM_MAX_TOKENS=4096` or a larger model.

## Layout

```
app.py                     Streamlit UI (sequential wizard: Resume → Job Description → Job Fit Score → Resume Improvement)
Modelfile                  Ollama model definition (temperature, context size)
config/settings.py         env-overridable settings
core/resume_parser.py      pipeline: extract → LLM → validate → post-process
core/jd_parser.py          Module 2 pipeline: validate → LLM → validate → warnings
core/scoring_engine.py     Module 3 deterministic weighted scoring
core/skill_matcher.py      exact/alias/partial skill matching for scoring
core/skill_knowledge.py    curated skill families + learning categories
core/gap_analyser.py       Module 4 skill gap buckets and annotations
core/improvement_engine.py Module 5 grounded improvement suggestions + guardrail
core/recommendation_engine.py Module 7 advisory application recommendation
core/llm_service.py        Ollama JSON-mode client, repair + retry
prompts/                   LLM prompt templates
models/                    pydantic schemas (resume/job/analysis/suggestion)
database/                  V2: SQLite persistence
tests/                     pytest suite
eval/                      2B vs 4B model benchmark (planned)
sample_data/               sample resume + job description
```
