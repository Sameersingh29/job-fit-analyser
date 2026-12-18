# job-fit-analyser

LLM-assisted job fit analysis. Compares a candidate's resume against a job
description using a local LLM (Ollama) and returns structured JSON at every step.

Currently implements **Module 1 (V1): Resume Intelligence**.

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

## Setup

```bash
pip install -r requirements.txt

# Ollama
ollama serve
ollama create job-fit-model -f Modelfile        # base model: qwen3.5:2b
# or point at any pulled model:
export OLLAMA_MODEL=qwen3.5:2b
```

Run the UI:

```bash
streamlit run app.py
```

Configuration lives in `config/settings.py` and is overridden by env vars:
`OLLAMA_HOST`, `OLLAMA_MODEL`, `LLM_TEMPERATURE`, `LLM_TIMEOUT_SECONDS`,
`LLM_MAX_TOKENS`, `LLM_THINK`, `MAX_EXTRACTION_ATTEMPTS`, `MIN_RESUME_WORDS`.
Thinking mode is disabled by default (`LLM_THINK=false`) so the small model
spends its token budget on the JSON answer instead of reasoning.

## Tests

```bash
python3 -m pytest tests/ -v
```

No Ollama server required — LLM calls are mocked.

## Layout

```
app.py                     Streamlit upload UI
config/settings.py         env-overridable settings
core/resume_parser.py      pipeline: extract → LLM → validate → post-process
core/llm_service.py        Ollama JSON-mode client, repair + retry
prompts/                   LLM prompt templates
models/                    pydantic schemas (resume/job/analysis)
database/                  V2: SQLite persistence
tests/                     pytest suite
eval/                      2B vs 4B model benchmark (planned)
sample_data/               sample resume + job description
```
