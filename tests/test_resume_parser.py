"""Unit tests for Module 1: text extraction, normalisation, level estimation.

No live Ollama server is needed. LLM interaction lives in llm_service and is
covered (with mocks) in test_llm_output.py.
"""

from __future__ import annotations

import io
from datetime import date

import docx as docx_lib
import pytest

from core.resume_parser import (
    PRESENT,
    TextExtractionError,
    UnsupportedFileFormatError,
    detect_weak_or_missing_sections,
    estimate_experience_level,
    extract_text,
    parse_date_token,
)
from models.resume_schema import ExperienceEntry, ProjectEntry, ResumeProfile


def _docx_bytes(paragraphs, table_rows=()) -> bytes:
    document = docx_lib.Document()
    for line in paragraphs:
        document.add_paragraph(line)
    if table_rows:
        table = document.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for row_index, row in enumerate(table_rows):
            for col_index, text in enumerate(row):
                table.cell(row_index, col_index).text = text
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def _minimal_pdf(lines) -> bytes:
    escaped = [line.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)") for line in lines]
    content_ops = ["BT", "/F1 11 Tf", "72 720 Td"]
    for index, line in enumerate(escaped):
        if index:
            content_ops.append("0 -16 Td")
        content_ops.append(f"({line}) Tj")
    content_ops.append("ET")
    stream = "\n".join(content_ops).encode("latin-1")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>"
        ),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref_position = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_position}\n%%EOF"
    ).encode()
    return bytes(out)


def _entry(role="Software Engineer", company=None, start=None, end=None, internship=False, technologies=None):
    return ExperienceEntry(
        role=role,
        company=company,
        start_date=start,
        end_date=end,
        is_internship=internship,
        technologies=technologies or [],
    )


class TestTextExtraction:
    def test_docx_paragraphs_and_tables(self):
        data = _docx_bytes(
            paragraphs=["Alex Kumar", "Skills: Python, Docker"],
            table_rows=[("Company", "Role"), ("NimbusWorks", "Intern")],
        )
        text = extract_text(io.BytesIO(data), "resume.docx")
        assert "Alex Kumar" in text
        assert "Skills: Python, Docker" in text
        assert "NimbusWorks" in text
        assert "Intern" in text

    def test_pdf_extraction(self):
        data = _minimal_pdf(["Alex Kumar - Resume", "Skills: Python, Docker, AWS"])
        text = extract_text(io.BytesIO(data), "resume.pdf")
        assert "Alex Kumar - Resume" in text
        assert "Skills: Python, Docker, AWS" in text

    def test_unsupported_extension_raises(self):
        with pytest.raises(UnsupportedFileFormatError):
            extract_text(io.BytesIO(b"plain text"), "resume.txt")

    def test_empty_pdf_raises(self):
        with pytest.raises(TextExtractionError):
            extract_text(io.BytesIO(b""), "resume.pdf")


class TestParseDateToken:
    @pytest.mark.parametrize(
        ("token", "expected"),
        [
            ("Jan 2023", (2023, 1)),
            ("September 2024", (2024, 9)),
            ("Dec 2021", (2021, 12)),
            ("01/2023", (2023, 1)),
            ("2023-07", (2023, 7)),
            ("2020", (2020, 6)),
            ("Present", PRESENT),
            ("Till date", PRESENT),
            ("N/A", None),
            ("", None),
            (None, None),
            ("13/2023", None),
        ],
    )
    def test_tokens(self, token, expected):
        assert parse_date_token(token) == expected


class TestEstimateExperienceLevel:
    def test_no_experience(self):
        assert estimate_experience_level([]) == "Intern / Entry-level"

    def test_internship_only_is_capped(self):
        entries = [_entry(role="Intern", start="Jan 2010", end="Jan 2015", internship=True)]
        level = estimate_experience_level(entries, reference_date=date(2025, 1, 1))
        assert level == "Intern / Entry-level"

    def test_mixed_internship_and_job_counts_months(self):
        entries = [
            _entry(start="Jun 2010", end="Dec 2010", internship=True),
            _entry(start="Jan 2015", end="Dec 2018"),
        ]
        level = estimate_experience_level(entries, reference_date=date(2025, 1, 1))
        assert level == "Mid-level"

    def test_band_boundaries(self):
        cases = [
            ("Jan 2018", "Jun 2019", "Junior"),
            ("Jan 2015", "Dec 2018", "Mid-level"),
            ("Jan 2012", "Jun 2019", "Senior"),
            ("Jan 1999", "Jan 2012", "Lead / Principal"),
        ]
        for start, end, expected in cases:
            level = estimate_experience_level([_entry(start=start, end=end)], reference_date=date(2025, 1, 1))
            assert level == expected

    def test_present_end_uses_reference_date(self):
        entries = [_entry(start="Jan 2024", end="Present")]
        level = estimate_experience_level(entries, reference_date=date(2025, 6, 1))
        assert level == "Junior"

    def test_missing_end_date_counts_minimum(self):
        entries = [_entry(start="Jan 2010", end=None)]
        level = estimate_experience_level(entries, reference_date=date(2025, 1, 1))
        assert level == "Intern / Entry-level"

    def test_fallback_on_unparseable_dates(self):
        one = [_entry(start="sometime", end=None)]
        three = [_entry(role=f"Role {i}") for i in range(3)]
        assert estimate_experience_level(one) == "Junior"
        assert estimate_experience_level(three) == "Senior"


def _full_profile() -> ResumeProfile:
    return ResumeProfile(
        technical_skills=["Python"],
        soft_skills=["Communication"],
        experience=[_entry(start="Jan 2015", end="Jan 2020")],
        education=["B.Tech Computer Science"],
        projects=[ProjectEntry(name="Portfolio")],
        certifications=["AWS Solutions Architect"],
    )


class TestWeakSections:
    def test_empty_profile_flags_everything(self):
        profile = ResumeProfile()
        flags = detect_weak_or_missing_sections(profile, "short resume")
        joined = "\n".join(flags)
        assert "very short" in joined
        assert "No technical skills identified" in flags
        assert "No work or internship experience listed" in flags
        assert "No education information found" in flags
        assert "No projects listed" in flags
        assert "No certifications listed" in flags
        assert "quantified" in joined

    def test_complete_profile_has_no_flags(self):
        rich_text = "achievements " * 100 + "improved latency by 30 percent"
        assert detect_weak_or_missing_sections(_full_profile(), rich_text) == []

    def test_missing_experience_dates_flagged(self):
        profile = _full_profile()
        profile.experience = [_entry(start=None, end=None)]
        flags = detect_weak_or_missing_sections(profile, "rich text " * 30 + "with 5 numbers")
        assert "Some experience entries are missing dates" in flags


class TestNormalisation:
    def test_lenient_raw_output_is_normalised(self):
        raw = {
            "technical_skills": [{"name": "Python"}, "aws", "Python", None, 42],
            "experience": {"role": "Intern", "is_internship": "true", "technologies": ["AWS"]},
            "education": [{"degree": "B.Tech"}, "M.Sc"],
            "unknown_field": "ignored",
        }
        profile = ResumeProfile.model_validate(raw)
        assert profile.technical_skills == ["Python", "aws", "42"]
        assert len(profile.experience) == 1
        assert profile.experience[0].role == "Intern"
        assert profile.experience[0].is_internship is True
        assert profile.education == ["B.Tech", "M.Sc"]
        assert profile.certifications == []
        assert profile.estimated_experience_level is None

    def test_skill_dedup_is_case_insensitive(self):
        profile = ResumeProfile.model_validate({"technical_skills": ["Docker", "docker", "DOCKER"]})
        assert profile.technical_skills == ["Docker"]

    def test_string_experience_becomes_entry(self):
        profile = ResumeProfile.model_validate({"experience": ["Cloud Engineering Intern"]})
        assert profile.experience[0].role == "Cloud Engineering Intern"
