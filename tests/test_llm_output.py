"""Unit tests for llm_service: JSON repair, retries, and error handling.

All tests mock llm_service._chat, so no Ollama server is required.
"""

from __future__ import annotations

import json

import pytest

from core import llm_service
from core.llm_service import LLMError, build_extraction_prompt, extract_json_object, extract_resume_profile

VALID = json.dumps(
    {
        "technical_skills": ["Python"],
        "soft_skills": [],
        "experience": [],
        "education": [],
        "projects": [],
        "certifications": [],
    }
)


class TestExtractJsonObject:
    def test_plain_json(self):
        assert extract_json_object(VALID) == json.loads(VALID)

    def test_fenced_json(self):
        assert extract_json_object(f"```json\n{VALID}\n```") == json.loads(VALID)

    def test_prose_around_json(self):
        assert extract_json_object(f"Here is the result:\n{VALID}\nThanks!") == json.loads(VALID)

    def test_think_tags_stripped(self):
        assert extract_json_object(f"<think>reasoning here</think>{VALID}") == json.loads(VALID)

    def test_trailing_comma_tolerated(self):
        assert extract_json_object('{"technical_skills": ["Python", "AWS",]}') == {
            "technical_skills": ["Python", "AWS"]
        }

    def test_braces_inside_strings(self):
        text = '{"education": ["wrote \\\"{not json}\\\" guide"], "experience": []}'
        assert extract_json_object(text) == {
            "education": ['wrote "{not json}" guide'],
            "experience": [],
        }

    def test_garbage_returns_none(self):
        assert extract_json_object("I could not find anything in this resume") is None
        assert extract_json_object("{ broken") is None
        assert extract_json_object("") is None

    def test_non_object_json_returns_none(self):
        assert extract_json_object("[1, 2, 3]") is None


class TestPrompt:
    def test_prompt_contains_schema_and_resume(self):
        prompt = build_extraction_prompt("MY RESUME TEXT")
        assert "MY RESUME TEXT" in prompt
        assert "technical_skills" in prompt
        assert "__RESUME_TEXT__" not in prompt


def _fake_chat(responses):
    calls = {"count": 0}

    def fake_chat(messages):
        calls["count"] += 1
        return responses[min(calls["count"] - 1, len(responses) - 1)]

    return fake_chat, calls


class TestExtractResumeProfile:
    def test_valid_first_response(self, monkeypatch):
        fake, calls = _fake_chat([VALID])
        monkeypatch.setattr(llm_service, "_chat", fake)
        assert extract_resume_profile("resume text") == json.loads(VALID)
        assert calls["count"] == 1

    def test_retry_recovers_from_invalid_json(self, monkeypatch):
        fake, calls = _fake_chat(["not json at all", VALID])
        monkeypatch.setattr(llm_service, "_chat", fake)
        result = extract_resume_profile("resume text")
        assert result["technical_skills"] == ["Python"]
        assert calls["count"] == 2

    def test_retry_exhaustion_raises(self, monkeypatch):
        monkeypatch.setattr(llm_service, "_chat", _fake_chat(["still not json"])[0])
        monkeypatch.setattr(llm_service.settings, "MAX_EXTRACTION_ATTEMPTS", 2)
        with pytest.raises(LLMError, match="2 attempts"):
            extract_resume_profile("resume text")

    def test_unrelated_json_is_rejected(self, monkeypatch):
        monkeypatch.setattr(llm_service, "_chat", _fake_chat(['{"unrelated": true}'])[0])
        with pytest.raises(LLMError):
            extract_resume_profile("resume text")

    def test_connection_error_raises_clear_message(self, monkeypatch):
        def boom(messages):
            raise ConnectionError("connection refused")

        monkeypatch.setattr(llm_service, "_chat", boom)
        with pytest.raises(LLMError, match="Ollama"):
            extract_resume_profile("resume text")
