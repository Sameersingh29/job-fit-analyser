"""Deterministic skill matching for the scoring engine.

Pure functions, no LLM: normalise both sides, resolve common aliases, and
classify each JD requirement as exact, partial, or missing against the
candidate's evidence. Partial matches earn PARTIAL_CREDIT in the score and
feed Module 4's matched/missing/partial report.
"""

from __future__ import annotations

import re

from models.analysis_schema import SkillMatch

__all__ = [
    "normalise_skill",
    "tokenise",
    "content_tokens",
    "match_requirements",
    "MatchResult",
]

SKILL_ALIASES: dict[str, str] = {
    "k8s": "kubernetes",
    "js": "javascript",
    "ts": "typescript",
    "golang": "go",
    "postgres": "postgresql",
    "psql": "postgresql",
    "mongo": "mongodb",
    "node": "nodejs",
    "nodejs": "nodejs",
    "node.js": "nodejs",
    "amazon web services": "aws",
    "google cloud platform": "gcp",
    "microsoft azure": "azure",
    "reactjs": "react",
    "react.js": "react",
    "vuejs": "vue",
    "vue.js": "vue",
    "python3": "python",
    ".net": "dotnet",
}

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9+#./-]*")

MIN_PARTIAL_TOKEN_LENGTH = 3
MIN_PARTIAL_SUBSTRING_LENGTH = 3

STOPWORDS = {
    "the", "and", "for", "with", "without", "into", "from", "that", "this",
    "will", "your", "our", "are", "have", "has", "had", "all", "any", "who",
    "you", "work", "team", "role", "job", "must", "should", "would", "like",
    "able", "well", "across", "within", "other", "using", "use", "per", "via",
    "not", "but", "its", "his", "her", "their", "them", "they", "was", "were",
}

_DISTINCT_PREFIX_PAIRS = {("java", "javascript")}


class MatchResult:
    """Outcome of matching one JD requirement list against one evidence pool."""

    __slots__ = ("matched", "partial", "missing")

    def __init__(self) -> None:
        self.matched: list[SkillMatch] = []
        self.partial: list[SkillMatch] = []
        self.missing: list[str] = []

    @property
    def exact_count(self) -> int:
        return len(self.matched)

    @property
    def partial_count(self) -> int:
        return len(self.partial)

    @property
    def total(self) -> int:
        return len(self.matched) + len(self.partial) + len(self.missing)

    def credit_ratio(self, partial_credit: float) -> float:
        if self.total == 0:
            return 0.0
        return (self.exact_count + partial_credit * self.partial_count) / self.total


def normalise_skill(name: str | None) -> str:
    """Lowercase, trim, and alias-map a skill/certification name."""
    text = (name or "").strip().lower().strip(".,;:!\"'`")
    text = re.sub(r"\s+", " ", text)
    return SKILL_ALIASES.get(text, text)


def tokenise(text: str) -> list[str]:
    """Lowercase word tokens that keep +, #, ., /, - inside technical terms."""
    return _TOKEN_RE.findall(text.lower())


def content_tokens(text: str, min_length: int = MIN_PARTIAL_TOKEN_LENGTH) -> set[str]:
    """Lowercase tokens minus function words, for grounding/term checks."""
    return {
        token
        for token in tokenise(text)
        if len(token) >= min_length and token not in STOPWORDS
    }


def _has_token_overlap(left: str, right: str) -> bool:
    left_tokens = {token for token in tokenise(left) if len(token) >= MIN_PARTIAL_TOKEN_LENGTH}
    right_tokens = {token for token in tokenise(right) if len(token) >= MIN_PARTIAL_TOKEN_LENGTH}
    return bool(left_tokens & right_tokens)


def _has_substring_relation(left: str, right: str) -> bool:
    shorter, longer = sorted((left, right), key=len)
    return len(shorter) >= MIN_PARTIAL_SUBSTRING_LENGTH and shorter in longer


def _is_partial(requirement: str, evidence: str) -> bool:
    shorter, longer = sorted((requirement, evidence), key=len)
    if (shorter, longer) in _DISTINCT_PREFIX_PAIRS:
        return False
    return _has_token_overlap(requirement, evidence) or _has_substring_relation(requirement, evidence)


def _best_evidence(requirement: str, pool: list[str]) -> tuple[str, bool, bool] | None:
    """Return (evidence, exact, partial) for the best pool entry, or None."""
    normalised_requirement = normalise_skill(requirement)
    exact: str | None = None
    partial: str | None = None
    for candidate in pool:
        normalised_candidate = normalise_skill(candidate)
        if normalised_candidate == normalised_requirement:
            exact = candidate
            break
        if partial is None and _is_partial(normalised_requirement, normalised_candidate):
            partial = candidate
    if exact is not None:
        return exact, True, False
    if partial is not None:
        return partial, False, True
    return None


def match_requirements(requirements: list[str], pool: list[str]) -> MatchResult:
    """Match each requirement against the evidence pool (exact first, then partial)."""
    result = MatchResult()
    for requirement in requirements:
        found = _best_evidence(requirement, pool)
        if found is None:
            result.missing.append(requirement)
        elif found[1]:
            result.matched.append(SkillMatch(requirement=requirement, evidence=found[0]))
        else:
            result.partial.append(SkillMatch(requirement=requirement, evidence=found[0]))
    return result