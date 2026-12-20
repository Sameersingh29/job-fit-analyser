"""Curated skill knowledge base for the gap analyser.

Families group skills that represent related experience (Docker counts as
related container experience for a Kubernetes requirement). Learning
categories drive the "learn quickly" vs "requires practical project
experience" guidance. Everything is static, deterministic, and easily
editable; unmapped skills simply get no annotation.
"""

from __future__ import annotations

from core.skill_matcher import normalise_skill

__all__ = [
    "SKILL_FAMILIES",
    "FAMILY_LABELS",
    "LEARNING_BY_FAMILY",
    "LEARNING_OVERRIDES",
    "families_for",
    "learning_category",
    "find_related_evidence",
]

SKILL_FAMILIES: dict[str, set[str]] = {
    "containers": {
        "docker", "docker compose", "kubernetes", "podman", "containerd",
        "openshift", "rancher", "helm",
    },
    "cloud_aws": {
        "aws", "ec2", "s3", "lambda", "eks", "rds", "dynamodb", "cloudwatch",
        "iam", "route 53", "sqs", "sns", "cloudfront",
    },
    "cloud_azure": {"azure", "aks", "azure functions", "cosmos db", "azure devops"},
    "cloud_gcp": {"gcp", "google cloud", "gke", "bigquery", "cloud run", "pub/sub"},
    "infrastructure_as_code": {
        "terraform", "cloudformation", "pulumi", "ansible", "chef", "puppet",
    },
    "ci_cd": {
        "jenkins", "github actions", "gitlab ci", "circleci", "argocd",
        "teamcity", "bamboo",
    },
    "version_control": {"git", "github", "gitlab", "bitbucket", "svn", "mercurial"},
    "operating_systems": {
        "linux", "unix", "ubuntu", "centos", "rhel", "debian", "bash",
        "shell scripting", "powershell", "windows server",
    },
    "sql_databases": {
        "sql", "mysql", "postgresql", "sqlite", "sql server", "oracle", "mariadb",
    },
    "nosql_databases": {
        "mongodb", "redis", "cassandra", "dynamodb", "elasticsearch", "neo4j",
    },
    "python_web_frameworks": {"django", "flask", "fastapi"},
    "javascript_frameworks": {"react", "vue", "angular", "next.js", "svelte", "sveltekit"},
    "observability": {
        "prometheus", "grafana", "datadog", "splunk", "elk", "opentelemetry", "new relic",
    },
    "data_engineering": {"spark", "airflow", "kafka", "dbt", "snowflake", "fivetran"},
    "machine_learning": {
        "pytorch", "tensorflow", "scikit-learn", "pandas", "numpy", "keras", "hugging face",
    },
}

FAMILY_LABELS: dict[str, str] = {
    "containers": "container",
    "cloud_aws": "AWS",
    "cloud_azure": "Azure",
    "cloud_gcp": "GCP",
    "infrastructure_as_code": "infrastructure-as-code",
    "ci_cd": "CI/CD",
    "version_control": "version control",
    "operating_systems": "operating-system",
    "sql_databases": "SQL database",
    "nosql_databases": "NoSQL database",
    "python_web_frameworks": "Python web framework",
    "javascript_frameworks": "JavaScript framework",
    "observability": "observability",
    "data_engineering": "data engineering",
    "machine_learning": "machine learning",
}

LEARNING_BY_FAMILY: dict[str, str] = {
    "version_control": "quick",
    "operating_systems": "quick",
    "sql_databases": "quick",
    "python_web_frameworks": "quick",
    "containers": "practice",
    "cloud_aws": "practice",
    "cloud_azure": "practice",
    "cloud_gcp": "practice",
    "infrastructure_as_code": "practice",
    "ci_cd": "practice",
    "nosql_databases": "practice",
    "javascript_frameworks": "practice",
    "observability": "practice",
    "data_engineering": "practice",
    "machine_learning": "practice",
}

LEARNING_OVERRIDES: dict[str, str] = {
    "git": "quick",
    "github": "quick",
    "gitlab": "quick",
    "bitbucket": "quick",
    "bash": "quick",
    "linux": "quick",
    "sql": "quick",
    "html": "quick",
    "css": "quick",
    "docker": "quick",
    "docker compose": "quick",
    "grafana": "quick",
    "flask": "quick",
    "django": "quick",
    "fastapi": "quick",
    "kubernetes": "practice",
    "terraform": "practice",
    "aws": "practice",
    "azure": "practice",
    "gcp": "practice",
    "jenkins": "practice",
    "prometheus": "practice",
    "kafka": "practice",
    "spark": "practice",
    "airflow": "practice",
    "react": "practice",
    "mongodb": "practice",
    "pytorch": "practice",
    "tensorflow": "practice",
}


def families_for(skill: str) -> set[str]:
    normalised = normalise_skill(skill)
    return {name for name, members in SKILL_FAMILIES.items() if normalised in members}


def learning_category(skill: str) -> str | None:
    """Return "quick" or "practice" for a skill, or None when unmapped."""
    normalised = normalise_skill(skill)
    override = LEARNING_OVERRIDES.get(normalised)
    if override:
        return override
    for name, members in SKILL_FAMILIES.items():
        if normalised in members:
            return LEARNING_BY_FAMILY.get(name)
    return None


def find_related_evidence(skill: str, pool: list[str]) -> tuple[str, str] | None:
    """Find the first pool skill sharing a family with the requirement.

    Returns (evidence, family_key) or None. Pool order decides ties, so the
    result is deterministic for a given resume.
    """
    requirement_families = families_for(skill)
    if not requirement_families:
        return None
    requirement_normalised = normalise_skill(skill)
    for candidate in pool:
        candidate_normalised = normalise_skill(candidate)
        if candidate_normalised == requirement_normalised:
            continue
        shared = families_for(candidate) & requirement_families
        if shared:
            return candidate, sorted(shared)[0]
    return None