"""Prompt workflows, embedding loading, and AI-provider selection."""

from dataclasses import replace
from pathlib import Path
import re
from string import Template
from typing import Optional
from urllib.parse import urlparse

import streamlit as st

from rank.ai.providers import GeminiProvider, OllamaProvider
from rank.config import Settings, get_settings


def load_prompt(name: str, settings: Optional[Settings] = None) -> str:
    """Read one packaged or operator-overridden prompt template."""
    if Path(name).name != name:
        raise ValueError("Prompt names must be plain file names.")
    prompt_directory = (settings or get_settings()).prompt_dir
    return (prompt_directory / name).read_text(encoding="utf-8")


@st.cache_resource
def load_embedding_model(model_name: Optional[str] = None):
    """Load shared local model weights once per Streamlit process."""
    from sentence_transformers import SentenceTransformer

    selected_model = model_name or get_settings().embedding_model
    return SentenceTransformer(selected_model)


def create_ai_model(
    provider: str,
    api_key: str = "",
    model_name: Optional[str] = None,
    ollama_base_url: Optional[str] = None,
):
    """Construct the configured provider without making a network request."""
    settings = get_settings()
    system_prompt = load_prompt("system.txt", settings)
    if provider == "gemini":
        selected_model = model_name or settings.providers.gemini_model
        return GeminiProvider(
            api_key, selected_model, settings.providers, system_prompt
        )
    if provider == "ollama":
        selected_model = model_name or settings.providers.ollama_model
        provider_settings = settings.providers
        if ollama_base_url:
            parsed_url = urlparse(ollama_base_url)
            if parsed_url.scheme not in ("http", "https") or not parsed_url.netloc:
                raise ValueError("Ollama base URL must be a valid HTTP or HTTPS URL.")
            provider_settings = replace(
                provider_settings,
                ollama_base_url=ollama_base_url.rstrip("/"),
            )
        return OllamaProvider(selected_model, provider_settings, system_prompt)
    raise ValueError("Unsupported AI provider: {}".format(provider))


def _format_evidence(details) -> str:
    return "\n".join(
        "[{}] {}: {}".format(item["id"], item["section"], item["text"])
        for item in details["retrieved"]
    )


def build_optimization_prompt(resume_text, job_description, details=None) -> str:
    """Render the factual rewrite prompt with optional retrieved evidence."""
    evidence_context = ""
    if details:
        evidence_context = (
            "\nRetrieved resume evidence (for factual grounding only):\n"
            + _format_evidence(details)
        )
    return Template(load_prompt("optimization.txt")).substitute(
        resume_text=resume_text,
        job_description=job_description,
        evidence_context=evidence_context,
    )


def build_analysis_prompt(resume_text, job_description, details=None) -> str:
    """Render the structured analysis prompt with optional retrieved evidence."""
    evidence_context = ""
    if details:
        evidence_context = "\nRetrieved resume evidence:\n" + _format_evidence(details)
    return Template(load_prompt("analysis.txt")).substitute(
        resume_text=resume_text,
        job_description=job_description,
        evidence_context=evidence_context,
    )


def build_recommendation_prompt(details) -> str:
    """Render a recommendation prompt limited to known gaps and retrieved passages."""
    return Template(load_prompt("recommendation.txt")).substitute(
        missing_skills=", ".join(details["missing_skills"]),
        citations=_format_evidence(details),
    )


def format_optimized_resume(text: str) -> str:
    """Normalize generated bullets and configured section headings."""
    settings = get_settings()
    optimized_text = (text or "").replace(" * ", " • ").replace("* ", "• ")
    for heading in settings.documents.resume_sections:
        optimized_text = re.sub(
            r"{}[ \t]*•".format(re.escape(heading)),
            "{}\n•".format(heading),
            optimized_text,
        )
        optimized_text = re.sub(
            r"([^\n]){}".format(re.escape(heading)),
            r"\1\n{}".format(heading),
            optimized_text,
        )
    return optimized_text


def parse_analysis_sections(text: str):
    """Extract reason/recommendation bullets while retaining the complete response."""
    reasons = []
    recommendations = []
    current_section = None

    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        upper_line = line.upper()
        if "RESUME ASSESSMENT:" in upper_line:
            current_section = "assessment"
        elif "DETAILED REASONS:" in upper_line or upper_line == "REASONS:":
            current_section = "reasons"
        elif any(
            header in upper_line
            for header in (
                "ACTIONABLE RECOMMENDATIONS:",
                "SUGGESTIONS:",
                "RECOMMENDATIONS:",
            )
        ):
            current_section = "recommendations"
        elif "TAILORED KEYWORDS" in upper_line:
            current_section = "keywords"
        elif line.startswith("-"):
            if current_section == "reasons":
                reasons.append(line.lstrip("- "))
            elif current_section == "recommendations":
                recommendations.append(line.lstrip("- "))

    return reasons, recommendations, text or ""


def analyze_resume(model, resume_text, job_description, details=None):
    """Run the structured resume-analysis workflow."""
    response = model.generate_content(
        build_analysis_prompt(resume_text, job_description, details)
    )
    return parse_analysis_sections(response.text)


def optimize_resume(model, resume_text, job_description, details=None):
    """Generate and normalize a job-tailored resume rewrite."""
    response = model.generate_content(
        build_optimization_prompt(resume_text, job_description, details)
    )
    return format_optimized_resume(response.text)
