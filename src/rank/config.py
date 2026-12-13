"""Validated runtime settings loaded from TOML with environment overrides."""

from dataclasses import dataclass
from functools import lru_cache
import math
import os
from pathlib import Path
import re
import tomllib
from types import MappingProxyType
from typing import Mapping, Optional, Tuple
from urllib.parse import urlparse


_PACKAGE_ROOT = Path(__file__).resolve().parent
_DEFAULT_CONFIG = _PACKAGE_ROOT / "resources" / "default.toml"
_DEFAULT_PROMPT_DIR = _PACKAGE_ROOT / "ai" / "prompts"


@dataclass(frozen=True)
class AppSettings:
    title: str
    max_batch_resumes: int
    max_session_cache_entries: int
    authentication_required: bool


@dataclass(frozen=True)
class ProviderSettings:
    default: str
    enabled: Tuple[str, ...]
    gemini_model: str
    gemini_models: Tuple[str, ...]
    ollama_model: str
    ollama_base_url: str
    ollama_chat_path: str
    request_timeout_seconds: float
    temperature: float
    max_output_tokens: int
    max_recommendations: int


@dataclass(frozen=True)
class DocumentSettings:
    max_resume_size_bytes: int
    max_pdf_pages: int
    accepted_extensions: Tuple[str, ...]
    pdf_mime_type: str
    docx_mime_type: str
    pdf_page_size: str
    pdf_margin_inches: float
    resume_title: str
    output_basename: str
    general_section: str
    resume_sections: Tuple[str, ...]
    section_aliases: Mapping[str, str]


@dataclass(frozen=True)
class RetrievalSettings:
    chunk_words: int
    overlap_words: int
    top_k: int
    bm25_k1: float
    bm25_b: float
    reciprocal_rank_constant: int
    minimum_token_length: int
    stopwords: frozenset


@dataclass(frozen=True)
class MatchingSettings:
    high_match_threshold: int
    medium_match_threshold: int
    high_threshold_minimum: int
    high_threshold_maximum: int
    high_threshold_step: int
    max_evidence_quote_chars: int
    max_career_recommendations: int
    max_displayed_keywords: int
    degree_terms: Tuple[str, ...]
    experience_year_pattern: str
    experience_patterns: Tuple[str, ...]
    technical_skill_patterns: Tuple[str, ...]
    soft_skill_patterns: Tuple[str, ...]
    weights: Mapping[str, float]


@dataclass(frozen=True)
class Settings:
    app: AppSettings
    providers: ProviderSettings
    embedding_model: str
    documents: DocumentSettings
    retrieval: RetrievalSettings
    matching: MatchingSettings
    prompt_dir: Path


def _positive_number(value, name):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError("{} must be a positive finite number.".format(name))
    return number


def _normalize_section_name(value):
    return re.sub(r"[\s:/-]+", "_", value.strip().casefold())


def _environment_bool(value: str, name: str) -> bool:
    normalized = value.strip().casefold()
    if normalized in ("1", "true", "yes", "on"):
        return True
    if normalized in ("0", "false", "no", "off"):
        return False
    raise ValueError("{} must be a boolean value.".format(name))


def load_settings(
    config_file: Optional[Path] = None,
    environ: Optional[Mapping[str, str]] = None,
) -> Settings:
    """Load defaults and supported overrides, then reject invalid configuration."""
    environment = os.environ if environ is None else environ
    configured_path = config_file or environment.get("RANK_CONFIG_FILE")
    path = Path(configured_path) if configured_path else _DEFAULT_CONFIG
    with path.open("rb") as config_stream:
        raw = tomllib.load(config_stream)

    app = raw["app"]
    provider = raw["providers"]
    documents = raw["documents"]
    retrieval = raw["retrieval"]
    matching = raw["matching"]

    enabled_providers = tuple(provider["enabled"])
    if not enabled_providers or provider["default"] not in enabled_providers:
        raise ValueError("The default AI provider must be present in enabled providers.")
    selected_provider = environment.get(
        "RANK_LLM_PROVIDER", provider["default"]
    ).casefold()
    if selected_provider not in enabled_providers:
        raise ValueError(
            "RANK_LLM_PROVIDER must be one of: {}.".format(
                ", ".join(enabled_providers)
            )
        )

    weights = {key: float(value) for key, value in matching["weights"].items()}
    expected_weight_names = {
        "technical_skills",
        "soft_skills",
        "experience",
        "education",
        "keyword_match",
        "semantic",
    }
    if set(weights) != expected_weight_names:
        raise ValueError("Match weights must define every supported score component.")
    if not weights or any(value <= 0 for value in weights.values()):
        raise ValueError("Every match-score weight must be greater than zero.")
    if not math.isclose(sum(weights.values()), 1.0, abs_tol=1e-8):
        raise ValueError("Match-score weights must sum to 1.0.")

    high_threshold = int(matching["high_match_threshold"])
    medium_threshold = int(matching["medium_match_threshold"])
    if not 0 <= medium_threshold < high_threshold <= 100:
        raise ValueError("Match thresholds must satisfy 0 <= medium < high <= 100.")
    threshold_minimum = int(matching["high_threshold_minimum"])
    threshold_maximum = int(matching["high_threshold_maximum"])
    threshold_step = int(matching["high_threshold_step"])
    if (
        threshold_minimum < 0
        or threshold_maximum > 100
        or threshold_minimum > high_threshold
        or high_threshold > threshold_maximum
        or threshold_step <= 0
    ):
        raise ValueError("High-match threshold control settings are inconsistent.")

    chunk_words = int(retrieval["chunk_words"])
    overlap_words = int(retrieval["overlap_words"])
    top_k = int(retrieval["top_k"])
    if chunk_words <= 0 or overlap_words < 0 or overlap_words >= chunk_words:
        raise ValueError("Retrieval settings require chunk_words > overlap_words >= 0.")
    if top_k <= 0:
        raise ValueError("Retrieval top_k must be greater than zero.")
    if not 0 <= float(retrieval["bm25_b"]) <= 1:
        raise ValueError("bm25_b must be between zero and one.")
    if int(retrieval["reciprocal_rank_constant"]) <= 0:
        raise ValueError("reciprocal_rank_constant must be greater than zero.")
    if int(retrieval["minimum_token_length"]) < 1:
        raise ValueError("minimum_token_length must be greater than zero.")
    if not float(retrieval["bm25_k1"]) > 0:
        raise ValueError("bm25_k1 must be greater than zero.")

    max_batch_resumes = int(app["max_batch_resumes"])
    max_cache_entries = int(app["max_session_cache_entries"])
    max_resume_size = int(documents["max_resume_size_bytes"])
    max_pdf_pages = int(documents["max_pdf_pages"])
    max_output_tokens = int(provider["max_output_tokens"])
    max_recommendations = int(provider["max_recommendations"])
    if min(max_batch_resumes, max_cache_entries, max_resume_size, max_pdf_pages) <= 0:
        raise ValueError("App and document limits must be greater than zero.")
    if min(max_output_tokens, max_recommendations) <= 0:
        raise ValueError("AI response limits must be greater than zero.")
    if documents["pdf_page_size"].casefold() not in ("letter", "legal", "a4", "a3"):
        raise ValueError("Unsupported PDF page size in application configuration.")
    if not documents["accepted_extensions"]:
        raise ValueError("At least one resume extension must be accepted.")
    if min(
        int(matching["max_evidence_quote_chars"]),
        int(matching["max_career_recommendations"]),
        int(matching["max_displayed_keywords"]),
    ) <= 0:
        raise ValueError("Matching display limits must be greater than zero.")

    base_url = environment.get(
        "RANK_OLLAMA_BASE_URL", provider["ollama_base_url"]
    ).rstrip("/")
    parsed_base_url = urlparse(base_url)
    if parsed_base_url.scheme not in ("http", "https") or not parsed_base_url.netloc:
        raise ValueError("RANK_OLLAMA_BASE_URL must use HTTP or HTTPS.")

    section_aliases = {
        _normalize_section_name(key): value
        for key, value in documents["section_aliases"].items()
    }
    prompt_dir = Path(
        environment.get("RANK_PROMPT_DIR", str(_DEFAULT_PROMPT_DIR))
    )
    timeout = _positive_number(
        environment.get(
            "RANK_LLM_TIMEOUT_SECONDS", provider["request_timeout_seconds"]
        ),
        "RANK_LLM_TIMEOUT_SECONDS",
    )
    temperature = float(provider["temperature"])
    if not 0 <= temperature <= 2:
        raise ValueError("AI temperature must be between 0 and 2.")
    authentication_required = _environment_bool(
        environment.get(
            "RANK_AUTH_REQUIRED", str(app["authentication_required"])
        ),
        "RANK_AUTH_REQUIRED",
    )

    return Settings(
        app=AppSettings(
            title=app["title"],
            max_batch_resumes=max_batch_resumes,
            max_session_cache_entries=max_cache_entries,
            authentication_required=authentication_required,
        ),
        providers=ProviderSettings(
            default=selected_provider,
            enabled=enabled_providers,
            gemini_model=environment.get(
                "RANK_GEMINI_MODEL", provider["gemini_model"]
            ),
            gemini_models=tuple(provider["gemini_models"]),
            ollama_model=environment.get(
                "RANK_OLLAMA_MODEL", provider["ollama_model"]
            ),
            ollama_base_url=base_url,
            ollama_chat_path=provider["ollama_chat_path"],
            request_timeout_seconds=timeout,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            max_recommendations=max_recommendations,
        ),
        embedding_model=environment.get(
            "RANK_EMBEDDING_MODEL", raw["embeddings"]["model"]
        ),
        documents=DocumentSettings(
            max_resume_size_bytes=max_resume_size,
            max_pdf_pages=max_pdf_pages,
            accepted_extensions=tuple(documents["accepted_extensions"]),
            pdf_mime_type=documents["pdf_mime_type"],
            docx_mime_type=documents["docx_mime_type"],
            pdf_page_size=documents["pdf_page_size"],
            pdf_margin_inches=_positive_number(
                documents["pdf_margin_inches"], "pdf_margin_inches"
            ),
            resume_title=documents["resume_title"],
            output_basename=documents["output_basename"],
            general_section=documents["general_section"],
            resume_sections=tuple(documents["resume_sections"]),
            section_aliases=MappingProxyType(section_aliases),
        ),
        retrieval=RetrievalSettings(
            chunk_words=chunk_words,
            overlap_words=overlap_words,
            top_k=top_k,
            bm25_k1=_positive_number(retrieval["bm25_k1"], "bm25_k1"),
            bm25_b=float(retrieval["bm25_b"]),
            reciprocal_rank_constant=int(retrieval["reciprocal_rank_constant"]),
            minimum_token_length=int(retrieval["minimum_token_length"]),
            stopwords=frozenset(retrieval["stopwords"]),
        ),
        matching=MatchingSettings(
            high_match_threshold=high_threshold,
            medium_match_threshold=medium_threshold,
            high_threshold_minimum=threshold_minimum,
            high_threshold_maximum=threshold_maximum,
            high_threshold_step=threshold_step,
            max_evidence_quote_chars=int(matching["max_evidence_quote_chars"]),
            max_career_recommendations=int(
                matching["max_career_recommendations"]
            ),
            max_displayed_keywords=int(matching["max_displayed_keywords"]),
            degree_terms=tuple(matching["degree_terms"]),
            experience_year_pattern=matching["experience_year_pattern"],
            experience_patterns=tuple(matching["experience_patterns"]),
            technical_skill_patterns=tuple(matching["technical_skill_patterns"]),
            soft_skill_patterns=tuple(matching["soft_skill_patterns"]),
            weights=MappingProxyType(weights),
        ),
        prompt_dir=prompt_dir,
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cache immutable settings for the lifetime of the application process."""
    return load_settings()
