"""Resume keyword extraction and explainable job-match scoring."""

import re
from dataclasses import dataclass
from typing import Dict, List

from rank.config import get_settings
from rank.core.intelligence import analyze_resume_match


@dataclass(frozen=True)
class MatchResult:
    """Keep the score, evidence, and display values together."""

    score_percent: float
    component_scores: Dict[str, float]
    matched_skills: List[str]
    missing_skills: List[str]
    resume_keywords: List[str]
    details: Dict[str, object]


def _find_terms(text, terms):
    """Return display-ready terms found as complete phrases in the input."""
    normalized_text = (text or "").lower()
    found = set()
    for term in terms:
        if re.search(r"(?<!\w){}(?!\w)".format(term), normalized_text):
            display_term = re.sub(r"\\(.)", r"\1", term)
            found.add(" ".join(part.capitalize() for part in display_term.split()))
    return sorted(found)


def extract_resume_keywords(text):
    """Extract known technical skills, soft skills, and experience phrases."""
    settings = get_settings().matching
    lowered_text = (text or "").lower()
    technical = _find_terms(lowered_text, settings.technical_skill_patterns)
    soft = _find_terms(lowered_text, settings.soft_skill_patterns)
    experience = sorted(
        {
            match.group(0)
            for pattern in settings.experience_patterns
            for match in re.finditer(pattern, lowered_text)
        }
    )
    return technical, soft, experience


def calculate_match_score(resume_text, job_description, embedding_model=None):
    """Calculate a deterministic score and preserve evidence for the UI."""
    resume_technical, resume_soft, resume_experience = extract_resume_keywords(
        resume_text
    )
    job_technical, job_soft, _ = extract_resume_keywords(job_description)
    details = analyze_resume_match(
        resume_text=resume_text,
        job_description=job_description,
        technical_resume_skills=resume_technical,
        technical_job_skills=job_technical,
        soft_resume_skills=resume_soft,
        soft_job_skills=job_soft,
        embedding_model=embedding_model,
    )
    component_scores = {
        key: round(value * 100, 1)
        for key, value in details["metrics"].items()
        if value is not None
    }
    return MatchResult(
        score_percent=round(details["score"] * 100, 2),
        component_scores=component_scores,
        matched_skills=details["matched_skills"],
        missing_skills=details["missing_skills"],
        resume_keywords=sorted(
            set(resume_technical + resume_soft + resume_experience)
        ),
        details=details,
    )
