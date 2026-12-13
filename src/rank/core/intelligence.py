"""Local, explainable resume retrieval and job-match analysis."""

import json
import re
from typing import Dict, List, Optional, Sequence

from rank.config import get_settings
from rank.core.retrieval import (
    InMemoryVectorStore,
    ResumeChunk,
    chunk_resume_sections,
    tokenize_text,
)


def _contains_skill(text: str, skill: str) -> bool:
    return bool(
        re.search(
            r"(?<!\w){}(?!\w)".format(re.escape(skill.strip())),
            text or "",
            re.IGNORECASE,
        )
    )


def _skill_evidence(
    skills: Sequence[str],
    chunks: Sequence[ResumeChunk],
    detected_resume_skills: Sequence[str],
    max_quote_chars: int,
) -> List[Dict[str, str]]:
    found: List[Dict[str, str]] = []
    seen = set()
    detected = {skill.casefold() for skill in detected_resume_skills}
    for skill in skills:
        normalized = skill.casefold()
        if normalized in seen or normalized not in detected:
            continue
        for chunk in chunks:
            if _contains_skill(chunk.text, skill):
                found.append(
                    {
                        "skill": skill,
                        "section": chunk.section,
                        "quote": chunk.text[:max_quote_chars],
                    }
                )
                seen.add(normalized)
                break
    return found


def _requirement_quote(job_description: str, skill: str, max_chars: int) -> str:
    match = re.search(
        r"(?<!\w){}(?!\w)".format(re.escape(skill.strip())),
        job_description or "",
        re.IGNORECASE,
    )
    if not match:
        return skill[:max_chars]
    start = max(0, job_description.rfind("\n", 0, match.start()) + 1)
    end = job_description.find("\n", match.end())
    if end == -1:
        end = len(job_description)
    return job_description[start:end].strip()[:max_chars]


def analyze_resume_match(
    resume_text: str,
    job_description: str,
    technical_resume_skills: Sequence[str],
    technical_job_skills: Sequence[str],
    soft_resume_skills: Sequence[str],
    soft_job_skills: Sequence[str],
    embedding_model: Optional[object] = None,
    top_k: Optional[int] = None,
) -> Dict[str, object]:
    """Build explainable scores, skill gaps, citations, and personalized next steps."""
    settings = get_settings()
    quote_limit = settings.matching.max_evidence_quote_chars
    chunks = chunk_resume_sections(resume_text)
    if not chunks:
        raise ValueError("No readable resume text was found.")

    store = InMemoryVectorStore()
    try:
        # Embed each bounded passage once, then retrieve the best evidence for this job.
        query_vector = None
        if embedding_model is not None:
            chunk_vectors = embedding_model.encode(
                [chunk.text for chunk in chunks], normalize_embeddings=True
            )
            store.add(chunks, chunk_vectors)
            query_vector = embedding_model.encode(
                [job_description], normalize_embeddings=True
            )[0]
        else:
            store.add(chunks)
        retrieved = store.search(job_description, query_vector, top_k=top_k)
    finally:
        store.close()

    # Match exact detected skills to resume passages so every result can be inspected.
    technical_evidence = _skill_evidence(
        technical_job_skills, chunks, technical_resume_skills, quote_limit
    )
    soft_evidence = _skill_evidence(
        soft_job_skills, chunks, soft_resume_skills, quote_limit
    )
    evidence_by_skill = {
        item["skill"].casefold(): item for item in technical_evidence + soft_evidence
    }
    all_job_skills = []
    seen_skills = set()
    for skill in list(technical_job_skills) + list(soft_job_skills):
        if skill.casefold() not in seen_skills:
            all_job_skills.append(skill)
            seen_skills.add(skill.casefold())
    matched_skills = [
        skill for skill in all_job_skills if skill.casefold() in evidence_by_skill
    ]
    missing_skills = [
        skill for skill in all_job_skills if skill.casefold() not in evidence_by_skill
    ]

    def coverage(required: Sequence[str]) -> Optional[float]:
        unique = list(dict.fromkeys(required))
        if not unique:
            return None
        return sum(skill.casefold() in evidence_by_skill for skill in unique) / len(unique)

    metrics: Dict[str, Optional[float]] = {
        "technical_skills": coverage(technical_job_skills),
        "soft_skills": coverage(soft_job_skills),
    }
    years_pattern = re.compile(
        settings.matching.experience_year_pattern, re.IGNORECASE
    )
    required_years = [
        int(value) for value in years_pattern.findall(job_description or "")
    ]
    resume_years = [int(value) for value in years_pattern.findall(resume_text or "")]
    if required_years:
        metrics["experience"] = min(
            max(resume_years, default=0) / max(max(required_years), 1), 1.0
        )
    else:
        metrics["experience"] = None

    degree_requirements = [
        degree
        for degree in settings.matching.degree_terms
        if _contains_skill(job_description, degree)
    ]
    if degree_requirements:
        degree_matches = sum(
            _contains_skill(resume_text, degree) for degree in degree_requirements
        )
        metrics["education"] = degree_matches / len(degree_requirements)
    else:
        metrics["education"] = None
    if all_job_skills:
        metrics["keyword_match"] = len(matched_skills) / len(all_job_skills)
    else:
        job_terms = set(tokenize_text(job_description))
        resume_terms = set(tokenize_text(resume_text))
        metrics["keyword_match"] = (
            len(job_terms.intersection(resume_terms)) / len(job_terms)
            if job_terms
            else 0.0
        )

    semantic_scores = [
        item["semantic_score"]
        for item in retrieved
        if item["semantic_score"] is not None
    ]
    metrics["semantic"] = (
        min(max((max(semantic_scores) + 1) / 2, 0.0), 1.0)
        if semantic_scores
        else None
    )
    # Exclude absent dimensions and renormalize so active weights always sum to one.
    weights = settings.matching.weights
    active_weights = {
        key: weight for key, weight in weights.items() if metrics[key] is not None
    }
    weight_total = sum(active_weights.values())
    effective_weights = {
        key: weight / weight_total for key, weight in active_weights.items()
    }
    score = sum(
        effective_weights[key] * value
        for key, value in metrics.items()
        if value is not None
    )

    recommendations: List[Dict[str, str]] = []
    for item in technical_evidence + soft_evidence:
        recommendations.append(
            {
                "text": (
                    "Emphasize your existing {} experience with a concrete outcome "
                    "or scope, if you can substantiate it."
                ).format(item["skill"]),
                "source": "{} section".format(item["section"]),
                "quote": item["quote"][:quote_limit],
            }
        )
    for skill in missing_skills:
        recommendations.append(
            {
                "text": (
                    "The resume does not show {}. Do not claim it unless accurate; "
                    "if it is a genuine gap, consider a focused project or course "
                    "before adding it."
                ).format(skill),
                "source": "Job description",
                "quote": _requirement_quote(job_description, skill, quote_limit),
            }
        )

    career_recommendations = []
    existing_skills = matched_skills[:2]
    for skill in missing_skills[: settings.matching.max_career_recommendations]:
        bridge = (
            "Connect it to your demonstrated {} experience".format(
                " and ".join(existing_skills)
            )
            if existing_skills
            else "Build foundational experience with it"
        )
        career_recommendations.append(
            {
                "focus": skill,
                "action": (
                    "Prioritize {}. A small project or structured course can help "
                    "you assess and build this capability."
                ).format(
                    skill
                ),
                "personalization": bridge,
                "source": _requirement_quote(
                    job_description, skill, quote_limit
                ),
            }
        )

    return {
        "score": score,
        "metrics": metrics,
        "weights": effective_weights,
        "chunks": chunks,
        "retrieved": retrieved,
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "skill_evidence": technical_evidence + soft_evidence,
        "recommendations": recommendations,
        "career_recommendations": career_recommendations,
    }


def parse_grounded_recommendations(
    response_text: str, allowed_evidence_ids: Sequence[str]
) -> List[Dict[str, str]]:
    """Reject malformed or uncited AI recommendations rather than showing them as grounded."""
    text = (response_text or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
    payload = json.loads(text)
    allowed = set(allowed_evidence_ids)
    recommendations = []
    max_recommendations = get_settings().providers.max_recommendations
    for item in payload.get("recommendations", []):
        if not isinstance(item, dict):
            continue
        evidence_id = item.get("evidence_id")
        recommendation = item.get("text")
        if (
            evidence_id in allowed
            and isinstance(recommendation, str)
            and recommendation.strip()
        ):
            recommendations.append(
                {"text": recommendation.strip(), "evidence_id": evidence_id}
            )
        if len(recommendations) == max_recommendations:
            break
    return recommendations
