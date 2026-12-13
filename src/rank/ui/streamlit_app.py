import hashlib
import html
import json
import os
import re
from pathlib import Path
from typing import Optional

import streamlit as st

from rank.ai.service import (
    analyze_resume,
    build_recommendation_prompt,
    create_ai_model,
    load_embedding_model,
    optimize_resume as generate_optimized_resume,
)
from rank.config import get_settings
from rank.core.analysis import calculate_match_score
from rank.core.intelligence import parse_grounded_recommendations
from rank.documents import (
    create_html_download_link,
    generate_resume_pdf,
    parse_resume,
)


# Initialize settings and result caches once per Streamlit user session.
def initialize_session_state():
    """Set defaults for per-user settings and cached analysis results."""
    settings = get_settings()
    defaults = {
        "api_key": os.environ.get("GEMINI_API_KEY", ""),
        "api_key_input": os.environ.get("GEMINI_API_KEY", ""),
        "api_key_configured": False,
        "llm_provider": settings.providers.default,
        "gemini_model_name": settings.providers.gemini_model,
        "ollama_model_name": settings.providers.ollama_model,
        "ollama_base_url": settings.providers.ollama_base_url,
        "high_match_threshold": settings.matching.high_match_threshold,
        "match_results": {},
        "grounded_recommendations": {},
        "analysis_results": {},
        "optimization_results": {},
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


# Manage the session's Gemini client and process-cached local embedding model.
def initialize_models():
    """Configure the selected AI provider and local embeddings for this session."""
    try:
        settings = get_settings()
        provider = st.session_state.llm_provider
        api_key = st.session_state.api_key
        if provider == "gemini" and not api_key:
            st.error("Enter a Gemini API key before saving these settings.")
            return False

        model_name = (
            st.session_state.gemini_model_name
            if provider == "gemini"
            else st.session_state.ollama_model_name
        )
        with st.spinner("Configuring AI provider..."):
            initialized_model = create_ai_model(
                provider,
                api_key,
                model_name,
                ollama_base_url=st.session_state.ollama_base_url,
            )
        with st.spinner("Loading local embedding model..."):
            load_embedding_model(settings.embedding_model)
        st.session_state.ai_model = initialized_model
        st.session_state.configured_provider = provider
        st.session_state.configured_api_key = api_key if provider == "gemini" else ""
        st.session_state.configured_model_name = model_name
        st.session_state.configured_ollama_base_url = (
            st.session_state.ollama_base_url if provider == "ollama" else ""
        )
        st.session_state.api_key_configured = True
        return True
    except Exception as error:
        st.error("Error initializing the AI provider: {}".format(error))
        st.session_state.api_key_configured = False
        st.session_state.pop("ai_model", None)
        st.session_state.pop("configured_provider", None)
        st.session_state.pop("configured_api_key", None)
        st.session_state.pop("configured_model_name", None)
        st.session_state.pop("configured_ollama_base_url", None)
        return False


def get_models():
    """Return configured AI and embedding models, refreshing stale settings."""
    settings = get_settings()
    provider = st.session_state.llm_provider
    api_key = st.session_state.api_key
    if provider == "gemini" and not api_key:
        return None, None
    if (
        st.session_state.get("configured_provider") != provider
        or st.session_state.get("configured_api_key")
        != (api_key if provider == "gemini" else "")
        or st.session_state.get("configured_model_name")
        != (
            st.session_state.gemini_model_name
            if provider == "gemini"
            else st.session_state.ollama_model_name
        )
        or st.session_state.get("configured_ollama_base_url")
        != (
            st.session_state.ollama_base_url
            if provider == "ollama"
            else ""
        )
        or st.session_state.get("ai_model") is None
    ):
        if not initialize_models():
            return None, None
    return st.session_state.ai_model, load_embedding_model(settings.embedding_model)


def classify_match(score):
    settings = get_settings().matching
    if score > st.session_state.get(
        "high_match_threshold", settings.high_match_threshold
    ):
        return "Highly Matching", "high-match"
    if score > settings.medium_match_threshold:
        return "Medium Matching", "medium-match"
    return "Low Matching", "low-match"


def format_analysis(text):
    """Escape AI output and add safe styles for headings, lists, and paragraphs."""
    if not text:
        return ""

    text = html.escape(text)
    heading_patterns = (
        r"(?m)^#\s+(.*?)$",
        r"(?m)^##\s+(.*?)$",
        r"(?m)^###\s+(.*?)$",
    )
    for pattern in heading_patterns:
        text = re.sub(pattern, r'<div class="section-header">\1</div>', text)
    text = re.sub(
        r"(?m)^[*•-]\s+(.*?)$",
        r'<div class="bullet-point"><span class="bullet"></span>'
        r'<span class="bullet-content">\1</span></div>',
        text,
    )
    text = re.sub(
        r"(?m)^(\s{2,})(.*?)$",
        r'<div style="margin-left: 18px;">\2</div>',
        text,
    )

    paragraphs = text.split("\n\n")
    formatted_paragraphs = []
    for p in paragraphs:
        if not p.strip():
            continue
        if not re.search(r'<div class="section-header"|<div class="bullet-point"', p):
            if len(p.strip()) > 5 and not p.strip().startswith('<div'):
                p = f'<p>{p}</p>'
        formatted_paragraphs.append(p)
    return "".join(formatted_paragraphs)


def load_css():
    """Load the packaged stylesheet once per Streamlit session."""
    if "css_loaded" in st.session_state:
        return

    try:
        css_path = Path(__file__).with_name("styles.css")
        css = css_path.read_text(encoding="utf-8")
        css = re.sub(r"\s+", " ", css)
        css = re.sub(r"/\*.*?\*/", "", css)
        st.markdown("<style>{}</style>".format(css), unsafe_allow_html=True)
        st.session_state.css_loaded = True
    except OSError as error:
        st.warning("Could not load stylesheet: {}".format(error))
        st.session_state.css_loaded = True


def _resume_job_key(resume_text, job_description):
    """Create one stable, non-reversible key for an in-session resume/job pair."""
    content = "{}\0{}".format(resume_text, job_description)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _get_match_result(resume_text, job_description):
    """Reuse a session result or calculate a fresh score and supporting evidence."""
    cache_key = _resume_job_key(resume_text, job_description)
    match_results = st.session_state.match_results
    if cache_key not in match_results:
        _, embedding_model = get_models()
        _store_session_result(
            match_results,
            cache_key,
            calculate_match_score(resume_text, job_description, embedding_model),
        )
    return cache_key, match_results[cache_key]


def _store_session_result(cache, key, value):
    """Bound sensitive, per-session result caches to a configured entry count."""
    cache[key] = value
    maximum_entries = get_settings().app.max_session_cache_entries
    while len(cache) > maximum_entries:
        cache.pop(next(iter(cache)))


def _prepare_resume_result(resume_text, job_description, include_optimization=False):
    """Build the shared match, analysis, and optional rewrite result for one resume."""
    cache_key, match_result = _get_match_result(resume_text, job_description)
    model, _ = get_models()

    analysis_result = st.session_state.analysis_results.get(cache_key)
    if analysis_result is None:
        if model is None:
            st.error("AI model is not initialized. Check the API key in Settings.")
            analysis_result = (
                ["AI analysis is unavailable."],
                ["Configure and save an AI provider in Settings, then try again."],
                "AI analysis is unavailable.",
            )
        else:
            try:
                with st.spinner("Analyzing resume..."):
                    analysis_result = analyze_resume(
                        model, resume_text, job_description, match_result.details
                    )
            except Exception as error:
                st.error("Resume analysis failed: {}".format(error))
                analysis_result = (
                    ["AI analysis failed."],
                    ["Try again after checking the AI provider configuration."],
                    "AI analysis failed.",
                )
        unavailable_results = ("AI analysis is unavailable.", "AI analysis failed.")
        if analysis_result[2] not in unavailable_results:
                    _store_session_result(
                        st.session_state.analysis_results, cache_key, analysis_result
                    )

    optimized_resume = None
    if include_optimization:
        optimized_resume = _get_optimized_resume(
            cache_key, resume_text, job_description, match_result.details
        )

    return {
        "cache_key": cache_key,
        "match": match_result,
        "analysis": analysis_result[2],
        "optimized_resume": optimized_resume,
        "resume_text": resume_text,
    }


def _get_optimized_resume(
    cache_key, resume_text, job_description, details
) -> Optional[str]:
    """Return a cached rewrite or request one from the selected AI provider."""
    cache = st.session_state.optimization_results
    if cache_key in cache:
        return cache[cache_key]

    model, _ = get_models()
    if model is None:
        st.error("AI model is not initialized. Check the API key in Settings.")
        return None
    try:
        with st.spinner("Generating optimized resume..."):
            optimized_resume = generate_optimized_resume(
                model, resume_text, job_description, details
            )
    except Exception as error:
        st.error("Resume optimization failed: {}".format(error))
        return None
    if not optimized_resume.strip():
        st.error("Resume optimization returned an empty result.")
        return None
    _store_session_result(cache, cache_key, optimized_resume)
    return optimized_resume


def _parse_uploaded_resume(uploaded_file):
    """Show a clear upload error and let the rest of a batch continue."""
    try:
        return parse_resume(uploaded_file)
    except ValueError as error:
        st.error(str(error))
    except Exception as error:
        st.error("Unable to read this resume: {}".format(error))
    return None


def _render_match_metrics(match_result):
    """Display the score breakdown and detected keywords consistently."""
    st.markdown(
        '<div class="section-header">Detailed Scores</div>',
        unsafe_allow_html=True,
    )
    scores_html = "<div class='dark-section'>"
    for category, score in match_result.component_scores.items():
        label = category.replace("_", " ").title()
        scores_html += "<p><strong>{}:</strong> {:.0f}%</p>".format(label, score)
    st.markdown(scores_html + "</div>", unsafe_allow_html=True)

    keyword_columns = st.columns(2)
    with keyword_columns[0]:
        if match_result.resume_keywords:
            st.markdown("**Resume keywords**")
            max_keywords = get_settings().matching.max_displayed_keywords
            st.write(", ".join(match_result.resume_keywords[:max_keywords]))
        if match_result.matched_skills:
            st.markdown("**Job keywords found**")
            st.write(", ".join(match_result.matched_skills))
    with keyword_columns[1]:
        st.markdown("**Job keywords without resume evidence**")
        st.write(", ".join(match_result.missing_skills) or "No detected skill gaps.")


def _render_resume_report(result):
    """Render the common score, AI analysis, retrieval, and recommendations."""
    match_result = result["match"]
    classification, badge_class = classify_match(match_result.score_percent)
    st.markdown(
        """
        <div class="resume-card">
            <div class="resume-title">
                {name}
                <span class="score-badge {badge}">Score: {score:.2f}%</span>
            </div>
            <div class="classification">{classification}</div>
        </div>
        """.format(
            name=html.escape(result["file_name"]),
            badge=badge_class,
            score=match_result.score_percent,
            classification=classification,
        ),
        unsafe_allow_html=True,
    )
    _render_match_metrics(match_result)
    st.markdown(
        '<div class="section-header">Detailed Analysis</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="dark-section">{}</div>'.format(
            format_analysis(result["analysis"])
        ),
        unsafe_allow_html=True,
    )
    render_resume_intelligence(match_result.details, result["cache_key"])

    if result.get("optimized_resume") is not None:
        st.markdown(
            '<div class="section-header">Optimized Resume</div>',
            unsafe_allow_html=True,
        )
        st.info("Review AI-generated content and verify every claim before using it.")
        st.markdown(
            '<div class="dark-section">{}</div>'.format(
                html.escape(result["optimized_resume"])
            ),
            unsafe_allow_html=True,
        )


def batch_processing_ui():
    """Upload, analyze, and rank multiple resumes for one role."""
    st.markdown("""
    <div class="batch-header">
        <div class="batch-title">Batch Resume Processing</div>
        <div class="batch-description">Upload resumes to compare and rank against a job description.</div>
    </div>
    """, unsafe_allow_html=True)
    uploaded_files = st.file_uploader(
        "Upload multiple resumes",
        type=get_settings().documents.accepted_extensions,
        accept_multiple_files=True,
    )
    job_description = st.text_area(
        "Paste the job description here", key="batch_job_description", height=200
    )
    if not uploaded_files or not job_description:
        return
    maximum_resumes = get_settings().app.max_batch_resumes
    if len(uploaded_files) > maximum_resumes:
        st.warning(
            "The batch limit is {} resumes; only the first {} will be processed."
            .format(maximum_resumes, maximum_resumes)
        )
        uploaded_files = uploaded_files[:maximum_resumes]
    if not resume_data_consent("batch_data_consent"):
        st.info("Confirm consent to analyze the uploaded resumes.")
        return

    results = []
    progress = st.progress(0)
    with st.spinner("Processing resumes..."):
        for index, uploaded_file in enumerate(uploaded_files):
            progress.progress((index + 1) / len(uploaded_files))
            resume_text = _parse_uploaded_resume(uploaded_file)
            if resume_text is None:
                continue
            result = _prepare_resume_result(
                resume_text, job_description, include_optimization=True
            )
            result["file_name"] = uploaded_file.name
            results.append(result)
    progress.empty()

    if not results:
        st.warning("No readable resumes were available to rank.")
        return

    results.sort(key=lambda result: result["match"].score_percent, reverse=True)
    st.markdown(
        '<div class="section-header">Ranking Summary</div>',
        unsafe_allow_html=True,
    )
    classifications = [
        classify_match(result["match"].score_percent)[0] for result in results
    ]
    summary_columns = st.columns(3)
    for column, label, count in zip(
        summary_columns,
        ("Highly Matching", "Medium Matching", "Low Matching"),
        (
            classifications.count("Highly Matching"),
            classifications.count("Medium Matching"),
            classifications.count("Low Matching"),
        ),
    ):
        with column:
            st.metric(label, count)

    st.markdown(
        '<div class="section-header">Ranked Results</div>',
        unsafe_allow_html=True,
    )
    for rank, result in enumerate(results, start=1):
        match = result["match"]
        classification, _ = classify_match(match.score_percent)
        title = "#{}: {} - {:.2f}% ({})".format(
            rank, result["file_name"], match.score_percent, classification
        )
        with st.expander(title):
            _render_resume_report(result)
def single_resume_optimization_ui():
    """Review one resume, compare it with a role, and download an optional rewrite."""
    st.markdown("""
    <div class="optimization-header">
        <div class="optimization-title">Single Resume Optimization</div>
        <div class="optimization-description">Compare your resume with a job, review evidence-backed optimization tips, and generate an optional tailored rewrite.</div>
    </div>
    """, unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Upload a resume",
        type=get_settings().documents.accepted_extensions,
        key="single_resume",
    )
    job_description = st.text_area(
        "Paste the job description here", key="single_job_description", height=200
    )
    if not uploaded_file or not job_description:
        return
    if not resume_data_consent("single_data_consent"):
        st.info("Confirm consent to analyze the uploaded resume.")
        return

    resume_text = _parse_uploaded_resume(uploaded_file)
    if resume_text is None:
        return
    with st.spinner("Analyzing your resume..."):
        result = _prepare_resume_result(resume_text, job_description)
    result["file_name"] = uploaded_file.name

    if st.button("Generate Optimized Resume"):
        result["optimized_resume"] = _get_optimized_resume(
            result["cache_key"], resume_text, job_description, result["match"].details
        )
    else:
        result["optimized_resume"] = st.session_state.optimization_results.get(
            result["cache_key"]
        )

    st.markdown('<div class="results-container">', unsafe_allow_html=True)
    _render_resume_report(result)
    if result["optimized_resume"] is not None:
        st.markdown(
            '<div class="section-header">Download Optimized Resume</div>',
            unsafe_allow_html=True,
        )
        download_columns = st.columns(3)
        with download_columns[0]:
            st.download_button(
                "Download as TXT",
                data=result["optimized_resume"],
                file_name="{}.txt".format(
                    get_settings().documents.output_basename
                ),
                mime="text/plain",
            )
        with download_columns[1]:
            try:
                pdf_data = generate_resume_pdf(result["optimized_resume"])
            except Exception as error:
                st.error("PDF export failed: {}".format(error))
            else:
                st.download_button(
                    "Download as PDF",
                    data=pdf_data,
                    file_name="{}.pdf".format(
                        get_settings().documents.output_basename
                    ),
                    mime="application/pdf",
                )
        with download_columns[2]:
            st.markdown(
                create_html_download_link(result["optimized_resume"]),
                unsafe_allow_html=True,
            )
    st.markdown("</div>", unsafe_allow_html=True)

def settings_ui():
    """Configure the AI provider, model, credentials, and match threshold."""
    settings = get_settings()
    st.markdown(
        """
        <div class="settings-header">
            <div class="settings-title">Application Settings</div>
            <div class="settings-description">Configure AI and matching preferences</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="section-header">AI Provider</div>',
        unsafe_allow_html=True,
    )
    st.selectbox(
        "AI provider",
        options=settings.providers.enabled,
        format_func=str.title,
        key="llm_provider",
    )

    if st.session_state.llm_provider == "gemini":
        st.text_input(
            "Gemini API key",
            type="password",
            key="api_key_input",
            help="A GEMINI_API_KEY environment value pre-fills this field.",
        )
        model_options = tuple(
            dict.fromkeys(
                settings.providers.gemini_models
                + (settings.providers.gemini_model,)
            )
        )
        st.selectbox("Gemini model", options=model_options, key="gemini_model_name")
        st.caption("Create a key in Google AI Studio. Never commit it to source control.")
    else:
        st.text_input("Ollama model", key="ollama_model_name")
        st.caption(
            "Ollama at {} must be running with the selected model installed."
            .format(settings.providers.ollama_base_url)
        )

    st.markdown(
        '<div class="section-header">Match Settings</div>',
        unsafe_allow_html=True,
    )
    matching = settings.matching
    st.slider(
        "High match threshold (%)",
        min_value=matching.high_threshold_minimum,
        max_value=matching.high_threshold_maximum,
        value=matching.high_match_threshold,
        step=matching.high_threshold_step,
        key="high_match_threshold",
    )

    if st.session_state.api_key_configured:
        st.success("AI provider and local embedding model are ready.")
    if st.button("Save AI settings", key="save_ai_settings"):
        if st.session_state.llm_provider == "gemini":
            st.session_state.api_key = st.session_state.api_key_input.strip()
        if initialize_models():
            st.success("AI provider and local embedding model are ready.")
            st.rerun()


# Ask before sending user-provided text to the configured AI provider.
def resume_data_consent(key):
    """Ask before resume text is sent to the configured AI provider."""
    provider = st.session_state.llm_provider.title()
    return st.checkbox(
        "I consent to sending this resume and job description to the configured "
        "{} provider for AI analysis. Parsed resume text and embeddings are kept "
        "in this app session only.".format(provider),
        key=key,
    )


def render_resume_intelligence(details, cache_key):
    """Show match evidence, grounded advice, and personalized next steps."""
    st.markdown(
        '<div class="section-header">Explainable match</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        "The score uses explicit skill coverage, experience/education requirements when stated, "
        "and semantic evidence when local embeddings are available. "
        "Unstated requirements are not scored."
    )
    weight_summary = ", ".join(
        "{} {:.0f}%".format(name.replace("_", " "), weight * 100)
        for name, weight in details["weights"].items()
    )
    st.caption("Active score weights: {}".format(weight_summary))
    score_columns = st.columns(3)
    visible_metrics = [
        (name.replace("_", " ").title(), value)
        for name, value in details["metrics"].items()
        if value is not None
    ]
    for index, (label, value) in enumerate(visible_metrics):
        with score_columns[index % len(score_columns)]:
            st.metric(label, "{:.0f}%".format(value * 100))

    matched = details["matched_skills"]
    missing = details["missing_skills"]
    skill_columns = st.columns(2)
    with skill_columns[0]:
        st.markdown("**Evidence found in resume**")
        if matched:
            st.write(", ".join(matched))
        else:
            st.write("No listed job skills were found in the resume text.")
    with skill_columns[1]:
        st.markdown("**Job skills without resume evidence**")
        if missing:
            st.write(", ".join(missing))
        else:
            st.write("No detected skill gaps.")

    with st.expander("Retrieved resume evidence"):
        if details["retrieved"]:
            for item in details["retrieved"]:
                st.caption("[{}] {}".format(item["id"], item["section"]))
                st.code(item["text"])
        else:
            st.info("No resume passages matched this job description.")

    st.markdown("**Grounded recommendations**")
    for item in details["recommendations"]:
        st.write("- **{}:** {}".format(item["source"], item["text"]))
        st.caption(item["quote"])

    recommendation_cache = st.session_state.grounded_recommendations
    if cache_key not in recommendation_cache:
        ai_model, _ = get_models()
        if ai_model is not None:
            try:
                response = ai_model.generate_content(
                    build_recommendation_prompt(details)
                )
                allowed_ids = [item["id"] for item in details["retrieved"]]
                _store_session_result(
                    recommendation_cache,
                    cache_key,
                    parse_grounded_recommendations(response.text, allowed_ids),
                )
            except (json.JSONDecodeError, AttributeError, TypeError) as error:
                _store_session_result(recommendation_cache, cache_key, [])
                st.warning(
                    "The AI recommendation agent returned an invalid response: {}. "
                    "Grounded recommendations remain available.".format(error)
                )
            except Exception as error:
                st.error("AI recommendations failed: {}".format(error))
    for item in recommendation_cache.get(cache_key, []):
        st.write(
            "- **AI draft [{}] (verify before use):** {}".format(
                item["evidence_id"], item["text"]
            )
        )

    st.markdown("**Personalized career next steps**")
    if details["career_recommendations"]:
        for item in details["career_recommendations"]:
            st.write(
                "- **{}:** {}. {}".format(
                    item["focus"], item["action"], item["personalization"]
                )
            )
            st.caption("Job requirement: {}".format(item["source"]))
    else:
        st.write("No detected job-skill gaps to prioritize for this role.")


def _require_authenticated_user(settings):
    """Fail closed when an operator enables OIDC but has no signed-in user."""
    if not settings.app.authentication_required:
        return True
    if not st.user.is_logged_in:
        if "auth" not in st.secrets:
            st.error(
                "Authentication is required, but Streamlit OIDC settings are missing."
            )
        else:
            st.button("Sign in", on_click=st.login)
        return False
    st.sidebar.button("Sign out", on_click=st.logout)
    return True


def main_ui():
    """Render the app shell and route users to each supported workflow."""
    settings = get_settings()
    st.set_page_config(page_title=settings.app.title)
    if not _require_authenticated_user(settings):
        st.stop()
    initialize_session_state()
    load_css()

    if not st.session_state.api_key_configured:
        st.info("Open Settings and save an AI provider before analyzing resumes.")

    st.markdown(
        """
        <div class="app-header">
            <div class="app-title">{}</div>
            <div class="app-description">
                Get evidence-based optimization tips, explainable job matches, and AI-assisted resume rewrites.
            </div>
        </div>
        """.format(html.escape(settings.app.title)),
        unsafe_allow_html=True,
    )

    workflow = st.radio(
        "Application section",
        options=(
            "Batch Processing",
            "Single Resume Optimization",
            "Settings",
        ),
        horizontal=True,
        label_visibility="collapsed",
        key="active_workflow",
    )
    if workflow == "Settings":
        settings_ui()
    elif not st.session_state.api_key_configured:
        st.info("Configure and save an AI provider in Settings first.")
    elif workflow == "Batch Processing":
        batch_processing_ui()
    else:
        single_resume_optimization_ui()

    st.markdown(
        '<div class="footer">{} | Powered by AI</div>'.format(
            html.escape(settings.app.title)
        ),
        unsafe_allow_html=True,
    )
