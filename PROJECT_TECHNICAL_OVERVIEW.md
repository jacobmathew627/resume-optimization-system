# Resume Optimization System — Technical Overview

Resume Optimization System is a packaged Streamlit application that compares PDF or DOCX resumes with a job description. It supports single-resume review, batch ranking, Gemini cloud generation, and optional local Ollama generation.

## Does the project use RAG?

**Yes.** The application has a small, local retrieval-augmented generation (RAG) pipeline. It retrieves passages from the uploaded resume and supplies them as context to AI prompts. It is not a hosted or persistent vector-database service.

## Processing flow

1. The user uploads a resume and provides a job description.
2. The application extracts text locally from text-based PDFs or DOCX files. Uploads are limited to 10 MB, and PDF processing is capped at 20 pages.
3. It divides the resume into recognized sections, then creates passages using the configured word limit and overlap (defaults: 180 and 30).
4. The local `all-MiniLM-L6-v2` model creates an embedding for each passage and for the job description.
5. An in-memory SQLite database stores passage text, section names, tokens, and embedding vectors for this analysis.
6. Retrieval ranks passages using BM25 lexical relevance and cosine similarity. Reciprocal-rank fusion combines those rankings, and the five highest-ranked passages are selected.
7. It shows retrieved passages with section names and IDs. AI prompts use these passages as supporting context.
8. It calculates a transparent match score, identifies skill gaps, and displays grounded optimization recommendations.
9. With user consent, the selected AI provider can analyze the resume and draft a tailored rewrite. The user can download the rewrite as TXT, PDF, or HTML.

The temporary index is closed after retrieval. It is not saved to disk or shared between analyses.

## AI and intelligence features

- **Local semantic search:** A sentence-transformer generates embeddings locally. The model weights are cached by Streamlit for reuse.
- **Hybrid retrieval:** BM25 finds exact term matches; cosine similarity finds semantically related passages. Reciprocal-rank fusion combines both rankings.
- **Explainable job matching:** A deterministic score combines detected technical-skill coverage, soft-skill coverage, experience, education, keyword overlap, and semantic similarity. Categories that do not apply are omitted, and the remaining weights are normalized.
- **Skills-gap analysis:** The application compares skills detected in the job description with exact evidence in resume text. It shows matched skills and skills without resume evidence.
- **Grounded recommendations:** Deterministic suggestions cite a resume section or job-description excerpt. An optional selected-provider workflow requests JSON containing a resume-passage ID; output with unknown or missing IDs is rejected.
- **AI resume analysis:** The selected provider reviews resume structure, alignment, gaps, and possible improvements. Retrieved resume passages are included as supporting evidence.
- **AI resume optimization:** The selected provider rewrites the resume for the supplied job. Instructions prohibit inventing candidate skills, employers, credentials, dates, or achievements.
- **Personalized career steps:** The application proposes learning or project priorities from detected job-skill gaps and relates them to skills already found in the resume.
- **Batch ranking:** Multiple resumes are scored and ordered against the same job description.

Gemini uses Google's GenAI SDK and Interactions API with `store=False`. Ollama uses its local `/api/chat` endpoint with streaming disabled. Both provider calls have configured timeouts and share the same prompts. Resume content and vectors remain in bounded application-session memory. Gemini's handling of submitted data remains subject to Google's terms.

## How matching works

### Are match weights hardcoded?

No. The current upgraded implementation loads numeric weight defaults from
`src/rank/resources/default.toml`; `src/rank/core/intelligence.py` reads them from
validated settings rather than embedding those numbers in the scoring function.
The current defaults are:

| Component | Weight |
| --- | ---: |
| Technical skills | 35% |
| Soft skills | 15% |
| Experience | 20% |
| Education | 10% |
| Keyword overlap | 10% |
| Semantic similarity | 10% |

The configuration loader (`src/rank/config.py`) checks that all six supported
components have positive weights and that the values sum to 1.0. During scoring,
components that do not apply (for example, experience when the job states no
experience requirement) are omitted, and the remaining weights are normalized
again to total 1.0.

To change the default balance, edit the `[matching.weights]` values in
`src/rank/resources/default.toml`. Operators can instead set `RANK_CONFIG_FILE`
to a custom TOML configuration; it must contain the complete expected settings
structure, including all six weight names. The component names and the scoring
algorithms are still defined in application code, so adding a new score component
requires a code change as well as a configuration update.

Skill vocabularies, education terms, experience patterns, and thresholds are also
configurable. Skill matching still uses exact text evidence, and experience and
education checks use simple patterns. The displayed score is a heuristic for
review, not a hiring decision or a calibrated probability.

## Configuration and model choices

- Packaged TOML defaults define limits, score weights, skill vocabularies, models, and retrieval settings. `RANK_CONFIG_FILE` and `RANK_PROMPT_DIR` can point to operator-managed overrides; existing `RANK_*` variable names remain for compatibility.
- Gemini 4 Neon is the default cloud model; Gemini 4 Carbon is also offered in Settings. Set `GEMINI_API_KEY` in the process environment or enter it in the password field.
- Ollama is an optional open-weight local generation provider. The default local model is Qwen2.5 7B; install it with `ollama pull qwen2.5:7b`. The Ollama URL is operator-controlled through `RANK_OLLAMA_BASE_URL`, not editable per user.
- Sentence Transformers loads the configurable `all-MiniLM-L6-v2` embedding model locally. It is not fine-tuned: no labeled, consented resume/job outcomes currently justify training or demonstrate quality gains.
- Prompt templates are versioned text files in `src/rank/ai/prompts/`. Resume and job text is inserted as data, and the system instruction treats it as untrusted input.

## Boundaries and limitations

- The vector index is ephemeral and uses exact in-process cosine comparisons. It is suitable for small resume batches, not large-scale or multi-user vector search.
- The skill vocabulary and section-heading list are finite. Unrecognized terms or headings can be missed.
- Experience and education extraction uses simple rules and can misinterpret dates, ranges, or phrasing.
- Scanned-image PDF OCR, external job listings, labor-market data, and job recommendations from live market sources are not implemented.
- Citation checks confirm that an AI draft references a retrieved passage; they do not prove that the draft's claims are true. Review all AI output.
- Session caches are bounded, but session data remains in process memory until eviction or session end. Multi-worker deployments do not share indexes or cached results.
- Optional Streamlit OIDC authentication is available with `RANK_AUTH_REQUIRED=true` and deployment-specific secrets. The app checks sign-in only; it does not enforce roles or an account allowlist. Public deployment needs IdP/gateway authorization policy, TLS, resource limits, monitoring, and a reviewed retention policy.

## Main project files

- `app.py` — Compatibility launcher for `streamlit run app.py`.
- `src/rank/app.py` — Packaged application entry point.
- `src/rank/config.py` — Validated settings and environment overrides.
- `src/rank/ai/providers.py` — Gemini and Ollama provider adapters.
- `src/rank/ai/service.py` — Prompt loading, analysis, optimization, and embedding model loading.
- `src/rank/core/analysis.py` — Configurable skill extraction and match-result assembly.
- `src/rank/core/intelligence.py` — Evidence, scoring, gaps, and grounded recommendations.
- `src/rank/core/retrieval.py` — Chunking and in-memory hybrid search.
- `src/rank/documents.py` — PDF/DOCX parsing and TXT/PDF/HTML output.
- `src/rank/ui/streamlit_app.py` — Session and user-interface orchestration.
- `src/rank/resources/default.toml` and `src/rank/ai/prompts/` — Runtime rules and prompts.
- `tests/` — Configuration, providers, document I/O, RAG, scoring, and UI tests.
- `pyproject.toml` and `uv.lock` — Project dependencies and reproducible environment.

Sync the locked environment and run the test suite:

```powershell
uv sync --locked
uv run --locked python -m unittest discover -s tests -v
```
