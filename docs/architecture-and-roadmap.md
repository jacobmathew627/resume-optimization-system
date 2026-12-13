# Resume Optimization System: Architecture and Implementation Roadmap

## Audit findings

The application already has useful capabilities: Streamlit workflows, PDF/DOCX
extraction, section-aware chunks, local sentence-transformer embeddings, BM25 and
cosine retrieval with reciprocal-rank fusion, explainable scores, skill-gap
guidance, evidence-backed resume tips, and Gemini analysis and rewriting.

The current tree is a collection of root-level scripts rather than an installable
application package. `app.py` is small, but imports are implicit between flat
modules. Runtime settings, prompts, model options, score weights, skill vocabularies,
chunk limits, parser limits, and section names live in Python source. `pyproject.toml`
and `requirements.txt` duplicate dependencies, and the project metadata still has
placeholder text. The UI also relies on Streamlit's private tab-selection state.

The RAG index is intentionally temporary and process-local. This protects resume
data from disk persistence and suits interactive, small-batch use, but it does not
provide multi-worker sharing, durable indexing, or large-scale throughput. Existing
tests cover core matching and retrieval but not configuration loading, document
exports, provider contracts, or the UI.

## Target architecture

```text
app.py                         Compatibility launcher for Streamlit
src/rank/
  app.py                       Application entry point
  config.py                    Validated settings and environment overrides
  ai/
    service.py                 Provider-neutral generation interface
    providers.py               Gemini and optional local Ollama adapters
    prompts/                   Versioned prompt templates
  core/
    analysis.py                Skill extraction and match result assembly
    intelligence.py            Explainable scoring and grounded advice
    retrieval.py               Section-aware chunking and hybrid search
  documents.py                 PDF/DOCX parsing and export
  ui/
    streamlit_app.py           UI and session orchestration
    styles.css                 Packaged stylesheet
  resources/
    default.toml               Runtime defaults, vocabularies, and business rules
tests/
docs/
  architecture-and-roadmap.md
```

The root launcher remains for the existing `streamlit run app.py` workflow. The
package is installed from the `src` layout so imports work consistently in local
development, tests, and deployment.

## Technology decisions and trade-offs

- Keep Streamlit: it already supplies the complete interactive workflow, and a
  separate web API or frontend would add operational cost without a current need.
- Keep Gemini as the compatibility default and add an optional Ollama adapter for
  local open-weight chat models. Model names, provider URLs, timeouts, and prompts
  are configurable; local generation requires Ollama and a model installed by the
  operator.
- Keep `all-MiniLM-L6-v2` for local embeddings. It is an established, freely
  available sentence-transformer and avoids transmitting resume text to an
  embedding API.
- Keep the ephemeral SQLite/BM25/cosine retriever for the current single-session
  workload. Do not introduce a hosted vector database until measured corpus size,
  concurrency, or persistence requirements justify one.
- Do not fine-tune a model now. The project has no representative, consented, labeled
  resume/job outcome dataset or evaluation set; prompt and retrieval evaluation
  are the lower-risk improvements. Revisit fine-tuning only with measurable
  quality gains and an appropriate privacy/fairness review.
- Keep deterministic scoring separate from generated advice. Scores remain
  explainable heuristics, not hiring decisions or calibrated probabilities.

## Implementation roadmap

1. **Audit — complete.** Recorded the original architecture, dependencies, tests,
   configuration gaps, and scaling boundaries.
2. **Package and configure — complete.** Moved the application into an installable
   `src` package, made `pyproject.toml` authoritative, added validated TOML defaults
   with environment overrides, and moved prompts and runtime rules into resources.
3. **Harden AI and UI — complete.** Added Gemini and optional Ollama providers,
   bounded timeouts and session caches, explicit provider/PDF errors, consent before
   processing, and public Streamlit navigation. Optional fail-closed OIDC sign-in
   can be required with `RANK_AUTH_REQUIRED=true`.
4. **Validate and document — complete.** Added tests for configuration, provider
   contracts, document parsing/exports, retrieval, scoring, and UI startup. Added
   local setup, provider configuration, architecture, trade-offs, and deployment
   guidance to the project documentation.

The implementation establishes a production-oriented foundation; it does not claim
that a public multi-tenant deployment is production-ready without environment-level
security, operations, and privacy controls.

## Deployment boundary

The application supports optional Streamlit OIDC authentication, but operators
must configure and verify the identity provider, secrets, TLS, resource limits,
monitoring, and a privacy/retention policy for their environment. The in-memory
index and Streamlit session state are not shared across workers. Do not expose the
app publicly until these deployment controls have been reviewed and tested.
