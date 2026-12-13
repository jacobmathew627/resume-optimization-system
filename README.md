# Resume Optimization System

Resume Optimization System compares resumes with a job description and helps users
understand how to improve their application. It combines explainable matching with
AI-assisted analysis and optional resume rewrites.

## Contents

- [Features](#features)
- [Prerequisites](#prerequisites)
- [Install and configure](#install-and-configure)
- [Run locally](#run-locally)
- [How to use the app](#how-to-use-the-app)
- [Project structure](#project-structure)
- [How it works](#how-it-works)
- [Configuration](#configuration)
- [Troubleshooting](#troubleshooting)
- [Privacy and limitations](#privacy-and-limitations)
- [Run tests](#run-tests)

## Features

- Compare one resume or rank a batch against a job description.
- Read text from PDF and DOCX resumes. Scanned-image PDFs are not supported.
- Show an explainable match score, matched skills, missing skills, and supporting
  resume passages.
- Provide evidence-based resume tips and personalized next steps for skill gaps.
- Use Gemini for AI analysis and rewrites, or use a local Ollama model.
- Download an optimized resume as TXT, PDF, or HTML.

## Prerequisites

- Git.
- Python 3.13 or later.
- [uv](https://docs.astral.sh/uv/).
- A Gemini API key for Gemini-powered features, or [Ollama](https://ollama.com/)
  installed locally for local text generation.
- An internet connection for dependency installation and the first download of the
  local embedding model.

## Install and configure

Clone the repository and install the locked dependencies:

```shell
git clone https://github.com/jacobmathew627/resume-optimization-system.git
cd resume-optimization-system
uv sync --locked
```

`uv sync --locked` creates the project environment and installs the dependencies
from `pyproject.toml` using `uv.lock`. `requirements.txt` is a small editable-install
pointer for tools that expect a requirements file; `pyproject.toml` is the
dependency source of truth.

### Configure Gemini

Get an API key from [Google AI Studio](https://aistudio.google.com/apikey). Set it
in your terminal before starting the app:

**Windows PowerShell**

```powershell
$env:GEMINI_API_KEY = "your-api-key"
```

**macOS or Linux**

```shell
export GEMINI_API_KEY="your-api-key"
```

The app also lets you enter the key in **Settings**. An environment variable
pre-fills that field. Never commit API keys or `.streamlit/secrets.toml`.

### Optional: configure local Ollama

Install and start Ollama, then download the model configured by default:

```shell
ollama pull qwen2.5:7b
```

In the app, open **Settings**, choose **Ollama**, and save the settings. You can
also make Ollama the default provider for a terminal session:

**Windows PowerShell**

```powershell
$env:RANK_LLM_PROVIDER = "ollama"
```

**macOS or Linux**

```shell
export RANK_LLM_PROVIDER="ollama"
```

Ollama must be running and the selected model must be installed. Local models can
require several gigabytes of memory.

## Run locally

From the project directory, start the app:

```shell
uv run --locked streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser. To use
another port:

```shell
uv run --locked streamlit run app.py --server.port=8502
```

## How to use the app

1. Open **Settings**, choose Gemini or Ollama, configure its model or API key, and
   select **Save AI settings**. The app also loads its local embedding model.
2. Choose **Single Resume Optimization** to work on one resume, or **Batch
   Processing** to compare several resumes with the same job description.
3. Upload a PDF or DOCX resume and paste the job description.
4. Review the consent message and check it to allow the resume and job description
   to be sent to the selected AI provider for analysis.
5. Review the match score, skill evidence, gaps, recommendations, and retrieved
   resume passages. Batch results are ranked by match score.
6. In the single-resume workflow, select **Generate Optimized Resume** if you want
    an AI rewrite. Batch processing generates a rewrite for each ranked resume.
    Review the result; the single-resume workflow also offers TXT, PDF, and HTML
    downloads.

Review all AI-generated content before using it. The app's prompts ask the model
not to invent qualifications or achievements.

## Project structure

```text
app.py                         Streamlit launcher
src/rank/
  app.py                       Packaged application entry point
  config.py                    Validated settings and environment overrides
  documents.py                 PDF/DOCX parsing and resume exports
  ai/
    providers.py               Gemini and Ollama adapters
    service.py                 AI workflows, embeddings, and prompt loading
    prompts/                   Instructions for analysis, advice, and rewrites
  core/
    analysis.py                Skill extraction and match-score assembly
    intelligence.py            Evidence, scoring, and career guidance
    retrieval.py               Section-aware chunking and hybrid search
  resources/default.toml       Runtime defaults and matching rules
  ui/streamlit_app.py          Streamlit screens and user workflows
tests/                         Unit and app tests
docs/                          Architecture notes and roadmap
pyproject.toml                 Package metadata and dependencies
uv.lock                        Locked dependency versions
```

## How it works

1. The Streamlit UI accepts a resume and job description after the user consents.
2. `documents.py` extracts text from the PDF or DOCX file. The core analysis code
   detects configured skills and divides resume text into overlapping chunks that
   retain section names.
3. The app creates embeddings locally with the configured sentence-transformer
   model. It searches resume passages using both BM25 keyword matching and cosine
   similarity, then combines their rankings. The SQLite vector index exists only
   in memory for the current analysis.
4. Deterministic scoring uses skill coverage and, when stated in the job
   description, experience and education requirements. It shows the evidence and
   skill gaps behind the result; it is not an LLM-generated hiring score.
5. The AI service sends prompts to Gemini or the selected Ollama model. Retrieved
   passages can ground analysis, recommendations, and resume rewrites. AI
   recommendations are displayed only when they cite retrieved evidence.
6. The UI presents the results and generates downloadable formats when requested.

See [docs/architecture-and-roadmap.md](docs/architecture-and-roadmap.md) and
[PROJECT_TECHNICAL_OVERVIEW.md](PROJECT_TECHNICAL_OVERVIEW.md) for additional
technical details and design trade-offs.

## Configuration

Defaults, document limits, skill vocabularies, scoring weights, and retrieval
settings are in `src/rank/resources/default.toml`. Prompt files are in
`src/rank/ai/prompts/`. Environment variables can override selected values:

| Variable | Purpose |
| --- | --- |
| `GEMINI_API_KEY` | Gemini credential; also pre-fills the key in Settings |
| `RANK_LLM_PROVIDER` | Default provider: `gemini` or `ollama` |
| `RANK_GEMINI_MODEL` | Override the configured Gemini model |
| `RANK_OLLAMA_MODEL` | Override the configured Ollama model |
| `RANK_OLLAMA_BASE_URL` | Ollama server URL; defaults to `http://localhost:11434` |
| `RANK_EMBEDDING_MODEL` | Override the local sentence-transformer model |
| `RANK_LLM_TIMEOUT_SECONDS` | AI provider request timeout |
| `RANK_CONFIG_FILE` | Use a custom TOML settings file |
| `RANK_PROMPT_DIR` | Use a custom directory of prompt files |
| `RANK_AUTH_REQUIRED` | Require Streamlit OIDC sign-in when set to `true` |

OIDC requires identity-provider settings in Streamlit secrets. Authentication is
disabled by default; enabling it does not add roles or an account allowlist.

## Troubleshooting

- **`uv` is not recognized:** Install uv using its
  [official instructions](https://docs.astral.sh/uv/getting-started/installation/),
  open a new terminal, and retry.
- **Python version error:** Install Python 3.13 or later, then run `uv sync --locked`
  again. You can install a managed Python with `uv python install 3.13`.
- **Gemini says the API key is missing or invalid:** Set `GEMINI_API_KEY`, or enter
  the key in **Settings** and select **Save AI settings**. Check that the key is
  active and that your provider access is configured.
- **The first analysis is slow:** The app may be downloading its local embedding
  model. Keep an internet connection and allow the download to finish; later runs
  can use the local cache.
- **Ollama cannot be reached:** Start Ollama, confirm the selected model is
  installed with `ollama list`, and check `RANK_OLLAMA_BASE_URL` if the server is
  not using its default address.
- **A PDF produces no text:** The current parser supports text-based PDFs, not
  scanned images. Use a text-based PDF or DOCX file.
- **Port 8501 is already in use:** Start the app on another port, for example with
  `uv run --locked streamlit run app.py --server.port=8502`.

## Privacy and limitations

Resume and job-description text is sent to the selected AI provider only after
consent. Embeddings and the SQLite retrieval index are created locally and kept in
memory; the app does not persist resume data to a database. Gemini use is subject
to Google's terms and settings. Ollama keeps text generation on the configured
local server.

The built-in skill vocabulary may miss uncommon or differently worded skills.
The score is an explainable comparison aid, not a hiring decision. The app does
not perform OCR or use live job-market data. Its in-memory index is session-local
and is not shared between multiple application workers; review the deployment
security and privacy requirements before exposing it publicly.

## Run tests

```shell
uv run --locked python -m unittest discover -s tests -v
```
