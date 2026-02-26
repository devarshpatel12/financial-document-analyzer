# Financial Document Analyzer

A FastAPI + CrewAI service that accepts an uploaded financial PDF and a natural-language query,
runs a 4-agent sequential analysis pipeline, and returns structured investment insights.

---

## Table of Contents

1. [Bugs Found & Fixes](#bugs-found--fixes)
2. [Setup](#setup)
3. [Running the Server](#running-the-server)
4. [API Reference](#api-reference)
5. [Architecture](#architecture)
6. [Configuration Reference](#configuration-reference)
7. [Bonus Features](#bonus-features)
   - [Database Integration](#database-integration)
   - [Queue Worker Model (Celery + Redis)](#queue-worker-model-celery--redis)

---

## Bugs Found & Fixes

### Deterministic Bugs

#### Bug 1 — Wrong `Agent` import path (`agents.py`)

| | |
|---|---|
| **File** | `agents.py` |
| **Original** | `from crewai.agents import Agent` |
| **Fixed** | `from crewai import Agent` |
| **Why** | The sub-module `crewai.agents` does not export `Agent`. The public API lives at the top-level `crewai` package. This caused an `ImportError` on startup. |

---

#### Bug 2 — `llm` used before it was defined (`agents.py`)

| | |
|---|---|
| **File** | `agents.py` |
| **Original** | `llm=llm` passed into every `Agent(...)` constructor, but `llm` was never assigned |
| **Fixed** | Introduced `_build_llm()` that reads `OPENAI_API_KEY` / `GROQ_API_KEY` / `OPENAI_BASE_URL` from env and returns a configured `LLM` object; called once at module level |
| **Why** | `NameError: name 'llm' is not defined` crashed the app before any request was served. |

```python
# Before (broken)
financial_analyst = Agent(..., llm=llm)   # llm undefined — NameError

# After (fixed)
def _build_llm() -> LLM:
    if groq_key := os.getenv("GROQ_API_KEY"):
        return LLM(model="groq/llama-3.3-70b-versatile", api_key=groq_key)
    ...
llm = _build_llm()
financial_analyst = Agent(..., llm=llm)
```

---

#### Bug 3 — `tool=` instead of `tools=` in Agent constructors (`agents.py`)

| | |
|---|---|
| **File** | `agents.py` |
| **Original** | `tool=[pdf_reader_tool]` |
| **Fixed** | `tools=[pdf_reader_tool]` |
| **Why** | CrewAI's `Agent` accepts `tools` (plural). The misspelled keyword argument was silently ignored, so no agent had access to the PDF reader tool. |

---

#### Bug 4 — Non-existent PDF loader import (`tools.py`)

| | |
|---|---|
| **File** | `tools.py` |
| **Original** | `from langchain_community.document_loaders import Pdf` |
| **Fixed** | `from pypdf import PdfReader` with manual page iteration |
| **Why** | `langchain_community.document_loaders.Pdf` does not exist. Replaced with `pypdf.PdfReader` which is already a transitive dependency and gives per-page text with `[Page N]` markers. |

```python
# Before (broken — ImportError)
from langchain_community.document_loaders import Pdf
loader = Pdf(path)
docs = loader.load()

# After (fixed)
from pypdf import PdfReader
reader = PdfReader(path)
for i, page in enumerate(reader.pages):
    text = page.extract_text() or ""
    pages.append(f"[Page {i+1}]\n{text}")
```

---

#### Bug 5 — Pydantic v2 `args_schema` missing type annotation (`tools.py`)

| | |
|---|---|
| **File** | `tools.py` |
| **Original** | `args_schema = _ReadFinancialPdfArgs` (bare assignment) |
| **Fixed** | `args_schema: type[BaseModel] = _ReadFinancialPdfArgs` |
| **Why** | Pydantic v2 (used by CrewAI 0.130) requires class-variable overrides to carry a type annotation. Without it, model construction raised a `PydanticUserError` when the tool was instantiated. |

---

#### Bug 6 — Endpoint function name collided with imported task object (`main.py`)

| | |
|---|---|
| **File** | `main.py` |
| **Original** | `async def analyze_financial_document(...)` — same identifier as the imported CrewAI task |
| **Fixed** | Renamed endpoint function to `analyze_document` |
| **Why** | Python's function definition silently rebinds the name, so `analyze_financial_document` (which the crew used) pointed to the FastAPI route handler instead of a `Task` object, causing a `TypeError` inside CrewAI. |

---

#### Bug 7 — `file_path` never forwarded to crew `kickoff()` (`main.py`)

| | |
|---|---|
| **File** | `main.py` |
| **Original** | `crew.kickoff({"query": query})` |
| **Fixed** | `crew.kickoff({"query": query, "file_path": file_path})` |
| **Why** | All four task descriptions use `{file_path}` as a template variable. Without it, CrewAI substituted an empty string and the PDF reader raised `FileNotFoundError` on every request. |

---

#### Bug 8 — `python-multipart` missing from dependencies (`requirements.txt`)

| | |
|---|---|
| **File** | `requirements.txt` |
| **Original** | Package absent |
| **Fixed** | Added `python-multipart>=0.0.9` |
| **Why** | FastAPI requires `python-multipart` to parse `multipart/form-data` requests (file + form fields). Without it, every `POST /analyze` returned HTTP 422 Unprocessable Entity. |

---

#### Bug 9 — `protobuf` version conflict in dependencies (`requirements.txt`)

| | |
|---|---|
| **File** | `requirements.txt` |
| **Original** | Google Cloud client libraries required `protobuf<5`; CrewAI + OpenTelemetry required `protobuf>=5` |
| **Fixed** | Removed the unused Google Cloud libraries; added `protobuf>=5,<7` |
| **Why** | `pip install -r requirements.txt` failed immediately with a hard dependency resolver conflict. The Google libraries were not referenced anywhere in the codebase. |

---

### Inefficient / Unsafe Prompts

#### Bug 10 — All four task prompts encouraged hallucination (`task.py`)

| Problem | Impact |
|---|---|
| Vague goal with no grounding instruction | Agents invented revenue figures and dates from LLM training data |
| No requirement to read the PDF first | Analysis was disconnected from the actual document |
| Every task independently re-read the PDF | 4× token usage; immediately hit free-tier rate limits |
| No page-citation requirement | Outputs were unverifiable against the source |
| No "do not fabricate" guardrail | Confident hallucinations in financial context |
| No non-advice disclaimer | Legal/compliance risk |

**Fix — Evidence Pack pattern:**

```
Before:
  Each task: "Analyze this financial document and provide insights."
  Each task had tools=[pdf_reader_tool] — all 4 re-read the full PDF.

After:
  - verification task reads the PDF ONCE, produces an "Evidence Pack"
    of labelled excerpts with [Page N] citations.
  - The 3 downstream tasks have context=[verification] so they receive
    the pack via CrewAI's context chain (no re-read).
  - Downstream tasks have tools=[] — ~75% token saving.
  - Every task has explicit "Do not fabricate" rules.
  - Every task requires a non-financial-advice disclaimer in output.
```

---

## Setup

### 1. Create and activate a virtual environment

```sh
python -m venv venv
source venv/bin/activate        # macOS / Linux
# venv\Scripts\activate.bat     # Windows
```

### 2. Install dependencies

```sh
pip install -r requirements.txt
```

Verify no conflicts:

```sh
pip check
# No broken requirements found.
```

Optional — lock exact versions for reproducibility:

```sh
pip freeze --local > requirements.lock
# Restore later: pip install -r requirements.lock
```

### 3. Configure environment

Create a `.env` file in the project root (never commit this file):

```dotenv
# Pick ONE provider:

# Option A — Groq (free tier, recommended)
GROQ_API_KEY=gsk_...
# GROQ_MODEL=groq/llama-3.3-70b-versatile   # default; 12,000 TPM free

# Option B — OpenAI (requires funded plan)
# OPENAI_API_KEY=sk-...
# OPENAI_MODEL=gpt-4o-mini

# Option C — Any OpenAI-compatible endpoint (Ollama, Together, etc.)
# OPENAI_BASE_URL=http://localhost:11434/v1
# OPENAI_MODEL=llama3

# Optional
# SERPER_API_KEY=...      # enables live web search inside agents
# PDF_MAX_CHARS=3000      # chars of PDF text to extract (default 3000 ≈ 750 tokens)
```

Get a **free** Groq API key at <https://console.groq.com> (no credit card required).

---

## Running the Server

```sh
./venv/bin/python -m uvicorn main:app --reload --port 8000
```

Health check:

```sh
curl http://127.0.0.1:8000/
# {"message":"Financial Document Analyzer API is running"}
```

---

## API Reference

### `GET /`

Health check. Returns `200 OK`.

**Response**
```json
{"message": "Financial Document Analyzer API is running"}
```

---

### `POST /analyze`

Upload a financial PDF and ask a natural-language question. Runs a 4-agent CrewAI pipeline and returns structured analysis.

**Request** — `multipart/form-data`

| Field | Type | Required | Default |
|---|---|---|---|
| `file` | PDF file | Yes | — |
| `query` | string | No | `"Analyze this financial document for investment insights"` |

**Example**

```sh
curl -X POST http://127.0.0.1:8000/analyze \
  -F "file=@report.pdf;type=application/pdf" \
  -F "query=Summarize revenue, margins, and key risks"
```

**Success response** — LLM pipeline completed

```json
{
  "status": "success",
  "query": "Summarize revenue, margins, and key risks",
  "analysis": "### Bull Case\n...\n### Bear Case\n...\n### Watch Items\n...\n### Disclaimer\n...",
  "file_processed": "report.pdf"
}
```

**Partial response** — LLM unavailable or rate-limited; returns keyword-extracted PDF excerpts

```json
{
  "status": "partial_success",
  "query": "Summarize revenue, margins, and key risks",
  "analysis": {
    "mode": "offline_fallback",
    "summary": "LLM-based analysis was unavailable; returning extracted, query-relevant excerpts only.",
    "evidence_pack": [
      "[Page 1] Revenue for Q2 was $19.3B...",
      "[Page 2] Free cash flow decreased to $0.1B..."
    ],
    "notes": ["This output is purely extracted evidence; no financial advice."]
  },
  "llm_error": "RateLimitError: ...",
  "file_processed": "report.pdf"
}
```

**Error responses**

| HTTP | Condition |
|---|---|
| `400 Bad Request` | Non-PDF file uploaded |
| `401 Unauthorized` | LLM API key invalid or authentication failed |
| `500 Internal Server Error` | Unexpected server error (`detail` field contains exception message) |

---

## Architecture

```
POST /analyze
      │
      ▼
  FastAPI endpoint
      │  saves PDF to data/ with a UUID filename
      │  deletes file in finally block (no data retained)
      ▼
  run_crew(query, file_path)
      │
      ▼
  CrewAI Sequential Crew
  ┌────────────────────────────────────────────────────────┐
  │  1. verifier           reads PDF once via pdf tool;   │
  │                        emits Evidence Pack with        │
  │                        [Page N] citations              │
  │                                                        │
  │  2. financial_analyst  answers user query from         │
  │                        Evidence Pack (no PDF re-read)  │
  │                                                        │
  │  3. risk_assessor      document-stated risks vs        │
  │                        inferred risks, clearly labelled│
  │                                                        │
  │  4. investment_advisor Bull/Bear/Watch Items with      │
  │                        non-advice disclaimer           │
  └────────────────────────────────────────────────────────┘
      │ on RateLimitError or missing API key
      ▼
  _offline_fallback_analysis()
      keyword-matches query terms in PDF text
      returns up to 20 page-cited excerpt strings
      → {"status": "partial_success", ...}
```

**LLM provider priority** (first matching env var wins):

```
OPENAI_BASE_URL  →  custom OpenAI-compatible endpoint
OPENAI_API_KEY   →  OpenAI
GROQ_API_KEY     →  Groq (default: llama-3.3-70b-versatile, 12K TPM free)
(none set)       →  EnvironmentError at startup
```

---

## Configuration Reference

| Variable | Default | Description |
|---|---|---|
| `GROQ_API_KEY` | — | Groq API key (free tier available at console.groq.com) |
| `GROQ_MODEL` | `groq/llama-3.3-70b-versatile` | Groq model name |
| `OPENAI_API_KEY` | — | OpenAI API key |
| `OPENAI_MODEL` | `gpt-4o-mini` | OpenAI model name |
| `OPENAI_BASE_URL` | — | Custom OpenAI-compatible base URL (Ollama, Together, etc.) |
| `SERPER_API_KEY` | — | Serper web-search key; enables search tool inside agents |
| `PDF_MAX_CHARS` | `3000` | Max characters extracted from PDF (~750 tokens). Raise for paid providers with higher context limits. |
| `DATABASE_URL` | `sqlite:///./analyses.db` | SQLAlchemy database URL. Use `postgresql://...` for production. |
| `REDIS_URL` | `redis://localhost:6379/0` | Redis connection string for Celery queue (async endpoint only). |

---

## Bonus Features

### Database Integration

Every analysis job (sync and async) is persisted to a database via **SQLAlchemy**.

**Files added:** `database.py`

**Schema — `analyses` table:**

| Column | Type | Description |
|---|---|---|
| `id` | Integer PK | Auto-increment row ID |
| `job_id` | String(36) | UUID, unique per request |
| `filename` | String(255) | Original uploaded filename |
| `query` | Text | User's analysis query |
| `status` | String(20) | `queued` → `running` → `success` \| `failed` |
| `result` | Text | LLM analysis output (on success) |
| `error` | Text | Error message (on failure) |
| `created_at` | DateTime | Job creation timestamp |
| `completed_at` | DateTime | Completion timestamp |

**Default:** SQLite (`analyses.db` in the project root) — zero setup required.

**Switch to PostgreSQL:**
```dotenv
DATABASE_URL=postgresql://user:password@localhost:5432/financial_analyzer
```

**Query past results via API:**

```sh
# List all jobs (most recent first)
curl http://127.0.0.1:8000/jobs

# Get a specific job by ID
curl http://127.0.0.1:8000/jobs/<job_id>
```

---

### Queue Worker Model (Celery + Redis)

Long-running LLM pipelines can be offloaded to a background worker using **Celery** with **Redis** as the broker and result backend.

**Files added:** `worker.py`, `docker-compose.yml`

**Architecture:**

```
Client
  │
  │  POST /analyze/async  →  saves PDF, creates DB row (status=queued)
  │                          enqueues Celery task, returns job_id (HTTP 202)
  │
  │  GET /jobs/{job_id}   →  polls DB row for status + result
  ▼

FastAPI Server ──── Redis (broker) ──── Celery Worker
                                              │
                                              │  runs 4-agent CrewAI pipeline
                                              │  updates DB row (running → success|failed)
                                              │  deletes PDF after completion
                                              ▼
                                         analyses.db
```

**Graceful degradation:** `POST /analyze` (sync) continues to work even when Redis is not running. `POST /analyze/async` returns HTTP 503 with a clear error message if the queue is unavailable.

#### Setup (3 steps)

**Step 1 — Start Redis:**
```sh
docker compose up -d redis
```

**Step 2 — Set env var:**
```dotenv
REDIS_URL=redis://localhost:6379/0
```

**Step 3 — Start the Celery worker:**
```sh
./venv/bin/celery -A worker worker --loglevel=info --concurrency=2
```

#### Async workflow example

```sh
# 1. Submit — returns immediately with job_id
curl -X POST http://127.0.0.1:8000/analyze/async \
  -F "file=@report.pdf;type=application/pdf" \
  -F "query=Summarize revenue and risks"

# Response (HTTP 202):
# {
#   "status": "queued",
#   "job_id": "abc-123",
#   "result_url": "/jobs/abc-123",
#   "message": "Poll GET /jobs/abc-123 for status and result."
# }

# 2. Poll until status is "success" or "failed"
curl http://127.0.0.1:8000/jobs/abc-123

# Response when complete:
# {
#   "job_id": "abc-123",
#   "status": "success",
#   "analysis": "### Bull Case\n...",
#   "completed_at": "2026-02-27T10:05:33"
# }
```

#### All endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Health check — shows queue + DB status |
| `POST` | `/analyze` | **Sync** — blocks until pipeline completes |
| `POST` | `/analyze/async` | **Async** — returns `job_id` immediately (HTTP 202) |
| `GET` | `/jobs/{job_id}` | Get status + result for any job |
| `GET` | `/jobs` | List all past jobs (most recent first, paginated) |

