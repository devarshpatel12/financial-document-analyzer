"""main.py — FastAPI application.

Endpoints:
  GET  /                   Health check (shows queue + DB status)
  POST /analyze            Synchronous analysis (waits for pipeline to finish)
  POST /analyze/async      Async analysis — returns job_id immediately (HTTP 202)
  GET  /jobs/{job_id}      Poll status / retrieve result for any job
  GET  /jobs               List all past jobs (most recent first)
"""

import os
import uuid
from contextlib import asynccontextmanager
from datetime import datetime

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from sqlalchemy.orm import Session

try:
    from litellm import AuthenticationError as LiteLLMAuthenticationError
    from litellm import RateLimitError as LiteLLMRateLimitError
except Exception:  # pragma: no cover
    LiteLLMAuthenticationError = None
    LiteLLMRateLimitError = None


def _load_environment() -> None:
    load_dotenv(override=False)


_load_environment()

from crew_runner import _offline_fallback_analysis, run_crew
from database import Analysis, get_db, init_db

# ── Celery / Redis (optional) ─────────────────────────────────────────────────
# If redis / celery are not installed or REDIS_URL is not reachable, the async
# endpoint returns 503 and the rest of the app continues to work normally.
_CELERY_AVAILABLE: bool = False
_celery_import_error: str = ""
try:
    from worker import analyze_document_task  # noqa: F401
    _CELERY_AVAILABLE = True
except Exception as _e:
    _celery_import_error = str(_e)

# ── App ───────────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Create DB tables on first run, then yield to serve requests."""
    init_db()
    yield

app = FastAPI(
    title="Financial Document Analyzer",
    description="4-agent CrewAI pipeline for financial PDF analysis with async queue support.",
    version="2.0.0",
    lifespan=lifespan,
)


# ── Helpers ───────────────────────────────────────────────────────────────────




# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/")
async def root():
    """Health check — reports queue and database status."""
    db_url = os.getenv("DATABASE_URL", "sqlite:///./analyses.db")
    return {
        "message": "Financial Document Analyzer API is running",
        "queue": "enabled" if _CELERY_AVAILABLE else "disabled (set REDIS_URL and start Celery worker)",
        "database": db_url.split("://")[0],
    }


@app.post("/analyze")
async def analyze_document(
    file: UploadFile = File(...),
    query: str = Form(default="Analyze this financial document for investment insights"),
    db: Session = Depends(get_db),
):
    """Synchronous analysis — blocks until the full 4-agent pipeline completes.

    Also persists the result to the database with a unique job_id.
    """
    file_id = str(uuid.uuid4())
    job_id = str(uuid.uuid4())
    file_path = f"data/financial_document_{file_id}.pdf"
    record: Analysis | None = None

    try:
        os.makedirs("data", exist_ok=True)

        if file.content_type not in ("application/pdf", "application/x-pdf"):
            raise HTTPException(status_code=400, detail="Only PDF uploads are supported")

        with open(file_path, "wb") as f:
            f.write(await file.read())

        if not query:
            query = "Analyze this financial document for investment insights"

        record = Analysis(
            job_id=job_id,
            filename=file.filename or "unknown.pdf",
            query=query.strip(),
            status="running",
        )
        db.add(record)
        db.commit()

        llm_available = bool(
            os.getenv("OPENAI_API_KEY") or os.getenv("GROQ_API_KEY") or os.getenv("OPENAI_BASE_URL")
        )
        if not llm_available:
            fallback = _offline_fallback_analysis(file_path=file_path, query=query.strip())
            record.status = "success"
            record.result = str(fallback)
            record.completed_at = datetime.utcnow()
            db.commit()
            return {
                "status": "partial_success",
                "job_id": job_id,
                "query": query,
                "analysis": fallback,
                "file_processed": file.filename,
            }

        response = run_crew(query=query.strip(), file_path=file_path)

        record.status = "success"
        record.result = str(response)
        record.completed_at = datetime.utcnow()
        db.commit()

        return {
            "status": "success",
            "job_id": job_id,
            "query": query,
            "analysis": str(response),
            "file_processed": file.filename,
        }

    except Exception as e:
        import traceback
        print(f"[analyze] exception: {type(e).__name__}: {e}")
        traceback.print_exc()

        if record:
            record.status = "failed"
            record.error = str(e)[:2000]
            record.completed_at = datetime.utcnow()
            db.commit()

        if LiteLLMRateLimitError is not None and isinstance(e, LiteLLMRateLimitError):
            fallback = _offline_fallback_analysis(file_path=file_path, query=(query or "").strip())
            return {
                "status": "partial_success",
                "job_id": job_id,
                "query": query,
                "analysis": fallback,
                "llm_error": f"{type(e).__name__}: {str(e)[:300]}",
                "file_processed": file.filename,
            }

        if LiteLLMAuthenticationError is not None and isinstance(e, LiteLLMAuthenticationError):
            raise HTTPException(
                status_code=401,
                detail="LLM authentication failed. Verify OPENAI_API_KEY (or OPENAI_BASE_URL) is valid.",
            )

        raise HTTPException(
            status_code=500,
            detail=f"Error processing financial document: {type(e).__name__}: {str(e)}",
        )

    finally:
        if os.path.exists(file_path):
            try:
                os.remove(file_path)
            except Exception:
                pass


@app.post("/analyze/async", status_code=202)
async def analyze_document_async(
    file: UploadFile = File(...),
    query: str = Form(default="Analyze this financial document for investment insights"),
    db: Session = Depends(get_db),
):
    """Async analysis — returns a job_id immediately (HTTP 202).

    The 4-agent pipeline runs in a Celery worker.
    Poll GET /jobs/{job_id} for status and result.

    Requirements:
      1. Redis running:  docker compose up -d redis
      2. Worker running: ./venv/bin/celery -A worker worker --loglevel=info --concurrency=2
      3. .env:           REDIS_URL=redis://localhost:6379/0
    """
    if not _CELERY_AVAILABLE:
        raise HTTPException(
            status_code=503,
            detail=(
                "Queue worker not available. "
                f"Details: {_celery_import_error or 'celery/redis not installed'}. "
                "Start Redis and a Celery worker, then set REDIS_URL in .env. "
                "Use POST /analyze for synchronous analysis in the meantime."
            ),
        )

    if file.content_type not in ("application/pdf", "application/x-pdf"):
        raise HTTPException(status_code=400, detail="Only PDF uploads are supported")

    if not query:
        query = "Analyze this financial document for investment insights"

    os.makedirs("data", exist_ok=True)
    file_id = str(uuid.uuid4())
    file_path = f"data/financial_document_{file_id}.pdf"
    with open(file_path, "wb") as f:
        f.write(await file.read())

    job_id = str(uuid.uuid4())
    record = Analysis(
        job_id=job_id,
        filename=file.filename or "unknown.pdf",
        query=query.strip(),
        status="queued",
    )
    db.add(record)
    db.commit()

    try:
        from worker import analyze_document_task
        analyze_document_task.delay(
            job_id=job_id,
            query=query.strip(),
            file_path=file_path,
            filename=file.filename or "unknown.pdf",
        )
    except Exception as e:
        record.status = "failed"
        record.error = f"Failed to queue: {e}"
        db.commit()
        if os.path.exists(file_path):
            os.remove(file_path)
        raise HTTPException(
            status_code=503,
            detail=f"Failed to queue task: {e}. Is Redis running? Use POST /analyze instead.",
        )

    return {
        "status": "queued",
        "job_id": job_id,
        "query": query,
        "file_processed": file.filename,
        "result_url": f"/jobs/{job_id}",
        "message": f"Poll GET /jobs/{job_id} for status and result.",
    }


@app.get("/jobs/{job_id}")
async def get_job(job_id: str, db: Session = Depends(get_db)):
    """Get the status and result of any analysis job (sync or async)."""
    record = db.query(Analysis).filter(Analysis.job_id == job_id).first()
    if not record:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")

    response: dict = {
        "job_id": record.job_id,
        "filename": record.filename,
        "query": record.query,
        "status": record.status,
        "created_at": record.created_at.isoformat() if record.created_at else None,
        "completed_at": record.completed_at.isoformat() if record.completed_at else None,
    }
    if record.status == "success":
        response["analysis"] = record.result
    elif record.status == "failed":
        response["error"] = record.error
    return response


@app.get("/jobs")
async def list_jobs(
    db: Session = Depends(get_db),
    limit: int = 20,
    offset: int = 0,
):
    """List all past analysis jobs, most recent first."""
    total = db.query(Analysis).count()
    records = (
        db.query(Analysis)
        .order_by(Analysis.created_at.desc())
        .offset(offset)
        .limit(min(limit, 100))
        .all()
    )
    return {
        "total": total,
        "limit": limit,
        "offset": offset,
        "jobs": [
            {
                "job_id": r.job_id,
                "filename": r.filename,
                "query": r.query[:120] + "…" if len(r.query) > 120 else r.query,
                "status": r.status,
                "created_at": r.created_at.isoformat() if r.created_at else None,
                "completed_at": r.completed_at.isoformat() if r.completed_at else None,
            }
            for r in records
        ],
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
