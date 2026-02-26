"""worker.py — Celery application and task definitions.

Start a worker (requires Redis):
  docker compose up -d redis
  ./venv/bin/celery -A worker worker --loglevel=info --concurrency=2

Environment variables:
  REDIS_URL     Redis connection string  (default: redis://localhost:6379/0)
"""

import os
import sys
from datetime import datetime

# Ensure the project root is on sys.path for forked Celery worker processes
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from celery import Celery
from dotenv import load_dotenv

# Import DB models at module level so forked workers resolve them immediately
from database import Analysis, SessionLocal  # noqa: E402
from crew_runner import _offline_fallback_analysis, run_crew  # noqa: E402

load_dotenv(override=False)

REDIS_URL: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")

celery_app = Celery(
    "financial_analyzer",
    broker=REDIS_URL,
    backend=REDIS_URL,
)

celery_app.conf.update(
    task_track_started=True,
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    # Process one task at a time per worker (LLM calls are slow / rate-limited)
    worker_prefetch_multiplier=1,
    # Acknowledge only after the task completes (prevents data loss on worker crash)
    task_acks_late=True,
)


@celery_app.task(name="analyze_document_task", bind=True, max_retries=2)
def analyze_document_task(
    self,
    *,
    job_id: str,
    query: str,
    file_path: str,
    filename: str,
) -> dict:
    """Run the 4-agent CrewAI pipeline in a background worker.

    Updates the Analysis row in the database as it progresses:
      queued → running → success | failed

    Args:
        job_id:    UUID string that matches an Analysis row in the DB.
        query:     User's natural-language question.
        file_path: Local path to the uploaded PDF (saved by the API server).
        filename:  Original filename (for display only).

    Returns:
        dict with keys: job_id, status, result | error
    """
    db = SessionLocal()
    record = db.query(Analysis).filter(Analysis.job_id == job_id).first()

    try:
        # Mark as running
        if record:
            record.status = "running"
            db.commit()

        llm_available = bool(
            os.getenv("OPENAI_API_KEY")
            or os.getenv("GROQ_API_KEY")
            or os.getenv("OPENAI_BASE_URL")
        )

        if not llm_available:
            result_text = str(_offline_fallback_analysis(file_path=file_path, query=query))
        else:
            result_text = str(run_crew(query=query, file_path=file_path))

        if record:
            record.status = "success"
            record.result = result_text
            record.completed_at = datetime.utcnow()
            db.commit()

        return {"job_id": job_id, "status": "success", "result": result_text}

    except Exception as exc:
        if record:
            record.status = "failed"
            record.error = str(exc)[:2000]
            record.completed_at = datetime.utcnow()
            db.commit()

        # Retry up to max_retries times with exponential back-off
        raise self.retry(exc=exc, countdown=30 * (self.request.retries + 1))

    finally:
        db.close()
        # Clean up the uploaded file after processing
        if os.path.exists(file_path):
            try:
                os.remove(file_path)
            except Exception:
                pass
