"""database.py — SQLAlchemy models and session management.

Default engine: SQLite (analyses.db in the project root).
Override with DATABASE_URL env var for PostgreSQL, MySQL, etc.

  DATABASE_URL=postgresql://user:pass@localhost/financial_analyzer
"""

import os
from datetime import datetime

from dotenv import load_dotenv
from sqlalchemy import Column, DateTime, Integer, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

load_dotenv(override=False)

DATABASE_URL: str = os.getenv("DATABASE_URL", "sqlite:///./analyses.db")

# SQLite needs check_same_thread=False when used with FastAPI (multiple threads)
_connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}

engine = create_engine(DATABASE_URL, connect_args=_connect_args)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


class Base(DeclarativeBase):
    pass


class Analysis(Base):
    """One row per analysis job (sync or async)."""

    __tablename__ = "analyses"

    id = Column(Integer, primary_key=True, autoincrement=True)
    job_id = Column(String(36), unique=True, index=True, nullable=False)
    filename = Column(String(255), nullable=False)
    query = Column(Text, nullable=False)
    # Lifecycle: queued → running → success | failed
    status = Column(String(20), default="queued", nullable=False)
    result = Column(Text, nullable=True)         # populated on success
    error = Column(Text, nullable=True)          # populated on failure
    created_at = Column(DateTime, default=datetime.utcnow)
    completed_at = Column(DateTime, nullable=True)


def init_db() -> None:
    """Create all tables if they do not already exist."""
    Base.metadata.create_all(bind=engine)


def get_db():
    """FastAPI dependency — yields a DB session, closes it after the request."""
    db: Session = SessionLocal()
    try:
        yield db
    finally:
        db.close()
