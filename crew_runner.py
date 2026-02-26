"""crew_runner.py — Shared crew execution helpers.

Imported by both main.py (sync endpoint) and worker.py (async Celery task).
Kept in a separate module to break the main ↔ worker circular import.
"""

import os
import re

from crewai import Crew, Process
from dotenv import load_dotenv
from pypdf import PdfReader

load_dotenv(override=False)

from agents import financial_analyst, investment_advisor, risk_assessor, verifier
from task import build_tasks


def run_crew(query: str, file_path: str) -> str:
    """Run the 4-agent sequential crew for a single PDF.

    build_tasks() is called every invocation so each crew starts with
    fresh Task instances (no stale output from a previous run).
    """
    verification_task, analysis_task, risk_task, investment_task = build_tasks()
    financial_crew = Crew(
        agents=[verifier, financial_analyst, risk_assessor, investment_advisor],
        tasks=[verification_task, analysis_task, risk_task, investment_task],
        process=Process.sequential,
        verbose=True,
    )
    return financial_crew.kickoff({"query": query, "file_path": file_path})


def _offline_fallback_analysis(file_path: str, query: str) -> dict:
    """Keyword-based PDF excerpt extractor — runs without an LLM.

    Returns up to 20 query-relevant sentences with [Page N] citations.
    Does not infer or invent any information.
    """
    reader = PdfReader(file_path)
    pages_text: list[tuple[int, str]] = []
    for i, page in enumerate(reader.pages):
        text = (page.extract_text() or "").strip()
        if text:
            pages_text.append((i + 1, text))

    if not pages_text:
        return {
            "mode": "offline_fallback",
            "summary": "No extractable text found in the PDF.",
            "evidence_pack": [],
            "notes": ["The LLM-based analysis was skipped."],
        }

    keywords = [
        w.lower()
        for w in re.findall(r"[A-Za-z]{4,}", query or "")
        if w.lower() not in {"this", "that", "with", "from", "into", "your", "have", "will",
                              "what", "when", "where", "which"}
    ]
    keywords = list(dict.fromkeys(keywords))[:12]

    excerpts: list[str] = []
    if keywords:
        for page_num, text in pages_text:
            for chunk in re.split(r"(?<=[.!?])\s+|\n{2,}", text):
                chunk_clean = " ".join(chunk.strip().split())
                if chunk_clean and any(k in chunk_clean.lower() for k in keywords):
                    excerpts.append(f"[Page {page_num}] {chunk_clean}")
                    if len(excerpts) >= 20:
                        break
            if len(excerpts) >= 20:
                break

    if not excerpts:
        for page_num, text in pages_text[:3]:
            for line in text.splitlines():
                line_clean = " ".join(line.strip().split())
                if line_clean:
                    excerpts.append(f"[Page {page_num}] {line_clean}")
                if len(excerpts) >= 15:
                    break
            if len(excerpts) >= 15:
                break

    return {
        "mode": "offline_fallback",
        "summary": "LLM-based analysis was unavailable; returning extracted, query-relevant excerpts only.",
        "evidence_pack": excerpts,
        "notes": [
            "This output is purely extracted evidence; no financial advice.",
            "Set GROQ_API_KEY (free) or OPENAI_API_KEY for full LLM analysis.",
        ],
    }
