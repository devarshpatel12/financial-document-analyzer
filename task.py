"""task.py — CrewAI task definitions.

Tasks are created via build_tasks() rather than as module-level singletons.

Why: CrewAI attaches the `.output` attribute to each Task object after
kickoff(). Reusing the same Task instance across requests causes the previous
run's output to bleed into the next crew's context chain, producing incorrect
or stale analysis. build_tasks() returns fresh instances every time.
"""

from crewai import Task

from agents import financial_analyst, investment_advisor, risk_assessor, verifier
from tools import pdf_reader_tool, search_tool

_analysis_tools = [search_tool] if search_tool else []


def build_tasks():
    """Return four fresh Task instances for a single crew run.

    Call this inside run_crew() or the Celery task — never cache the result.
    """

    verification = Task(
        description=(
            "You are given a user query: {query}\n"
            "You are given a local PDF path: {file_path}\n\n"
            "Goal: Build an 'Evidence Pack' that other tasks will reuse as context (avoid re-reading the PDF).\n\n"
            "Steps:\n"
            "1) Use the PDF reader tool with path={file_path} to extract text.\n"
            "2) Determine whether the document appears to be financial in nature.\n"
            "3) Identify document type (earnings release, annual report, investor update, etc.) if supported by the text.\n"
            "4) Create a compact Evidence Pack with the most relevant excerpts for answering the query.\n\n"
            "Rules:\n"
            "- Do not fabricate. If you cannot tell, say so.\n"
            "- Include page markers like [Page 3] for every excerpt.\n"
            "- Keep excerpts short and focused (aim for ~10-20 excerpts)."
        ),
        expected_output=(
            "Markdown with sections: IsFinancialDocument (yes/no/unclear), LikelyType, Evidence Pack (excerpts), Notes"
        ),
        agent=verifier,
        tools=[pdf_reader_tool],
        async_execution=False,
    )

    analyze_financial_document = Task(
        description=(
            "You are given a user query: {query}\n"
            "You are given a local PDF path: {file_path}\n\n"
            "Context: You will receive an Evidence Pack from a previous task; use it as your primary source.\n\n"
            "Steps:\n"
            "1) Answer the user query using ONLY evidence from the provided Evidence Pack context.\n"
            "3) Quote short snippets with page markers like [Page 3] when relevant.\n"
            "4) If the document lacks required information, state what's missing.\n\n"
            "Rules:\n"
            "- Do not invent numbers, dates, or claims.\n"
            "- Keep the response concise and structured.\n"
            "- This is informational analysis, not financial advice."
        ),
        expected_output=(
            "Markdown with sections: Summary, Key Findings, Supporting Evidence, Open Questions, Disclaimer"
        ),
        agent=financial_analyst,
        context=[verification],
        tools=_analysis_tools,
        async_execution=False,
    )

    risk_assessment = Task(
        description=(
            "You are given a user query: {query}\n"
            "You are given a local PDF path: {file_path}\n\n"
            "Using the Evidence Pack context, list risks/uncertainties explicitly mentioned in the document.\n"
            "Separate 'Document-stated risks' vs 'Inferred risks (clearly labeled)'.\n"
            "Do not be sensational; keep it grounded."
        ),
        expected_output="Markdown with: Document-stated Risks, Inferred Risks, Missing Disclosures",
        agent=risk_assessor,
        context=[verification],
        tools=[],
        async_execution=False,
    )

    investment_considerations = Task(
        description=(
            "You are given a user query: {query}\n"
            "You are given a local PDF path: {file_path}\n\n"
            "Based on the Evidence Pack context, provide high-level investment considerations.\n"
            "Do not tell the user to buy/sell specific securities.\n"
            "Focus on factors a reader should consider and what to validate."
        ),
        expected_output="Markdown with: Bull Case, Bear Case, Watch Items, Disclaimer",
        agent=investment_advisor,
        context=[verification],
        tools=[],
        async_execution=False,
    )

    return verification, analyze_financial_document, risk_assessment, investment_considerations
