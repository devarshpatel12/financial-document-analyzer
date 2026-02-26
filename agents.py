import os

from dotenv import load_dotenv
from crewai import Agent, LLM

from tools import pdf_reader_tool, search_tool

load_dotenv()


def _build_llm() -> LLM:
    """Build the LLM used by all agents.

    Provider selection priority (first match wins):
      1. OPENAI_BASE_URL set  → custom OpenAI-compatible endpoint
      2. OPENAI_API_KEY set   → OpenAI (gpt-4o-mini by default)
      3. GROQ_API_KEY set     → Groq free-tier (llama-3.3-70b-versatile, 12K TPM)
      4. None set             → raises at agent startup

    Override model via OPENAI_MODEL (or GROQ_MODEL for Groq).
    """

    base_url  = os.getenv("OPENAI_BASE_URL")
    openai_key = os.getenv("OPENAI_API_KEY")
    groq_key   = os.getenv("GROQ_API_KEY")

    # Custom base URL: honour OPENAI_MODEL + OPENAI_API_KEY
    if base_url:
        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        kwargs: dict = {"model": model, "base_url": base_url}
        if openai_key:
            kwargs["api_key"] = openai_key
        print(f"[LLM] Using custom endpoint: {base_url}  model={model}")
        return LLM(**kwargs)

    # OpenAI direct
    if openai_key:
        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        print(f"[LLM] Using OpenAI  model={model}")
        return LLM(model=model, api_key=openai_key)

    # Groq free-tier fallback
    # llama-3.3-70b-versatile: 12K TPM free tier (vs 6K for llama-3.1-8b-instant)
    # num_retries tells LiteLLM to automatically wait-and-retry on 429s
    if groq_key:
        model = os.getenv("GROQ_MODEL", "groq/llama-3.3-70b-versatile")
        print(f"[LLM] Using Groq (free)  model={model}")
        return LLM(model=model, api_key=groq_key, num_retries=5)

    raise EnvironmentError(
        "No LLM API key found. Set OPENAI_API_KEY (OpenAI) or GROQ_API_KEY (free Groq) in .env"
    )


llm = _build_llm()


_common_tools = [pdf_reader_tool] + ([search_tool] if search_tool else [])


financial_analyst = Agent(
    role="Senior Financial Analyst",
    goal=(
        "Answer the user's question about the provided financial document using only evidence "
        "from the document (and optional web search when configured)."
    ),
    verbose=True,
    memory=False,
    backstory=(
        "You are a careful, detail-oriented analyst. You do not invent numbers. "
        "If the document does not contain an answer, you say what is missing and what to look for."
    ),
    tools=_common_tools,
    llm=llm,
    max_iter=3,
    allow_delegation=False,
)


verifier = Agent(
    role="Document Verifier",
    goal=(
        "Confirm the uploaded file is a financial document and summarize what it appears to be "
        "(e.g., annual report, earnings release, investor presentation)."
    ),
    verbose=True,
    memory=False,
    backstory=(
        "You are strict about evidence and will not claim a document type unless the text supports it."
    ),
    tools=[pdf_reader_tool],
    llm=llm,
    max_iter=2,
    allow_delegation=False,
)


risk_assessor = Agent(
    role="Risk Assessor",
    goal=(
        "Identify risks, uncertainties, and red flags mentioned in the document, and clearly separate them "
        "from your own inferred risks." 
    ),
    verbose=True,
    memory=False,
    backstory=(
        "You focus on risk disclosure language, assumptions, and missing information. You avoid sensationalism."
    ),
    tools=[pdf_reader_tool],
    llm=llm,
    max_iter=2,
    allow_delegation=False,
)


investment_advisor = Agent(
    role="Investment Insights Writer",
    goal=(
        "Provide non-personalized, high-level investment considerations based on the document, clearly labeled as "
        "information and not financial advice." 
    ),
    verbose=True,
    memory=False,
    backstory=(
        "You provide balanced pros/cons and explain assumptions. You do not tell the user to buy/sell specific assets."
    ),
    tools=[pdf_reader_tool],
    llm=llm,
    max_iter=2,
    allow_delegation=False,
)
