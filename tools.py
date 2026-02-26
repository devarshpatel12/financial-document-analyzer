import os
from typing import Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from pypdf import PdfReader

from crewai.tools.base_tool import BaseTool

load_dotenv()

try:
    from crewai_tools.tools.serper_dev_tool import SerperDevTool
except Exception:  # pragma: no cover
    SerperDevTool = None


def _build_search_tool() -> Optional[object]:
    """Create a web search tool only when configured.

    Serper requires `SERPER_API_KEY`. The rest of the app should still work
    without it.
    """

    if SerperDevTool is None:
        return None

    if not os.getenv("SERPER_API_KEY"):
        return None

    return SerperDevTool()


search_tool = _build_search_tool()


class _ReadFinancialPdfArgs(BaseModel):
    path: str = Field(..., description="Local path to a PDF file")


class FinancialDocumentReaderTool(BaseTool):
    name: str = "read_financial_pdf"
    description: str = (
        "Read a local PDF from `path` and return extracted text. "
        "Use this to ground analysis in the document contents."
    )
    args_schema: type[BaseModel] = _ReadFinancialPdfArgs

    def _run(self, path: str) -> str:
        if not path:
            raise ValueError("path is required")

        if not os.path.exists(path):
            raise FileNotFoundError(f"PDF not found at path: {path}")

        reader = PdfReader(path)
        pages = []

        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            text = text.strip()
            if text:
                pages.append(f"[Page {i + 1}]\n{text}")

        content = "\n\n".join(pages).strip()
        if not content:
            return "No extractable text found in the PDF."
        # Cap at 3,000 chars (~750 tokens) — fits within Groq free-tier 12K TPM.
        # Override with PDF_MAX_CHARS env var for paid providers.
        max_chars = int(os.getenv("PDF_MAX_CHARS", "3000"))
        if len(content) > max_chars:
            content = content[:max_chars] + f"\n\n[...Document truncated at {max_chars} chars. Set PDF_MAX_CHARS for more.]"
        return content


pdf_reader_tool = FinancialDocumentReaderTool()