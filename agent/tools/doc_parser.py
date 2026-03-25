"""
Document text extraction for resume and job description uploads.

Supports PDF, DOCX, and plain text files. All other formats are treated
as UTF-8 text with a best-effort decode.
"""

from __future__ import annotations

import io
from pathlib import Path


def extract_text(file_bytes: bytes, filename: str) -> str:
    """
    Extract plain text from an uploaded file.

    Args:
        file_bytes: Raw file content.
        filename:   Original filename (used to detect format by extension).

    Returns:
        Extracted text string (may be empty on failure).
    """
    ext = Path(filename).suffix.lower()

    if ext == ".pdf":
        return _from_pdf(file_bytes)
    if ext in (".docx", ".doc"):
        return _from_docx(file_bytes)
    # Plain text fallback for .txt and anything else.
    return file_bytes.decode("utf-8", errors="replace")


# ---------------------------------------------------------------------------
# Format-specific helpers
# ---------------------------------------------------------------------------

def _from_pdf(data: bytes) -> str:
    try:
        import pypdf  # type: ignore
        reader = pypdf.PdfReader(io.BytesIO(data))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages)
    except ImportError:
        return "[PDF parsing unavailable - install pypdf: pip install pypdf]"
    except Exception as e:
        return f"[PDF parse error: {e}]"


def _from_docx(data: bytes) -> str:
    try:
        import docx  # type: ignore
        doc = docx.Document(io.BytesIO(data))
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    except ImportError:
        return "[DOCX parsing unavailable - install python-docx: pip install python-docx]"
    except Exception as e:
        return f"[DOCX parse error: {e}]"
