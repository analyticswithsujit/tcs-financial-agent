"""
app/rag/document_loader.py – Download TCS financial PDFs from real public URLs.

Sources (same as screener.in documents section for TCS):
  1. screener     – Quarterly result PDFs via screener.in
  2. company-ir   – Earnings-call concall transcripts (BSE India) + Fact Sheets (TCS CDN)

These are the same document types visible at:
  https://www.screener.in/company/TCS/consolidated/#documents
"""

import io
import logging
import os
import re
import time
from pathlib import Path
from typing import List

import httpx

from app.config import get_settings

logger = logging.getLogger(__name__)

# ── Real document URLs ─────────────────────────────────────────────────────────

# Quarterly result PDFs – screener.in uses pattern /company/source/quarter/{id}/{month}/{year}/
# TCS company ID on screener.in: 3365
SCREENER_QUARTERLY_PDFS = [
    {
        "name": "TCS_Q4FY26_QuarterlyResult.pdf",
        "url": "https://www.screener.in/company/source/quarter/3365/3/2026/",
        "quarter": "Q4 FY26",
        "source": "screener",
    },
    {
        "name": "TCS_Q3FY26_QuarterlyResult.pdf",
        "url": "https://www.screener.in/company/source/quarter/3365/12/2025/",
        "quarter": "Q3 FY26",
        "source": "screener",
    },
    {
        "name": "TCS_Q2FY26_QuarterlyResult.pdf",
        "url": "https://www.screener.in/company/source/quarter/3365/9/2025/",
        "quarter": "Q2 FY26",
        "source": "screener",
    },
    {
        "name": "TCS_Q1FY26_QuarterlyResult.pdf",
        "url": "https://www.screener.in/company/source/quarter/3365/6/2025/",
        "quarter": "Q1 FY26",
        "source": "screener",
    },
    {
        "name": "TCS_Q4FY25_QuarterlyResult.pdf",
        "url": "https://www.screener.in/company/source/quarter/3365/3/2025/",
        "quarter": "Q4 FY25",
        "source": "screener",
    },
    {
        "name": "TCS_Q3FY25_QuarterlyResult.pdf",
        "url": "https://www.screener.in/company/source/quarter/3365/12/2024/",
        "quarter": "Q3 FY25",
        "source": "screener",
    },
]

# Earnings-call concall transcripts from BSE India
CONCALL_TRANSCRIPTS = [
    {
        "name": "TCS_Q4FY26_ConcallTranscript.pdf",
        "url": "https://www.bseindia.com/stockinfo/AnnPdfOpen.aspx?Pname=07ae2d32-1050-4e80-96ff-eb2d98378d4e.pdf",
        "quarter": "Q4 FY26",
        "source": "company-ir",
    },
    {
        "name": "TCS_Q3FY26_ConcallTranscript.pdf",
        "url": "https://www.bseindia.com/stockinfo/AnnPdfOpen.aspx?Pname=d70edbab-d5b2-47ae-8820-efacc5052d13.pdf",
        "quarter": "Q3 FY26",
        "source": "company-ir",
    },
    {
        "name": "TCS_Q2FY26_ConcallTranscript.pdf",
        "url": "https://www.bseindia.com/stockinfo/AnnPdfOpen.aspx?Pname=56f7fbb9-5cf4-49e1-95ef-62af7ad2a999.pdf",
        "quarter": "Q2 FY26",
        "source": "company-ir",
    },
    {
        "name": "TCS_Q1FY26_ConcallTranscript.pdf",
        "url": "https://www.bseindia.com/stockinfo/AnnPdfOpen.aspx?Pname=9cee0fdb-07a3-4dc6-af7a-40dce51e1348.pdf",
        "quarter": "Q1 FY26",
        "source": "company-ir",
    },
    {
        "name": "TCS_Q4FY25_ConcallTranscript.pdf",
        "url": "https://www.bseindia.com/stockinfo/AnnPdfOpen.aspx?Pname=d3f70d49-123f-40d6-a0a9-b584546c8c63.pdf",
        "quarter": "Q4 FY25",
        "source": "company-ir",
    },
]

# TCS Fact Sheets from TCS CDN
TCS_FACTSHEETS = [
    {
        "name": "TCS_Q4FY26_FactSheet.pdf",
        "url": "https://www.tcs.com/content/dam/tcs/investor-relations/financial-statements/2025-26/q4/Presentations/Q4%202025-26%20Fact%20Sheet.pdf",
        "quarter": "Q4 FY26",
        "source": "company-ir",
    },
    {
        "name": "TCS_Q3FY26_FactSheet.pdf",
        "url": "https://www.tcs.com/content/dam/tcs/investor-relations/financial-statements/2025-26/q3/Presentations/Q3%202025-26%20Fact%20Sheet.pdf",
        "quarter": "Q3 FY26",
        "source": "company-ir",
    },
    {
        "name": "TCS_Q2FY26_FactSheet.pdf",
        "url": "https://www.tcs.com/content/dam/tcs/investor-relations/financial-statements/2025-26/q2/Presentations/Q2%202025-26%20Fact%20Sheet.pdf",
        "quarter": "Q2 FY26",
        "source": "company-ir",
    },
    {
        "name": "TCS_Q1FY26_FactSheet.pdf",
        "url": "https://www.tcs.com/content/dam/tcs/investor-relations/financial-statements/2025-26/q1/Presentations/Q1%202025-26%20Fact%20Sheet.pdf",
        "quarter": "Q1 FY26",
        "source": "company-ir",
    },
    {
        "name": "TCS_Q4FY25_FactSheet.pdf",
        "url": "https://www.tcs.com/content/dam/tcs/investor-relations/financial-statements/2024-25/q4/Presentations/Q4%202024-25%20Fact%20Sheet.pdf",
        "quarter": "Q4 FY25",
        "source": "company-ir",
    },
    {
        "name": "TCS_Q3FY25_FactSheet.pdf",
        "url": "https://www.tcs.com/content/dam/tcs/investor-relations/financial-statements/2024-25/q3/Presentations/Q3%202024-25%20Fact%20Sheet.pdf",
        "quarter": "Q3 FY25",
        "source": "company-ir",
    },
]


# ── Downloader ─────────────────────────────────────────────────────────────────

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "application/pdf,*/*",
}


def _is_valid_pdf(data: bytes) -> bool:
    """Verify downloaded payload begins with the PDF magic header."""
    return data.lstrip().startswith(b"%PDF-")


def _fetch_pdf(url: str, name: str, cache_dir: Path) -> bytes | None:
    """Download a single PDF, using local cache to avoid re-fetching."""
    cached = cache_dir / name
    if cached.exists() and cached.stat().st_size > 1024:
        logger.info("Cache hit: %s", name)
        return cached.read_bytes()

    try:
        logger.info("Downloading %s ...", name)
        with httpx.Client(follow_redirects=True, timeout=30) as client:
            resp = client.get(url, headers=HEADERS)
            resp.raise_for_status()
            data = resp.content
            if len(data) < 512:
                logger.warning("Suspiciously small response for %s (%d bytes) – skipping", name, len(data))
                return None
            if not _is_valid_pdf(data):
                logger.warning("Response for %s is not a valid PDF (missing %%PDF- header) – skipping", name)
                return None
            cached.write_bytes(data)
            time.sleep(0.5)   # polite delay
            return data
    except Exception as exc:
        logger.warning("Failed to download %s: %s", name, exc)
        return None


# ── Public API ────────────────────────────────────────────────────────────────

def get_candidate_documents(quarters: int = 3, sources: List[str] = None) -> List[dict]:
    """Return candidate document metadata dicts for the requested quarters and sources."""
    if sources is None:
        sources = ["screener", "company-ir"]

    candidates = []
    if "screener" in sources:
        candidates.extend(SCREENER_QUARTERLY_PDFS[:quarters])
    if "company-ir" in sources:
        candidates.extend(CONCALL_TRANSCRIPTS[:quarters])
        candidates.extend(TCS_FACTSHEETS[:quarters])
    return candidates


_SCREENER_CONSOLIDATED_URL = "https://www.screener.in/company/TCS/consolidated/"


def _fetch_screener_public_table(quarters: int = 3) -> dict | None:
    """
    Fallback when screener.in quarterly PDF endpoints redirect to /register/:
    parse the public consolidated quarterly P&L table from Screener HTML.
    """
    try:
        with httpx.Client(follow_redirects=True, timeout=20) as client:
            resp = client.get(_SCREENER_CONSOLIDATED_URL, headers={"User-Agent": HEADERS["User-Agent"]})
            resp.raise_for_status()
            html = resp.text
        sec = re.search(r'<section id="quarters".*?</section>', html, re.DOTALL)
        if not sec:
            return None
        rows = re.findall(r"<tr[^>]*>(.*?)</tr>", sec.group(0), re.DOTALL)
        parsed_rows = []
        for row in rows:
            cells = [
                re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", c)).replace("&nbsp;", " ").strip()
                for c in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", row, re.DOTALL)
            ]
            if cells:
                parsed_rows.append(cells)
        if len(parsed_rows) < 2:
            return None
        headers = parsed_rows[0]
        keep_indices = [0] + list(range(max(1, len(headers) - quarters), len(headers)))
        lines = ["TCS Consolidated Quarterly Results (Source: screener.in, INR Crore):"]
        for cells in parsed_rows:
            selected = [cells[i] for i in keep_indices if i < len(cells)]
            lines.append(" | ".join(selected))
        text = "\n\n".join(lines)
        return {
            "name": "TCS_Screener_QuarterlyTable.txt",
            "content": text.encode("utf-8"),
            "quarter": f"Last {quarters} quarters",
            "source": "screener",
            "format": "text",
        }
    except Exception as exc:
        logger.warning("Failed to fetch public Screener quarterly table: %s", exc)
        return None


def load_documents(
    quarters: int = 3,
    sources: List[str] = None,
    only_names: set[str] | None = None,
) -> List[dict]:
    """
    Download TCS financial PDFs and return a list of document dicts:
      { "name": str, "content": bytes, "quarter": str, "source": str }

    Only the most recent `quarters` periods are fetched.
    `sources` filters by source type: "screener" and/or "company-ir".
    """
    cfg = get_settings()
    cache_dir = Path(cfg.doc_cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    candidates = get_candidate_documents(quarters=quarters, sources=sources)
    if only_names is not None:
        candidates = [meta for meta in candidates if meta["name"] in only_names]

    docs = []
    for meta in candidates:
        data = _fetch_pdf(meta["url"], meta["name"], cache_dir)
        if data:
            docs.append(
                {
                    "name": meta["name"],
                    "content": data,
                    "quarter": meta["quarter"],
                    "source": meta["source"],
                }
            )

    if (sources is None or "screener" in sources) and not any(d["source"] == "screener" for d in docs):
        table_doc = _fetch_screener_public_table(quarters=quarters)
        if table_doc:
            docs.append(table_doc)

    logger.info("Loaded %d documents total", len(docs))
    return docs
