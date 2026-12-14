import pytest
from unittest.mock import MagicMock, patch
from pathlib import Path

pytest.importorskip("chromadb")
pytest.importorskip("langchain_chroma")

from app.rag.document_loader import load_documents, _fetch_pdf
from app.rag.chunker import _is_financial, _split_chunks, load_and_chunk
from app.rag.vector_store import is_populated, ingest_documents, similarity_search

# ── document_loader.py tests ──────────────────────────────────────────────────

def test_fetch_pdf_cache_hit(tmp_path):
    # Setup cache directory
    cache_dir = tmp_path
    dummy_file = cache_dir / "test.pdf"
    dummy_file.write_bytes(b"cached data " * 100)
    
    # fetch_pdf should return bytes from file directly
    res = _fetch_pdf("http://example.com/test.pdf", "test.pdf", cache_dir)
    assert res == b"cached data " * 100

def test_fetch_pdf_cache_miss(tmp_path, mock_httpx):
    cache_dir = tmp_path
    res = _fetch_pdf("http://example.com/test.pdf", "test.pdf", cache_dir)
    
    assert res is not None
    assert b"mock pdf data" in res
    assert (cache_dir / "test.pdf").exists()

def test_load_documents(mock_external_deps, mock_httpx, tmp_path, monkeypatch):
    # Overwrite doc_cache_dir to use tmp_path
    from app import config
    settings_mock = config.get_settings()
    settings_mock.doc_cache_dir = str(tmp_path)
    monkeypatch.setattr(config, "get_settings", lambda: settings_mock)
    
    docs = load_documents(quarters=1, sources=["screener"])
    assert len(docs) == 1
    assert docs[0]["name"] == "TCS_Q4FY26_QuarterlyResult.pdf"
    assert docs[0]["source"] == "screener"
    assert b"mock pdf data" in docs[0]["content"]

# ── chunker.py tests ──────────────────────────────────────────────────────────

def test_is_financial():
    assert _is_financial("Total Revenue was 63000 crore") is True
    assert _is_financial("Operating margin expanded") is True
    assert _is_financial("Employee headcount attrition was normal") is False
    assert _is_financial("Management gave positive commentary") is False

def test_split_chunks():
    # Write paragraphs that are longer than MIN_CHUNK_LEN (80 chars) to avoid being discarded
    text = (
        "Paragraph one is very long and has a lot of words so it exceeds the minimum chunk length of eighty characters easily.\n\n"
        "Paragraph two is also very long and has a lot of words to ensure it also exceeds the minimum chunk length of eighty characters easily."
    )
    chunks = _split_chunks(text, chunk_size=150, overlap=10)
    assert len(chunks) == 2
    assert "Paragraph one" in chunks[0]
    assert "Paragraph two" in chunks[1]

def test_load_and_chunk_success():
    documents = [
        {
            "name": "test_doc.pdf",
            "content": b"dummy content",
            "quarter": "Q4 FY26",
            "source": "screener"
        }
    ]
    
    # Mock pdfplumber to return mock page text that is >= 200 characters to bypass OCR fallback
    mock_page = MagicMock()
    mock_page.extract_text.return_value = "TCS revenue was 65000 crore. The operating margin was 25%. " * 5
    mock_page.extract_tables.return_value = []
    
    mock_pdf = MagicMock()
    mock_pdf.pages = [mock_page]
    
    with patch("pdfplumber.open") as mock_open:
        mock_open.return_value.__enter__.return_value = mock_pdf
        chunks = load_and_chunk(documents)
        
        assert len(chunks) > 0
        assert chunks[0]["doc_name"] == "test_doc.pdf"
        assert chunks[0]["quarter"] == "Q4 FY26"
        assert chunks[0]["is_financial"] is True

# ── vector_store.py tests ──────────────────────────────────────────────────────

def test_is_populated(mock_external_deps):
    mock_chroma = mock_external_deps["chroma"]
    mock_chroma._collection.count.return_value = 5
    assert is_populated() is True
    
    mock_chroma._collection.count.return_value = 0
    assert is_populated() is False

def test_ingest_documents(mock_external_deps):
    mock_chroma = mock_external_deps["chroma"]
    mock_chroma._collection.get.return_value = {"ids": []}
    
    chunks = [
        {
            "chunk_id": "hash1",
            "text": "TCS revenue growth was positive",
            "doc_name": "TCS_Result.pdf",
            "quarter": "Q4 FY26",
            "source": "screener",
            "is_financial": True
        }
    ]
    
    new_count = ingest_documents(chunks)
    assert new_count == 1
    mock_chroma.add_texts.assert_called_once()

def test_ingest_documents_duplicates(mock_external_deps):
    mock_chroma = mock_external_deps["chroma"]
    mock_chroma._collection.get.return_value = {"ids": ["hash1"]}
    
    chunks = [
        {
            "chunk_id": "hash1",
            "text": "TCS revenue growth was positive",
            "doc_name": "TCS_Result.pdf",
            "quarter": "Q4 FY26",
            "source": "screener",
            "is_financial": True
        }
    ]
    
    new_count = ingest_documents(chunks)
    # duplicate - should skip
    assert new_count == 0
    mock_chroma.add_texts.assert_not_called()

def test_similarity_search(mock_external_deps):
    results = similarity_search("revenue", k=2, filter_financial=True)
    assert len(results) == 2
    assert "TCS Q4 FY26 Total Revenue" in results[0]["text"]
    assert results[0]["doc_name"] == "TCS_Q4FY26_QuarterlyResult.pdf"
    assert results[0]["quarter"] == "Q4 FY26"
    assert results[0]["source"] == "screener"


def test_load_and_chunk_text_format():
    docs = [
        {
            "name": "TCS_Screener_QuarterlyTable.txt",
            "content": (
                "TCS Consolidated Quarterly Results (Source: screener.in, INR Crore):\n\n"
                "Period | Dec 2025 | Mar 2026\n\n"
                "Sales | 67,087 | 70,698\n\n"
                "Net Profit | 10,720 | 13,784 | EPS | 29.45 | 37.92"
            ).encode("utf-8"),
            "quarter": "Last 2 quarters",
            "source": "screener",
            "format": "text",
        }
    ]
    chunks = load_and_chunk(docs)
    assert len(chunks) >= 1
    assert chunks[0]["is_financial"] is True
    assert "70,698" in chunks[0]["text"]


def test_screener_public_table_fallback(mock_external_deps, tmp_path, monkeypatch):
    from app import config
    from app.rag import document_loader

    settings_mock = config.get_settings()
    settings_mock.doc_cache_dir = str(tmp_path)
    monkeypatch.setattr(config, "get_settings", lambda: settings_mock)

    sample_html = (
        '<html><section id="quarters"><table>'
        '<tr><th></th><th>Dec 2025</th><th>Mar 2026</th></tr>'
        '<tr><td>Sales</td><td>67,087</td><td>70,698</td></tr>'
        '<tr><td>Net Profit</td><td>10,720</td><td>13,784</td></tr>'
        '</table></section></html>'
    )
    mock_client = MagicMock()
    mock_client.__enter__.return_value = mock_client

    def fake_get(url, **kwargs):
        resp = MagicMock()
        if "consolidated" in url:
            resp.status_code = 200
            resp.text = sample_html
        else:
            resp.status_code = 200
            resp.content = b"<html>login wall " + b"x" * 1000 + b"</html>"
        return resp

    mock_client.get.side_effect = fake_get
    monkeypatch.setattr("httpx.Client", lambda *a, **k: mock_client)

    docs = document_loader.load_documents(quarters=2, sources=["screener"])
    assert len(docs) == 1
    assert docs[0]["name"] == "TCS_Screener_QuarterlyTable.txt"
    assert docs[0]["format"] == "text"
    assert b"70,698" in docs[0]["content"]
