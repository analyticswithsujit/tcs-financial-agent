"""Offline unit tests for TCS Financial Forecasting Agent (no network/API required)."""

from __future__ import annotations

import asyncio
import json
import sys
import types
from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from app.schemas.forecast import ForecastOutput, ForecastRequest


def _install_stub_rag_modules() -> None:
    """Stub heavy optional imports so unit tests run offline even on a fresh CI runner."""
    for mod_name in (
        "chromadb",
        "chromadb.config",
        "langchain_chroma",
        "langchain_google_genai",
        "yfinance",
        "aiomysql",
        "pymysql",
        "app.db",
        "app.db.mysql_client",
        "app.tools",
        "app.tools.financial_extractor_tool",
        "app.tools.qualitative_analysis_tool",
        "app.tools.market_data_tool",
        "app.utils.llm_factory",
    ):
        if mod_name not in sys.modules:
            m = types.ModuleType(mod_name)
            m.__path__ = []
            sys.modules[mod_name] = m

    sys.modules["chromadb"].PersistentClient = MagicMock()
    sys.modules["chromadb.config"].Settings = MagicMock()
    sys.modules["langchain_chroma"].Chroma = MagicMock()
    sys.modules["langchain_google_genai"].GoogleGenerativeAIEmbeddings = MagicMock()
    sys.modules["langchain_google_genai"].ChatGoogleGenerativeAI = MagicMock()
    sys.modules["app.db.mysql_client"].get_mysql_client = MagicMock()
    sys.modules["app.tools.financial_extractor_tool"].financial_data_extractor = MagicMock()
    sys.modules["app.tools.qualitative_analysis_tool"].qualitative_analysis_tool = MagicMock()
    sys.modules["app.tools.market_data_tool"].market_data_tool = MagicMock()
    sys.modules["app.utils.llm_factory"].invoke_with_fallback = MagicMock()


def test_forecast_request_bounds() -> None:
    req = ForecastRequest(ticker="TCS", quarters=4)
    assert req.quarters == 4
    with pytest.raises(ValidationError):
        ForecastRequest(ticker="TCS", quarters=12)


def test_parse_output_validates_with_forecast_output() -> None:
    _install_stub_rag_modules()
    from app.agents.forecast_agent import ForecastAgent

    agent = ForecastAgent.__new__(ForecastAgent)
    valid_json = json.dumps(
        {
            "quarter_forecast": "Q1 FY27",
            "financial_metrics": {"revenue_crore": "~65,000"},
            "qualitative_analysis": {"management_tone": "positive"},
            "overall_outlook": "Steady deal pipeline.",
            "confidence_score": 0.85,
            "source_documents": ["tcs_q4.pdf"],
        }
    )
    parsed = agent._parse_output(f"```json\n{valid_json}\n```")
    assert parsed["quarter_forecast"] == "Q1 FY27"
    assert parsed["confidence_score"] == 0.85
    assert "parse_error" not in parsed


def test_parse_output_catches_invalid_confidence_and_bad_json() -> None:
    _install_stub_rag_modules()
    from app.agents.forecast_agent import ForecastAgent

    agent = ForecastAgent.__new__(ForecastAgent)
    # confidence_score > 1.0 must fail ForecastOutput Pydantic validation
    bad_schema = json.dumps({"quarter_forecast": "Q1 FY27", "confidence_score": 1.8})
    res1 = agent._parse_output(bad_schema)
    assert "parse_error" in res1
    assert res1["confidence_score"] == 0.0

    res2 = agent._parse_output("not valid json at all")
    assert "parse_error" in res2
    assert res2["raw_output"] == "not valid json at all"


def test_hybrid_rrf_fuse_boosts_exact_financial_terms() -> None:
    _install_stub_rag_modules()
    from app.rag.vector_store import hybrid_rrf_fuse

    dense_items = [
        {"text": "General market commentary on global IT spending.", "doc_name": "a.pdf", "score": 0.12},
        {"text": "TCS Q4 FY26 EBITDA margin stood at 26.5% with strong deal TCV.", "doc_name": "b.pdf", "score": 0.18},
        {"text": "IT services outlook and margin commentary for Europe.", "doc_name": "c.pdf", "score": 0.22},
    ]
    ranked = hybrid_rrf_fuse("Q4 FY26 EBITDA margin", dense_items, k=3)
    assert ranked[0]["doc_name"] == "b.pdf"
    assert "rrf_score" in ranked[0]


def test_endpoint_504_timeout_fires() -> None:
    _install_stub_rag_modules()
    from app.api import endpoints

    class SlowAgent:
        def run(self, **kwargs):
            import time
            time.sleep(0.5)
            return {"status": "success"}

    class DummyDB:
        async def log_request(self, *args, **kwargs):
            return None
        async def log_result(self, *args, **kwargs):
            return None

    endpoints._agent = SlowAgent()
    endpoints._db = DummyDB()

    class DummyReq:
        headers = {}

    cfg = endpoints.get_settings()
    orig_timeout = getattr(cfg, "agent_timeout_seconds", 120.0)
    object.__setattr__(cfg, "agent_timeout_seconds", 0.05)
    try:
        with pytest.raises(HTTPException) as exc_info:
            asyncio.run(endpoints.forecast_tcs(DummyReq(), ForecastRequest()))
        assert exc_info.value.status_code == 504
    finally:
        object.__setattr__(cfg, "agent_timeout_seconds", orig_timeout)


def test_chunker_respects_800_char_150_overlap() -> None:
    from app.rag.chunker import _split_chunks

    # Build a 2,000-char multi-paragraph text
    para = "TCS Q4 FY26 revenue grew steadily across BFSI and North America. " * 6
    text = "\n\n".join([para] * 5)
    chunks = _split_chunks(text, chunk_size=800, overlap=150)
    assert len(chunks) >= 2
    assert all(len(c) <= 800 for c in chunks)
