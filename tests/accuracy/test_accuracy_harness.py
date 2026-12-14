"""
Accuracy evaluation harness & accuracy-defect verification suite for ForecastAgent.
"""

from unittest.mock import MagicMock, patch
import pytest

from app.rag.document_loader import _fetch_pdf
from tests.accuracy.metrics import compute_ape, compute_bps_error, evaluate_forecast, parse_metric_value


# ── 1. Accuracy Scorer & Parsing Tests ────────────────────────────────────────

def test_parse_metric_value_formats():
    assert parse_metric_value("~65,000") == (65000.0, True)
    assert parse_metric_value("24.5%") == (24.5, False)
    assert parse_metric_value("~24.5%") == (24.5, True)
    assert parse_metric_value("~64,000 - 65,000") == (64500.0, True)
    assert parse_metric_value("null") == (None, False)
    assert parse_metric_value(None) == (None, False)
    assert parse_metric_value(33.42) == (33.42, False)


def test_evaluate_forecast_within_thresholds():
    predicted = {
        "quarter_forecast": "Q4 FY26",
        "financial_metrics": {
            "revenue_crore": "~64,500",
            "revenue_growth_yoy": "~5.1%",
            "net_profit_crore": "~12,350",
            "operating_margin": "~24.6%",
            "ebitda_margin": "~26.2%",
            "eps": "~33.80",
        },
        "qualitative_analysis": {
            "management_tone": "cautious",
            "key_themes": ["AI demand", "deal wins"],
            "forward_looking_statements": ["Steady pipeline"],
            "risks": ["macro uncertainty"],
            "opportunities": ["GenAI"],
        },
        "overall_outlook": "Steady revenue trajectory with resilient margins.",
        "confidence_score": 0.78,
        "source_documents": ["TCS_Q3FY26_QuarterlyResult.pdf"],
    }
    actuals = {
        "revenue_crore": "63,973",
        "revenue_growth_yoy": "5.3%",
        "net_profit_crore": "12,224",
        "operating_margin": "24.5%",
        "ebitda_margin": "26.1%",
        "eps": "33.42",
    }

    score = evaluate_forecast(predicted, actuals)
    assert score["schema_valid"] is True
    assert score["completeness"] == 1.0
    assert score["extrapolation_rate"] == 1.0
    assert score["mape_pct"] < 2.0
    assert score["margin_mae_bps"] == 10.0
    assert score["passed"] is True


def test_evaluate_forecast_inaccurate_or_incomplete_fails():
    predicted = {
        "quarter_forecast": "Q4 FY26",
        "financial_metrics": {
            "revenue_crore": "80,000",
            "revenue_growth_yoy": None,
            "net_profit_crore": "18,000",
            "operating_margin": "29.0%",
            "ebitda_margin": None,
            "eps": None,
        },
        "confidence_score": 0.9,
    }
    actuals = {
        "revenue_crore": "63,973",
        "revenue_growth_yoy": "5.3%",
        "net_profit_crore": "12,224",
        "operating_margin": "24.5%",
        "ebitda_margin": "26.1%",
        "eps": "33.42",
    }

    score = evaluate_forecast(predicted, actuals)
    assert score["completeness"] == 0.5
    assert score["mape_pct"] > 20.0
    assert score["margin_mae_bps"] == 450.0
    assert score["passed"] is False


def test_compute_ape_and_bps_edge_cases():
    assert compute_ape(100.0, 0.0) is None
    assert compute_ape(None, 100.0) is None
    assert compute_bps_error(24.5, 25.0) == 50.0


# ── 2. Accuracy Regression Tests (Verified Fixed) ─────────────────────────────

def test_sentiment_word_boundary():
    """Purely negative/cautious phrasing must not match 'win' inside 'headwind'/'slowing'."""
    pytest.importorskip("langchain")
    from app.tools.qualitative_analysis_tool import _score_sentiment

    score = _score_sentiment("Multiple headwind factors and slowing client spend")
    assert score < 0.2


def test_market_ticker_normalization(mock_external_deps):
    """Default bare ticker 'TCS' must normalize to 'TCS.NS' for Yahoo Finance."""
    pytest.importorskip("langchain")
    pytest.importorskip("chromadb")
    from app.agents.forecast_agent import ForecastAgent

    agent = ForecastAgent()
    mock_ext = MagicMock()
    mock_ext.invoke.return_value = '{"quarters": []}'
    mock_qual = MagicMock()
    mock_qual.invoke.return_value = '{"management_tone": "cautious"}'
    mock_mkt = MagicMock()
    mock_mkt.invoke.return_value = '{"current_price": 4100.0}'

    with patch("app.agents.forecast_agent._ingest_if_needed"), \
         patch("app.agents.forecast_agent.financial_data_extractor", mock_ext), \
         patch("app.agents.forecast_agent.qualitative_analysis_tool", mock_qual), \
         patch("app.agents.forecast_agent.market_data_tool", mock_mkt), \
         patch("app.agents.forecast_agent.invoke_with_fallback", return_value=('{"quarter_forecast": "Q1 FY27"}', "gemini-flash-latest")):
        agent.run(ticker="TCS", quarters=1, include_market=True)

    assert mock_mkt.invoke.call_args[0][0] == "TCS.NS"


def test_ingest_fetches_missing_quarters_when_populated(mock_external_deps):
    """Expanding quarters/sources must ingest missing documents even when store is populated."""
    pytest.importorskip("langchain")
    pytest.importorskip("chromadb")
    from app.agents.forecast_agent import _ingest_if_needed

    with patch("app.agents.forecast_agent.is_populated", return_value=True), \
         patch("app.agents.forecast_agent.get_ingested_doc_names", return_value={"TCS_Q4FY26_QuarterlyResult.pdf"}), \
         patch("app.agents.forecast_agent.load_documents", return_value=[]) as mock_load:
        _ingest_if_needed(quarters=4, sources=["screener", "company-ir"])
        mock_load.assert_called_once()
        _, kwargs = mock_load.call_args
        assert "TCS_Q3FY26_QuarterlyResult.pdf" in kwargs["only_names"]
        assert "TCS_Q4FY26_QuarterlyResult.pdf" not in kwargs["only_names"]


def test_ingest_skips_when_all_requested_docs_indexed(mock_external_deps):
    """When ChromaDB already covers all requested candidate docs, ingestion is skipped."""
    pytest.importorskip("langchain")
    pytest.importorskip("chromadb")
    from app.agents.forecast_agent import _ingest_if_needed
    from app.rag.document_loader import get_candidate_documents

    all_names = {d["name"] for d in get_candidate_documents(quarters=1, sources=["screener"])}
    with patch("app.agents.forecast_agent.is_populated", return_value=True), \
         patch("app.agents.forecast_agent.get_ingested_doc_names", return_value=all_names), \
         patch("app.agents.forecast_agent.load_documents") as mock_load:
        _ingest_if_needed(quarters=1, sources=["screener"])
        mock_load.assert_not_called()


def test_fetch_pdf_rejects_html_error_pages(tmp_path):
    """_fetch_pdf must reject HTTP 200 HTML/WAF responses >512 bytes and never cache them."""
    mock_client = MagicMock()
    mock_client.__enter__.return_value = mock_client
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.content = b"<html><body>Access Denied / WAF Challenge " + b"x" * 1000 + b"</body></html>"
    mock_client.get.return_value = mock_resp

    with patch("httpx.Client", return_value=mock_client):
        data = _fetch_pdf("https://example.com/report.pdf", "bad.pdf", tmp_path)

    assert data is None
    assert not (tmp_path / "bad.pdf").exists()


def test_qualitative_tool_uses_query(mock_external_deps):
    """qualitative_analysis_tool must include the caller's query in vector search."""
    pytest.importorskip("langchain")
    pytest.importorskip("chromadb")
    from app.tools.qualitative_analysis_tool import qualitative_analysis_tool

    with patch("app.tools.qualitative_analysis_tool.similarity_search", return_value=[]) as mock_search:
        qualitative_analysis_tool.invoke("BFSI attrition trend in Q3 FY26")

    queries_sent = [call.args[0] for call in mock_search.call_args_list]
    assert any("BFSI attrition trend in Q3 FY26" in q for q in queries_sent)


def test_parse_output_handles_preamble_and_fence():
    """_parse_output must extract JSON even with prose preamble and/or fences."""
    pytest.importorskip("langchain")
    pytest.importorskip("chromadb")
    from app.agents.forecast_agent import ForecastAgent

    agent = ForecastAgent()
    raw = 'Here is the forecast JSON:\n```json\n{"quarter_forecast": "Q1 FY27"}\n```\nHope this helps!'
    parsed = agent._parse_output(raw)
    assert parsed.get("quarter_forecast") == "Q1 FY27"

    raw_inline = 'Summary: {"quarter_forecast": "Q2 FY27", "confidence_score": 0.8} end.'
    assert agent._parse_output(raw_inline).get("quarter_forecast") == "Q2 FY27"
