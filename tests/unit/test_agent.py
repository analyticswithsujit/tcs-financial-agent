import json
import pytest
from unittest.mock import MagicMock, patch

pytest.importorskip("langchain")
pytest.importorskip("chromadb")

from app.agents.forecast_agent import ForecastAgent


def test_parse_output_clean_json():
    agent = ForecastAgent()
    raw = '{"result": "ok"}'
    parsed = agent._parse_output(raw)
    assert parsed["result"] == "ok"
    assert "parse_error" not in parsed


def test_parse_output_markdown_fenced():
    agent = ForecastAgent()
    raw = "```json\n{\n  \"result\": \"ok\"\n}\n```"
    parsed = agent._parse_output(raw)
    assert parsed["result"] == "ok"
    assert "parse_error" not in parsed

def test_parse_output_invalid():
    agent = ForecastAgent()
    raw = "invalid json text"
    parsed = agent._parse_output(raw)
    assert "raw_output" in parsed
    assert parsed["raw_output"] == "invalid json text"
    assert "parse_error" in parsed

def test_agent_run_pipeline_success(mock_external_deps, mock_yfinance):
    agent = ForecastAgent()
    
    mock_synthesis_response = """
    {
      "quarter_forecast": "Q1 FY27",
      "financial_metrics": {
        "revenue_crore": "65,000",
        "revenue_growth_yoy": "5.5%",
        "net_profit_crore": "12,500",
        "operating_margin": "24.5%"
      },
      "qualitative_analysis": {
        "management_tone": "cautious",
        "key_themes": ["deal wins", "AI demand"],
        "risks": ["macro uncertainty"]
      },
      "overall_outlook": "TCS is expected to maintain steady growth...",
      "confidence_score": 0.8
    }
    """
    
    mock_extractor = MagicMock()
    mock_extractor.invoke.return_value = '{"financial": "data"}'
    
    mock_qualitative = MagicMock()
    mock_qualitative.invoke.return_value = '{"qualitative": "data"}'
    
    mock_market = MagicMock()
    mock_market.invoke.return_value = '{"market": "data"}'
    
    # Mock ingest helper to bypass real downloads
    with patch("app.agents.forecast_agent._ingest_if_needed"), \
         patch("app.agents.forecast_agent.financial_data_extractor", mock_extractor), \
         patch("app.agents.forecast_agent.qualitative_analysis_tool", mock_qualitative), \
         patch("app.agents.forecast_agent.market_data_tool", mock_market), \
         patch("app.agents.forecast_agent.invoke_with_fallback", return_value=(mock_synthesis_response, "gemini-1.5-flash")):
         
        res = agent.run(
            ticker="TCS.NS",
            request_id="uuid-test-99",
            quarters=2,
            sources=["screener"],
            include_market=True
        )
        
        assert res["status"] == "success"
        assert res["ticker"] == "TCS.NS"
        assert res["request_id"] == "uuid-test-99"
        assert res["result_json"]["quarter_forecast"] == "Q1 FY27"
        assert res["result_json"]["_metadata"]["llm_model"] == "gemini-1.5-flash"
        assert "market_data_tool" in res["tools_used"]
        mock_market.invoke.assert_called_once_with("TCS.NS")

def test_agent_run_pipeline_failure(mock_external_deps):
    agent = ForecastAgent()
    
    # Force exception inside pipeline
    with patch("app.agents.forecast_agent._ingest_if_needed", side_effect=Exception("Database connection timed out")):
        res = agent.run(ticker="TCS")
        assert res["status"] == "error"
        assert "Database connection timed out" in res["error"]
