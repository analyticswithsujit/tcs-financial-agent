import json
import pytest
from unittest.mock import MagicMock, patch

pytest.importorskip("langchain")
pytest.importorskip("chromadb")

from app.tools.financial_extractor_tool import financial_data_extractor
from app.tools.qualitative_analysis_tool import qualitative_analysis_tool, _score_sentiment
from app.tools.market_data_tool import market_data_tool

def test_financial_data_extractor_success(mock_external_deps):
    mock_llm_response = """
    {
      "quarters": [
        {
          "period": "Q4 FY26",
          "revenue_crore": "63,973",
          "net_profit_crore": "12,224",
          "operating_margin": "24.5%",
          "ebitda_margin": "26.1%",
          "eps": "33.42",
          "revenue_growth_yoy": "5.3%",
          "revenue_growth_qoq": "1.2%"
        }
      ],
      "data_quality": "high",
      "source_documents": ["TCS_Q4FY26_QuarterlyResult.pdf"]
    }
    """
    
    with patch("app.tools.financial_extractor_tool.invoke_with_fallback") as mock_invoke:
        mock_invoke.return_value = (mock_llm_response, "gemini-flash-latest")
        
        result_str = financial_data_extractor.invoke("Extract financial data")
        result = json.loads(result_str)
        
        assert "quarters" in result
        assert len(result["quarters"]) == 1
        assert result["quarters"][0]["period"] == "Q4 FY26"
        assert result["data_quality"] == "high"

def test_financial_data_extractor_empty_vector_store(mock_external_deps):
    with patch("app.tools.financial_extractor_tool._retrieve_financial_chunks", return_value=[]):
        result_str = financial_data_extractor.invoke("Extract financial data")
        result = json.loads(result_str)
        assert "error" in result
        assert "No financial documents found" in result["error"]

def test_qualitative_analysis_sentiment_heuristic():
    text_pos = "strong growth win opportunity momentum"
    text_neg = "uncertain headwind pressure challenge risk"
    
    score_pos = _score_sentiment(text_pos)
    score_neg = _score_sentiment(text_neg)
    
    assert score_pos > 0.5
    assert score_neg < 0.5
    assert _score_sentiment("ordinary statement") == 0.5

def test_qualitative_analysis_tool_success(mock_external_deps):
    mock_llm_response = """
    {
      "management_tone": "positive",
      "key_themes": ["deal wins", "cloud"],
      "forward_looking_statements": ["growth will pick up next fiscal year"],
      "deal_wins": ["1 billion deal"],
      "risks": ["geopolitical tension"],
      "opportunities": ["generative AI"],
      "attrition_commentary": "moderated to 12.5%",
      "headcount_commentary": "net addition positive",
      "guidance_summary": "confident of double digit growth",
      "sentiment_score": 0.8
    }
    """
    
    with patch("app.tools.qualitative_analysis_tool.invoke_with_fallback") as mock_invoke:
        mock_invoke.return_value = (mock_llm_response, "gemini-flash-latest")
        
        result_str = qualitative_analysis_tool.invoke("Analyze tone")
        result = json.loads(result_str)
        
        assert result["management_tone"] == "positive"
        assert "deal wins" in result["key_themes"]
        # Sentiment score is averaged with heuristic score in tool
        assert "sentiment_score" in result
        assert 0.0 <= result["sentiment_score"] <= 1.0

def test_market_data_tool_success(mock_yfinance):
    result_str = market_data_tool.invoke("TCS.NS")
    result = json.loads(result_str)
    
    assert result["ticker"] == "TCS.NS"
    assert result["current_price"] == 4200.50
    assert result["pe_ratio"] == 30.15
    assert result["week_52_high"] == 4500.00
    assert result["week_52_low"] == 3400.00
    # 1500000000000 / 1e7 = 150000.0
    assert result["market_cap_cr"] == 150000.0
    assert result["exchange"] == "NSE"

def test_market_data_tool_failure(monkeypatch):
    # Mock yfinance to raise an exception
    import sys
    yf_mock = MagicMock()
    yf_mock.Ticker.side_effect = Exception("API connection timed out")
    sys.modules["yfinance"] = yf_mock
    
    result_str = market_data_tool.invoke("TCS.NS")
    result = json.loads(result_str)
    
    assert "error" in result
    assert "API connection timed out" in result["error"]
    assert result["ticker"] == "TCS.NS"
