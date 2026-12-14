import pytest
from fastapi.testclient import TestClient
from unittest.mock import AsyncMock, MagicMock, patch

pytest.importorskip("sqlalchemy")
pytest.importorskip("langchain")

from app.main import app
from app.api import endpoints
from app.db.mysql_client import get_mysql_client

@pytest.fixture
def client():
    # Make sure services are initialized with mocked clients
    endpoints._db = get_mysql_client()
    endpoints._agent = MagicMock()
    return TestClient(app)

def test_health_capabilities(client, mock_external_deps):
    # Ensure endpoints._db is not None
    endpoints._db = get_mysql_client()
    response = client.get("/health/capabilities")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["llm"]["provider"] == "google"
    assert data["vector_store"]["backend"] == "chromadb"
    assert data["db"]["connected"] is True

def test_get_status_not_found(client, mock_external_deps):
    # Mock db get_result to return None
    mock_db = mock_external_deps["session"]
    
    mock_execute_result = mock_external_deps["execute_result"]
    mock_execute_result.scalar_one_or_none.return_value = None
    
    response = client.get("/status/non-existent-uuid")
    assert response.status_code == 404
    assert response.json()["detail"] == "Request ID not found."

def test_get_status_found(client, mock_external_deps):
    mock_db = mock_external_deps["session"]
    
    from app.db.mysql_client import ForecastLog
    mock_row = ForecastLog(
        request_uuid="uuid-123",
        status="success",
        result_json={"outlook": "bright"},
        tools_used=["tool1"],
        processing_time_s=1.2,
        created_at=None
    )
    mock_execute_result = mock_external_deps["execute_result"]
    mock_execute_result.scalar_one_or_none.return_value = mock_row
    
    response = client.get("/status/uuid-123")
    assert response.status_code == 200
    data = response.json()
    assert data["request_uuid"] == "uuid-123"
    assert data["status"] == "success"
    assert data["result_json"] == {"outlook": "bright"}

def test_forecast_tcs_success(client, mock_external_deps):
    mock_result = {
        "status": "success",
        "ticker": "TCS",
        "request_id": "req-999",
        "result_json": {
            "quarter_forecast": "Q1 FY27",
            "overall_outlook": "Moderate growth"
        },
        "tools_used": ["financial_data_extractor"]
    }
    
    # Configure the mocked global agent to return mock_result when its run() method is called
    endpoints._agent.run.return_value = mock_result
    
    payload = {
        "ticker": "TCS",
        "quarters": 3,
        "sources": ["screener"],
        "include_market": False
    }
    response = client.post("/forecast/tcs", json=payload, headers={"X-Request-ID": "req-999"})
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["request_id"] == "req-999"
    assert data["result_json"] == {"quarter_forecast": "Q1 FY27", "overall_outlook": "Moderate growth"}
    assert "financial_data_extractor" in data["tools_used"]
    endpoints._agent.run.assert_called_once_with(
        ticker="TCS",
        request_id="req-999",
        quarters=3,
        sources=["screener"],
        include_market=False
    )

def test_forecast_tcs_error(client, mock_external_deps):
    mock_result = {
        "status": "error",
        "ticker": "TCS",
        "request_id": "req-err",
        "error": "Agent run failed"
    }
    
    endpoints._agent.run.return_value = mock_result
    
    payload = {
        "ticker": "TCS",
        "quarters": 2,
        "sources": ["screener"],
        "include_market": False
    }
    response = client.post("/forecast/tcs", json=payload, headers={"X-Request-ID": "req-err"})
    assert response.status_code == 500
    assert "Agent run failed" in response.json()["detail"]


def test_ui_route(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "TCS Financial Forecasting Agent" in response.text

