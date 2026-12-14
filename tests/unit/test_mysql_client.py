import pytest
from unittest.mock import AsyncMock, MagicMock, patch

pytest.importorskip("sqlalchemy")
pytest.importorskip("pytest_asyncio")

from app.db.mysql_client import get_mysql_client, ForecastLog

@pytest.mark.asyncio
async def test_db_init(mock_external_deps):
    client = get_mysql_client()
    await client.init()
    mock_external_deps["engine"].begin.assert_called_once()

@pytest.mark.asyncio
async def test_log_request(mock_external_deps):
    client = get_mysql_client()
    payload = {"ticker": "TCS", "quarters": 3, "sources": ["screener"], "include_market": True}
    
    mock_session = mock_external_deps["session"]
    
    await client.log_request("test-uuid-1", payload)
    
    mock_session.add.assert_called_once()
    added_obj = mock_session.add.call_args[0][0]
    assert isinstance(added_obj, ForecastLog)
    assert added_obj.request_uuid == "test-uuid-1"
    assert added_obj.ticker == "TCS"
    assert added_obj.quarters == 3
    assert added_obj.include_market is True
    mock_session.commit.assert_called_once()

@pytest.mark.asyncio
async def test_log_result_update_existing(mock_external_deps):
    client = get_mysql_client()
    mock_session = mock_external_deps["session"]
    
    # Mock row returned by query
    mock_row = ForecastLog(request_uuid="test-uuid-2", status="pending")
    mock_execute_result = MagicMock()
    mock_execute_result.scalar_one_or_none.return_value = mock_row
    mock_session.execute.return_value = mock_execute_result
    
    await client.log_result(
        request_uuid="test-uuid-2",
        result={"forecast": "high"},
        tools_used=["tool1"],
        processing_time_s=1.5,
        status="success",
        error_message=None
    )
    
    assert mock_row.status == "success"
    assert mock_row.result_json == {"forecast": "high"}
    assert mock_row.tools_used == ["tool1"]
    assert mock_row.processing_time_s == 1.5
    assert mock_row.error_message is None
    mock_session.commit.assert_called_once()

@pytest.mark.asyncio
async def test_log_result_create_new_if_missing(mock_external_deps):
    client = get_mysql_client()
    mock_session = mock_external_deps["session"]
    
    # Mock no row found
    mock_execute_result = MagicMock()
    mock_execute_result.scalar_one_or_none.return_value = None
    mock_session.execute.return_value = mock_execute_result
    
    await client.log_result(
        request_uuid="test-uuid-3",
        result={"forecast": "high"},
        status="error",
        error_message="failed"
    )
    
    mock_session.add.assert_called_once()
    added_obj = mock_session.add.call_args[0][0]
    assert added_obj.request_uuid == "test-uuid-3"
    assert added_obj.status == "error"
    assert added_obj.error_message == "failed"
    mock_session.commit.assert_called_once()

@pytest.mark.asyncio
async def test_get_result(mock_external_deps):
    client = get_mysql_client()
    mock_session = mock_external_deps["session"]
    
    mock_row = ForecastLog(
        request_uuid="test-uuid-4",
        status="success",
        result_json={"val": 42},
        tools_used=["toolA"],
        processing_time_s=0.8,
        created_at=None
    )
    mock_execute_result = MagicMock()
    mock_execute_result.scalar_one_or_none.return_value = mock_row
    mock_session.execute.return_value = mock_execute_result
    
    res = await client.get_result("test-uuid-4")
    assert res is not None
    assert res["request_uuid"] == "test-uuid-4"
    assert res["status"] == "success"
    assert res["result_json"] == {"val": 42}
    assert res["tools_used"] == ["toolA"]

@pytest.mark.asyncio
async def test_check_health_success(mock_external_deps):
    client = get_mysql_client()
    # health check connects to engine and runs SELECT 1
    res = await client.check_health()
    assert res is True

@pytest.mark.asyncio
async def test_check_health_failure(mock_external_deps):
    client = get_mysql_client()
    mock_external_deps["engine"].connect.side_effect = Exception("db connection failed")
    res = await client.check_health()
    assert res is False
