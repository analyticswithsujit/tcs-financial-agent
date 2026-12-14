import pytest
from unittest.mock import MagicMock, patch

pytest.importorskip("langchain_google_genai")

from app.utils.llm_factory import make_llm, invoke_with_fallback, _classify_error

def test_classify_error():
    assert _classify_error(Exception("429 Too Many Requests")) == "retryable"
    assert _classify_error(Exception("ResourceExhausted")) == "retryable"
    assert _classify_error(Exception("api_key_invalid")) == "fatal"
    assert _classify_error(Exception("permission denied")) == "fatal"
    assert _classify_error(Exception("some random database error")) == "unknown"

def test_make_llm_thinking_budget():
    with patch("app.utils.llm_factory.ChatGoogleGenerativeAI") as mock_chat:
        make_llm("gemini-flash-latest")
        # should pass thinking_budget=0 for gemini-flash-latest as it is in _THINKING_BUDGET_MODELS
        kwargs = mock_chat.call_args[1]
        assert kwargs["model"] == "gemini-flash-latest"
        assert kwargs["thinking_budget"] == 0

def test_make_llm_no_thinking_budget():
    with patch("app.utils.llm_factory.ChatGoogleGenerativeAI") as mock_chat:
        make_llm("gemini-1.5-flash")
        # should NOT pass thinking_budget for gemini-1.5-flash
        kwargs = mock_chat.call_args[1]
        assert kwargs["model"] == "gemini-1.5-flash"
        assert "thinking_budget" not in kwargs

def test_invoke_with_fallback_success_first_time(mock_external_deps):
    mock_llm_instance = MagicMock()
    mock_response = MagicMock()
    mock_response.content = "Success output"
    mock_llm_instance.invoke.return_value = mock_response

    with patch("app.utils.llm_factory.make_llm", return_value=mock_llm_instance) as mock_make:
        content, model = invoke_with_fallback("Hello")
        assert content == "Success output"
        assert model == "gemini-flash-latest"
        assert mock_make.call_count == 1

def test_invoke_with_fallback_retryable_flow(mock_external_deps):
    mock_llm_primary = MagicMock()
    mock_llm_primary.invoke.side_effect = Exception("429 rate limit exceeded")

    mock_llm_fallback = MagicMock()
    mock_response = MagicMock()
    mock_response.content = "Fallback success"
    mock_llm_fallback.invoke.return_value = mock_response

    # make_llm is called for primary model first, then next model
    def side_effect(model, **kwargs):
        if model == "gemini-flash-latest":
            return mock_llm_primary
        return mock_llm_fallback

    with patch("app.utils.llm_factory.make_llm", side_effect=side_effect) as mock_make:
        content, model = invoke_with_fallback("Hello")
        assert content == "Fallback success"
        assert model == "gemini-1.5-flash"
        # primary failed, tried first fallback (gemini-1.5-flash) and succeeded
        assert mock_make.call_count == 2

def test_invoke_with_fallback_fatal_flow(mock_external_deps):
    mock_llm_primary = MagicMock()
    mock_llm_primary.invoke.side_effect = Exception("403 API_KEY_INVALID")

    with patch("app.utils.llm_factory.make_llm", return_value=mock_llm_primary) as mock_make:
        with pytest.raises(Exception) as exc_info:
            invoke_with_fallback("Hello")
        assert "API_KEY_INVALID" in str(exc_info.value)
        # Should not fallback on fatal error
        assert mock_make.call_count == 1

def test_invoke_with_fallback_all_exhausted(mock_external_deps):
    mock_llm = MagicMock()
    mock_llm.invoke.side_effect = Exception("503 Service Unavailable")

    with patch("app.utils.llm_factory.make_llm", return_value=mock_llm) as mock_make:
        with pytest.raises(Exception) as exc_info:
            invoke_with_fallback("Hello")
        assert "503" in str(exc_info.value)
        # Tried primary + all fallbacks in chain (gemini-flash-latest, gemini-1.5-flash, gemini-1.5-pro)
        assert mock_make.call_count == 3
