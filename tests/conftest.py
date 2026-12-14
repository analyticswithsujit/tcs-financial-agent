import importlib.util
import sys
from unittest.mock import AsyncMock, MagicMock, patch
import pytest

def _has_real_module(name: str) -> bool:
    """Return True only if a real (non-stub) package is available."""
    if name in sys.modules:
        return getattr(sys.modules[name], "__file__", None) is not None
    try:
        return importlib.util.find_spec(name) is not None
    except (ValueError, ModuleNotFoundError):
        return False


class AsyncContextManagerMock:
    def __init__(self, return_value):
        self.return_value = return_value

    async def __aenter__(self):
        return self.return_value

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        pass

# Create global reusable mocks
mock_chromadb_client = MagicMock()
mock_chroma_instance = MagicMock()
mock_embeddings = MagicMock()
mock_chat_llm = MagicMock()

# Setup mock for similarity_search_with_score
mock_search_results = [
    (
        MagicMock(
            page_content="TCS Q4 FY26 Total Revenue was 63973 crore. Net profit was 12224 crore. Operating margin was 24.5%. EBITDA margin was 26.1%. EPS was 33.42. Revenue growth YoY was 5.3% and QoQ was 1.2%.",
            metadata={"doc_name": "TCS_Q4FY26_QuarterlyResult.pdf", "quarter": "Q4 FY26", "source": "screener"}
        ),
        0.05
    ),
    (
        MagicMock(
            page_content="Management tone was positive. Key themes included strong deal wins, cloud demand, and attrition moderation. Headcount increased. Operating margins improved due to cost optimization.",
            metadata={"doc_name": "TCS_Q4FY26_ConcallTranscript.pdf", "quarter": "Q4 FY26", "source": "company-ir"}
        ),
        0.12
    )
]

@pytest.fixture(autouse=True)
def mock_external_deps(monkeypatch):
    # Reset global reusable mocks to avoid cross-test pollution
    mock_chromadb_client.reset_mock()
    mock_chroma_instance.reset_mock()
    mock_embeddings.reset_mock()
    mock_chat_llm.reset_mock()

    # Setup default behavior for Chroma collection count
    mock_chroma_instance._collection.count.return_value = 1
    mock_chroma_instance.similarity_search_with_score.return_value = mock_search_results

    # Mock Settings
    from app import config
    settings_mock = config.Settings(
        google_api_key="mocked_google_api_key",
        google_model="gemini-flash-latest",
        mysql_host="localhost",
        mysql_port=3306,
        mysql_user="root",
        mysql_password="mocked_password",
        mysql_db="test_db",
        chroma_persist_dir="./test_chroma_db",
        chroma_collection="test_collection"
    )
    monkeypatch.setattr(config, "get_settings", lambda: settings_mock)

    # Patch optional heavy deps only when installed (not stubbed by offline CI)
    if _has_real_module("chromadb") and _has_real_module("langchain_chroma"):
        monkeypatch.setattr("app.rag.vector_store.GoogleGenerativeAIEmbeddings", lambda **k: mock_embeddings)
        monkeypatch.setattr("app.rag.vector_store.Chroma", lambda **k: mock_chroma_instance)
        monkeypatch.setattr("app.rag.vector_store.chromadb.PersistentClient", lambda **k: mock_chromadb_client)

    if _has_real_module("langchain_google_genai"):
        monkeypatch.setattr("app.utils.llm_factory.ChatGoogleGenerativeAI", lambda **k: mock_chat_llm)

    # Setup database mocks
    mock_conn = AsyncMock()
    mock_engine = MagicMock()
    mock_engine.begin.return_value = AsyncContextManagerMock(mock_conn)
    mock_engine.connect.return_value = AsyncContextManagerMock(mock_conn)

    mock_session = AsyncMock()
    # execute on session should return a MagicMock (not AsyncMock) so that scalar_one_or_none() works synchronously
    mock_execute_result = MagicMock()
    mock_session.execute = AsyncMock(return_value=mock_execute_result)

    mock_session_maker = MagicMock(return_value=AsyncContextManagerMock(mock_session))

    if _has_real_module("sqlalchemy"):
        monkeypatch.setattr("app.db.mysql_client._engine", mock_engine)
        monkeypatch.setattr("app.db.mysql_client._async_session", mock_session_maker)
        monkeypatch.setattr("app.db.mysql_client._get_engine", lambda: mock_engine)

        # Apply global mock patches to sqlalchemy engine and sessionmaker inside mysql_client
        monkeypatch.setattr("app.db.mysql_client.create_async_engine", lambda *a, **k: mock_engine)
        monkeypatch.setattr("app.db.mysql_client.sessionmaker", lambda *a, **k: mock_session_maker)

    yield {
        "engine": mock_engine,
        "session": mock_session,
        "session_maker": mock_session_maker,
        "chroma": mock_chroma_instance,
        "chat_llm": mock_chat_llm,
        "embeddings": mock_embeddings,
        "execute_result": mock_execute_result
    }

# Mock yfinance ticker
@pytest.fixture
def mock_yfinance(monkeypatch):
    mock_ticker = MagicMock()
    mock_ticker.info = {
        "currentPrice": 4200.50,
        "trailingPE": 30.15,
        "fiftyTwoWeekHigh": 4500.00,
        "fiftyTwoWeekLow": 3400.00,
        "marketCap": 1500000000000,
        "currency": "INR",
        "exchange": "NSE"
    }
    
    import sys
    yf_mock = MagicMock()
    yf_mock.Ticker.return_value = mock_ticker
    sys.modules["yfinance"] = yf_mock
    
    yield mock_ticker

# Mock httpx responses for document loader
@pytest.fixture
def mock_httpx(monkeypatch):
    mock_client = MagicMock()
    # Ensure entering context manager returns the client itself
    mock_client.__enter__.return_value = mock_client
    
    mock_response = MagicMock()
    mock_response.content = b"%PDF-1.4 mock pdf data " + b"x" * 1000
    mock_response.status_code = 200
    mock_client.get.return_value = mock_response
    
    monkeypatch.setattr("httpx.Client", lambda *args, **kwargs: mock_client)
    yield mock_client
