import pytest
from app.config import Settings, get_settings

def test_settings_defaults():
    settings = Settings()
    # Check that settings have some defaults or validation
    assert settings.google_model == "gemini-flash-latest"
    assert settings.mysql_port == 3306
    assert settings.chroma_collection == "tcs_documents"
    assert settings.mysql_db == "tcs_forecast"

def test_get_settings_cached():
    s1 = get_settings()
    s2 = get_settings()
    assert s1 is s2  # Should be singleton via lru_cache
