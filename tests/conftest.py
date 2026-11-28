"""Shared fixtures: mock tools, temp database, temp log file, no real LLM, no sleeping."""
from __future__ import annotations

import pytest

from src import config
from src.agent import middleware
from src.tools import mock_tools, set_mock_mode


@pytest.fixture(autouse=True)
def isolated_env(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "APP_DB_PATH", tmp_path / "app.db")
    monkeypatch.setattr(config, "AGENT_LOG_FILE", tmp_path / "agent.log")
    monkeypatch.setattr(config, "LLM_RETRY_BACKOFF_S", 0.0)
    monkeypatch.setattr(config, "MEMORY_LLM_EXTRACT", False)
    set_mock_mode(True)
    mock_tools.set_force_error(False)
    middleware.rate_limiter.reset()
    yield
    set_mock_mode(None)
    mock_tools.set_force_error(False)
