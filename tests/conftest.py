"""Shared pytest fixtures.

Tests must never depend on a developer's local ``.env``: the autouse fixture
pins the relevant environment variables and clears the settings singleton.
"""

from __future__ import annotations

from typing import Iterator

import pytest

from backend.config import Settings, reset_settings_cache


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("JARVIS_ENV", "dev")
    monkeypatch.setenv("LLM_PROVIDER", "none")
    monkeypatch.setenv("LLM_API_KEY", "")
    # Phase 5: keep every test off the persistent SQLite file. Tests that do
    # exercise memory pass an explicit store on a tmp_path instead.
    monkeypatch.setenv("MEMORY_ENABLED", "false")
    reset_settings_cache()
    yield
    reset_settings_cache()


@pytest.fixture
def settings() -> Settings:
    """Settings with the ``.env`` file disabled and the LLM provider off."""
    return Settings(_env_file=None, llm_provider="none", memory_enabled=False)
