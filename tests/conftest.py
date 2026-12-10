"""Shared pytest configuration."""

import pytest

import skill_agent.llm as llm_module

_SETTINGS_ENV_VARS = (
    "OPENROUTER_API_KEY",
    "ROUTER_MODEL",
    "SKILL_MODEL",
    "ESCALATION_MODEL",
    "BACKUP_MODEL",
    "MERGE_SYSTEM_PROMPT",
)


@pytest.fixture(autouse=True)
def _isolate_settings_env(monkeypatch):
    """Tests must not depend on the developer's real key or model overrides."""
    for name in _SETTINGS_ENV_VARS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _reset_system_prompt_flag():
    """The provider-compatibility flag is process-wide; keep tests independent."""
    llm_module._merge_system_prompt = False
    yield
    llm_module._merge_system_prompt = False
