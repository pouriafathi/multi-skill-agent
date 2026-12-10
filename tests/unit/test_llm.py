"""Unit tests for model construction, backup fallback and call recording."""

import pytest
from langchain_core.messages import HumanMessage, SystemMessage

from fakes import fake
from skill_agent.config import MissingApiKeyError, Settings
from skill_agent.llm import (
    CallRecorder,
    ModelRoles,
    RoleModel,
    is_provider_error,
    merge_system_into_user,
)


def test_from_settings_builds_every_role_with_backup():
    settings = Settings(_env_file=None, openrouter_api_key="sk-test")

    roles = ModelRoles.from_settings(settings)

    assert roles.router.name == settings.router_model
    assert roles.summarizer.name == settings.skill_model
    assert roles.router.backup is not None
    assert roles.router.primary.temperature == 0.0
    assert roles.general_chat.primary.temperature == 0.7


def test_backup_can_be_disabled():
    settings = Settings(_env_file=None, openrouter_api_key="sk-test", backup_model="")

    assert ModelRoles.from_settings(settings).translator.backup is None


def test_missing_key_raises_a_helpful_error():
    with pytest.raises(MissingApiKeyError, match=r"\.env"):
        ModelRoles.from_settings(Settings(_env_file=None))


def test_placeholder_key_allows_drawing_without_a_key():
    roles = ModelRoles.from_settings(Settings(_env_file=None), allow_missing_key=True)

    assert roles.escalation.name


def test_backup_answers_when_primary_fails():
    role = RoleModel(
        primary=fake(RuntimeError("429 rate limited"), name="primary"),
        backup=fake("from backup", name="backup"),
    )
    recorder = CallRecorder(node="summarizer", default_model=role.name)

    reply = recorder.invoke(role.runnable(), [HumanMessage("hi")])

    assert reply.content == "from backup"
    assert recorder.last_model == "backup"
    assert recorder.calls[0].ok


def test_recorder_records_failures_and_reraises():
    recorder = CallRecorder(node="router", default_model="m")

    with pytest.raises(RuntimeError):
        recorder.invoke(fake(RuntimeError("boom")), [HumanMessage("hi")])

    assert len(recorder.calls) == 1
    assert not recorder.calls[0].ok
    assert "boom" in recorder.calls[0].error


def test_system_prompt_is_merged_when_the_provider_rejects_it():
    model = fake(RuntimeError("400 Developer instruction is not enabled"), "ok")
    recorder = CallRecorder(node="router", default_model="m")

    reply = recorder.invoke(model, [SystemMessage("rules"), HumanMessage("question")])

    assert reply.content == "ok"
    retried_messages = model.calls[1]
    assert len(retried_messages) == 1
    assert "rules" in retried_messages[0].content and "question" in retried_messages[0].content


def test_merge_system_into_user_keeps_conversation_order():
    merged = merge_system_into_user(
        [SystemMessage("S"), HumanMessage("first"), HumanMessage("second")]
    )

    assert [m.content for m in merged] == ["S\n\n---\n\nfirst", "second"]


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        ("Error code: 429 - Rate limit exceeded: free-models-per-day", True),
        ("Error code: 401 - No auth credentials found", True),
        ("Error code: 402 - Insufficient credits", True),
        ("APIConnectionError: Connection error.", True),
        ("Error code: 400 - invalid tool schema", False),
        ("ValueError: no JSON object found", False),
    ],
)
def test_is_provider_error(error, expected):
    assert is_provider_error(error) is expected
