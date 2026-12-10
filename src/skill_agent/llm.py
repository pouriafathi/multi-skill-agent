"""Chat-model construction and a helper that times and records every LLM call.

Nodes never build models themselves: the graph receives a `ModelRoles` object, so tests
can inject fake models and the production setup lives in one place.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from langchain_openai import ChatOpenAI

from skill_agent.config import Settings
from skill_agent.schemas import LLMCall

logger = logging.getLogger(__name__)

# Deterministic where we need consistent decisions, a little warmer where wording matters.
TEMPERATURES: dict[str, float] = {
    "router": 0.0,
    "escalation": 0.0,
    "summarizer": 0.3,
    "translator": 0.1,
    "calculator": 0.0,
    "general_chat": 0.7,
}

# Set once a provider rejects system messages, so later calls skip the failing attempt.
_merge_system_prompt = False


@dataclass(frozen=True)
class RoleModel:
    """A primary chat model plus an optional backup used when the primary call fails."""

    primary: BaseChatModel
    backup: BaseChatModel | None = None

    @property
    def name(self) -> str:
        return model_name(self.primary)

    def runnable(self) -> Runnable:
        """The model as a runnable that falls back to the backup on any error."""
        return self.primary.with_fallbacks([self.backup]) if self.backup else self.primary

    def with_tools(self, tools: Sequence[Any], tool_choice: str) -> Runnable:
        """Bind tools (forcing `tool_choice`) on the primary and the backup."""
        primary = self.primary.bind_tools(tools, tool_choice=tool_choice)
        if self.backup is None:
            return primary
        return primary.with_fallbacks([self.backup.bind_tools(tools, tool_choice=tool_choice)])


@dataclass(frozen=True)
class ModelRoles:
    """Which model each LLM node uses."""

    router: RoleModel
    escalation: RoleModel
    summarizer: RoleModel
    translator: RoleModel
    calculator: RoleModel
    general_chat: RoleModel

    @classmethod
    def from_settings(cls, settings: Settings, *, allow_missing_key: bool = False) -> ModelRoles:
        """Build OpenRouter-backed models for every role.

        Args:
            settings: loaded configuration.
            allow_missing_key: build with a placeholder key (used only to draw the graph,
                which never calls a model).
        """
        global _merge_system_prompt
        _merge_system_prompt = settings.merge_system_prompt
        api_key = "not-needed" if allow_missing_key else settings.require_api_key()

        def chat_model(model: str, role: str) -> ChatOpenAI:
            return ChatOpenAI(
                model=model,
                api_key=api_key,
                base_url=settings.openrouter_base_url,
                temperature=TEMPERATURES[role],
                timeout=settings.request_timeout_s,
                max_retries=settings.max_retries,
                default_headers={"X-Title": "multi-skill-agent"},
            )

        def role_model(model: str, role: str) -> RoleModel:
            backup_name = settings.backup_model
            backup = chat_model(backup_name, role) if backup_name and backup_name != model else None
            return RoleModel(primary=chat_model(model, role), backup=backup)

        return cls(
            router=role_model(settings.router_model, "router"),
            escalation=role_model(settings.escalation_model, "escalation"),
            summarizer=role_model(settings.skill_model, "summarizer"),
            translator=role_model(settings.skill_model, "translator"),
            calculator=role_model(settings.skill_model, "calculator"),
            general_chat=role_model(settings.skill_model, "general_chat"),
        )


def model_name(model: BaseChatModel) -> str:
    """Readable name for a chat model (ChatOpenAI and test fakes expose `model_name`)."""
    return getattr(model, "model_name", None) or type(model).__name__


def merge_system_into_user(messages: Sequence[BaseMessage]) -> list[BaseMessage]:
    """Fold system messages into the first user message, for providers that reject them."""
    system_text = "\n\n".join(str(m.content) for m in messages if isinstance(m, SystemMessage))
    others = [m for m in messages if not isinstance(m, SystemMessage)]
    if not system_text:
        return others
    for position, message in enumerate(others):
        if isinstance(message, HumanMessage):
            merged = HumanMessage(content=f"{system_text}\n\n---\n\n{message.content}")
            return [*others[:position], merged, *others[position + 1 :]]
    return [HumanMessage(content=system_text), *others]


def _rejects_system_prompt(error: Exception) -> bool:
    text = str(error).lower()
    return "developer instruction" in text or (
        "system" in text and ("not supported" in text or "not enabled" in text)
    )


_PROVIDER_ERROR_MARKERS = (
    "429",
    "rate limit",
    "401",
    "403",
    "unauthorized",
    "authentication",
    "402",
    "insufficient credits",
    "connection error",
    "apiconnectionerror",
)


def is_provider_error(error: BaseException | str) -> bool:
    """True for errors that affect every model behind the same API key.

    Rate limits, rejected keys, missing credits and lost connections are not fixed by
    trying another model, so the graph stops instead of spending more of the quota.
    """
    text = (error if isinstance(error, str) else f"{type(error).__name__} {error}").lower()
    return any(marker in text for marker in _PROVIDER_ERROR_MARKERS)


def short_error(error: BaseException, limit: int = 200) -> str:
    """One-line error description that is safe to show in the trace."""
    message = " ".join(str(error).split())
    return f"{type(error).__name__}: {message[:limit]}" if message else type(error).__name__


def ms_since(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)


class CallRecorder:
    """Invokes chat models and records each call (model, latency, success) for the trace."""

    def __init__(self, node: str, default_model: str) -> None:
        self.node = node
        self.default_model = default_model
        self.calls: list[LLMCall] = []

    @property
    def last_model(self) -> str | None:
        return self.calls[-1].model if self.calls else None

    def invoke(self, runnable: Runnable, messages: Sequence[BaseMessage]) -> AIMessage:
        """Call the model; if the provider rejects the system prompt, retry it merged."""
        global _merge_system_prompt
        prepared = merge_system_into_user(messages) if _merge_system_prompt else list(messages)
        try:
            return self._timed_invoke(runnable, prepared)
        except Exception as error:
            if _merge_system_prompt or not _rejects_system_prompt(error):
                raise
            logger.warning("Provider rejected the system prompt; merging it into the user turn")
            _merge_system_prompt = True
            return self._timed_invoke(runnable, merge_system_into_user(messages))

    def _timed_invoke(self, runnable: Runnable, messages: list[BaseMessage]) -> AIMessage:
        started = time.perf_counter()
        try:
            reply = runnable.invoke(messages)
        except Exception as error:
            self.calls.append(
                LLMCall(
                    node=self.node,
                    model=self.default_model,
                    latency_ms=ms_since(started),
                    ok=False,
                    error=short_error(error),
                )
            )
            logger.warning("LLM call failed node=%s: %s", self.node, short_error(error))
            raise
        served_by = reply.response_metadata.get("model_name") or self.default_model
        latency = ms_since(started)
        self.calls.append(LLMCall(node=self.node, model=served_by, latency_ms=latency, ok=True))
        logger.info(
            "LLM call node=%s model=%s latency=%dms usage=%s",
            self.node,
            served_by,
            latency,
            reply.usage_metadata,
        )
        return reply
