"""Test doubles: a scripted chat model and helpers to build router replies."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import ConfigDict, Field, PrivateAttr

from skill_agent.llm import ModelRoles, RoleModel

Reply = Any  # str | AIMessage | Exception | callable(messages) -> one of those


class ScriptedChatModel(BaseChatModel):
    """Chat model that returns scripted replies instead of calling an API.

    `responses` are used in order. A reply can be a string, an AIMessage (for example
    with tool calls), an exception to raise, or a callable that receives the messages
    and returns any of those, which lets tests assert on what the node sent.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    responses: list[Reply] = Field(default_factory=list)
    model_name: str = "fake-model"
    _calls: list[list[BaseMessage]] = PrivateAttr(default_factory=list)
    _call_kwargs: list[dict[str, Any]] = PrivateAttr(default_factory=list)
    _lock: threading.Lock = PrivateAttr(default_factory=threading.Lock)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    @property
    def calls(self) -> list[list[BaseMessage]]:
        return self._calls

    @property
    def call_kwargs(self) -> list[dict[str, Any]]:
        return self._call_kwargs

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        with self._lock:
            self._calls.append(list(messages))
            self._call_kwargs.append(kwargs)
            if not self.responses:
                raise AssertionError(f"{self.model_name}: no scripted reply left")
            reply = self.responses.pop(0)
        if callable(reply) and not isinstance(reply, BaseException):
            reply = reply(list(messages))
        if isinstance(reply, BaseException):
            raise reply
        message = reply if isinstance(reply, AIMessage) else AIMessage(content=str(reply))
        message = message.model_copy(update={"response_metadata": {"model_name": self.model_name}})
        return ChatResult(generations=[ChatGeneration(message=message)])

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        return self.bind(tools=[getattr(t, "name", str(t)) for t in tools], tool_choice=tool_choice)


def fake(*responses: Reply, name: str = "fake-model") -> ScriptedChatModel:
    return ScriptedChatModel(responses=list(responses), model_name=name)


def plan_json(
    *steps: dict[str, Any],
    reply_language: str = "English",
    confidence: float = 0.9,
    missing_input: str | None = None,
    reasoning: str = "test plan",
) -> str:
    """Serialize a router reply the way a well-behaved model would."""
    return json.dumps(
        {
            "reasoning": reasoning,
            "steps": list(steps),
            "missing_input": missing_input,
            "reply_language": reply_language,
            "confidence": confidence,
        },
        ensure_ascii=False,
    )


def step(
    skill: str,
    instruction: str = "",
    depends_on: int | None = None,
    target_language: str | None = None,
) -> dict[str, Any]:
    return {
        "skill": skill,
        "instruction": instruction or f"Run {skill}",
        "depends_on": depends_on,
        "target_language": target_language,
    }


def tool_call(expression: str) -> AIMessage:
    """A model reply that calls the calculate tool."""
    return AIMessage(
        content="",
        tool_calls=[{"name": "calculate", "args": {"expression": expression}, "id": "call_1"}],
    )


def make_roles(**models: ScriptedChatModel | Callable[..., Any]) -> ModelRoles:
    """ModelRoles where unspecified roles fail loudly if they are ever called."""
    roles = {}
    for role in ("router", "escalation", "summarizer", "translator", "calculator", "general_chat"):
        model = models.get(role) or fake(name=f"unused-{role}")
        roles[role] = RoleModel(primary=model)
    return ModelRoles(**roles)
