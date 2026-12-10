"""Router node: asks a chat model for a structured `RoutePlan`.

The same class runs twice in the graph: as the fast router (small model) and as the
escalation step (bigger model) when the plan guard does not trust the first plan.
The escalation instance may also repair invalid JSON once by sending the validation
error back to the model.
"""

from __future__ import annotations

import json
import logging
import time

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from pydantic import ValidationError

from skill_agent.llm import CallRecorder, RoleModel, is_provider_error, ms_since, short_error
from skill_agent.prompts import ROUTER_VERSIONS, load_prompt, load_router_examples, render
from skill_agent.schemas import PreprocessResult, RouteAttempt, RoutePlan
from skill_agent.state import AgentState
from skill_agent.text.parsing import extract_json_object, message_text
from skill_agent.text.persian import detect_language, guess_request_language

logger = logging.getLogger(__name__)

_LANGUAGE_HINTS = {
    "fa": "Persian",
    "en": "English (Latin script)",
    "mixed": "mixed Persian and Latin script",
    "unknown": "no letters",
}


def _router_input(text: str, language: str, request_language: str) -> str:
    return render(
        load_prompt("router_input"),
        language=_LANGUAGE_HINTS.get(language, language),
        request_language=_LANGUAGE_HINTS.get(request_language, request_language),
        text=text,
    )


def build_router_messages(pre: PreprocessResult, version: str = "v2") -> list[BaseMessage]:
    """System prompt, few-shot examples (v2 only) and the user's message.

    v1 is the first prompt we wrote (kept for the evaluation's before/after comparison):
    skill names and the output format only. v2 adds skill definitions, routing rules
    and few-shot examples, including Persian ones.
    """
    if version not in ROUTER_VERSIONS:
        raise ValueError(f"unknown router prompt version '{version}'")
    if version == "v1":
        return [SystemMessage(load_prompt("router_v1")), HumanMessage(pre.normalized)]

    messages: list[BaseMessage] = [SystemMessage(load_prompt("router_v2"))]
    for example in load_router_examples():
        text = example["input"]
        messages.append(
            HumanMessage(
                _router_input(text, detect_language(text).value, guess_request_language(text).value)
            )
        )
        messages.append(AIMessage(json.dumps(example["output"], ensure_ascii=False)))
    messages.append(HumanMessage(_router_input(pre.normalized, pre.language, pre.request_language)))
    return messages


def parse_plan(raw: str) -> RoutePlan:
    """Parse and validate a router reply. Raises ValueError with a short reason."""
    try:
        return RoutePlan.model_validate(extract_json_object(raw))
    except ValidationError as error:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in issue['loc']) or 'plan'}: {issue['msg']}"
            for issue in error.errors()[:3]
        )
        raise ValueError(problems) from error


class RouterNode:
    """LangGraph node that produces a `RouteAttempt` for the plan guard to judge."""

    def __init__(
        self,
        model: RoleModel,
        *,
        stage: str = "router",
        prompt_version: str = "v2",
        repair_attempts: int = 0,
    ) -> None:
        self.model = model
        self.stage = stage
        self.prompt_version = prompt_version
        self.repair_attempts = repair_attempts

    def __call__(self, state: AgentState) -> dict:
        recorder = CallRecorder(node=self.stage, default_model=self.model.name)
        messages = build_router_messages(state["preprocessed"], self.prompt_version)
        attempt = self.route(messages, recorder)
        if attempt.plan:
            logger.info(
                "%s: plan=%s confidence=%.2f model=%s latency=%dms",
                self.stage,
                [
                    f"{s.skill}<-{s.depends_on}" if s.depends_on else str(s.skill)
                    for s in attempt.plan.steps
                ],
                attempt.plan.confidence,
                attempt.model,
                attempt.latency_ms,
            )
        else:
            logger.warning("%s: no valid plan (%s)", self.stage, attempt.error)

        update: dict = {"route_attempts": [attempt], "llm_calls": recorder.calls}
        if self.stage == "escalation":
            update["escalated"] = True
        return update

    def route(self, messages: list[BaseMessage], recorder: CallRecorder) -> RouteAttempt:
        """Call the model, validate its JSON and optionally repair it once."""
        started = time.perf_counter()
        raw, error, provider_error = "", "no reply", False
        for attempt_number in range(self.repair_attempts + 1):
            try:
                raw = message_text(recorder.invoke(self.model.runnable(), messages))
            except Exception as exc:  # the backup model was already tried by the runnable
                error = f"model call failed: {short_error(exc)}"
                provider_error = is_provider_error(exc)
                break
            try:
                plan = parse_plan(raw)
            except ValueError as exc:
                error = str(exc)
                messages = [
                    *messages,
                    AIMessage(raw),
                    HumanMessage(render(load_prompt("router_repair"), error=error)),
                ]
                continue
            return RouteAttempt(
                stage=self.stage,
                model=recorder.last_model or self.model.name,
                plan=plan,
                raw_output=raw[:2000],
                repaired=attempt_number > 0,
                latency_ms=ms_since(started),
            )
        return RouteAttempt(
            stage=self.stage,
            model=recorder.last_model or self.model.name,
            error=error,
            raw_output=raw[:2000],
            latency_ms=ms_since(started),
            provider_error=provider_error,
        )
