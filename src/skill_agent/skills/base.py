"""Shared machinery for skills that answer with one LLM call.

`LLMSkill` implements the template every text skill follows: build the prompt, call the
model, run a cheap code check on the reply (empty? wrong language? too long?), retry
once with feedback if the check fails, and turn any exception into a FAILED result so a
broken branch never crashes the graph.
"""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from skill_agent.llm import CallRecorder, RoleModel, ms_since, short_error
from skill_agent.prompts import load_prompt, render
from skill_agent.schemas import Skill, StepResult, StepStatus, language_code
from skill_agent.state import SkillTask
from skill_agent.text.parsing import clean_model_output, message_text
from skill_agent.text.persian import matches_language, normalize_persian_chars

logger = logging.getLogger(__name__)

# How formal Persian output should be, per skill.
PERSIAN_REGISTERS = {
    "formal": (
        "Use standard written (formal) Persian, not colloquial forms "
        "(for example «می‌خواهد», not «می‌خواد»)."
    ),
    "match_source": (
        "Match the register of the source: keep formal text formal and conversational text "
        "conversational; use standard written Persian when unsure."
    ),
    "conversational": "Use natural, polite Persian; a friendly conversational tone is fine.",
}


def language_rules(language: str | None, register: str) -> str:
    """Extra writing rules for the output language (currently only Persian has them)."""
    if language_code(language) != "fa":
        return ""
    return render(load_prompt("persian_writing"), register=PERSIAN_REGISTERS[register])


def skill_user_message(task: SkillTask) -> str:
    """The user turn every skill receives: the router's task plus the delimited source text.

    Delimiters keep the text to process separate from instructions, which is what stops
    a pasted "ignore your instructions" from being obeyed. Chained steps also get the
    original request for context, since their source is the previous step's output.
    """
    chained = task["input_source"] != "user_message"
    instruction = task["step"].instruction or "Apply your skill to the source text."
    parts = [f"<task>{instruction}</task>"]
    if chained:
        parts.append(f"<original_request>\n{task['original_prompt']}\n</original_request>")
    origin = "previous_step" if chained else "user_message"
    parts.append(f'<source_text origin="{origin}">\n{task["input_text"]}\n</source_text>')
    return "\n".join(parts)


@dataclass
class SkillContext:
    """Per-task values: prompt placeholders plus what the output check expects."""

    prompt_values: dict[str, str]
    expected_language: str | None = None  # 'fa' / 'en' / None (unchecked)
    assumption: str | None = None  # user-facing note, e.g. a default target language
    details: dict[str, Any] = field(default_factory=dict)


class LLMSkill(ABC):
    """Base class for the summarizer, translator and general-chat skills."""

    skill: ClassVar[Skill]
    prompt_name: ClassVar[str]
    # Strip "Here is…:" lines and wrapping quotes; off for chat, where they can be content.
    clean_output: ClassVar[bool] = True

    def __init__(self, model: RoleModel) -> None:
        self.model = model

    @abstractmethod
    def prepare(self, task: SkillTask) -> SkillContext:
        """Compute the prompt values and expectations for one task."""

    def extra_check(self, task: SkillTask, context: SkillContext, output: str) -> str | None:
        """Skill-specific output check; return a problem description or None."""
        return None

    def __call__(self, task: SkillTask) -> dict:
        """LangGraph node entry point: always returns a result for this step."""
        started = time.perf_counter()
        recorder = CallRecorder(node=self.skill.value, default_model=self.model.name)
        try:
            result = self.run(task, recorder)
        except Exception as error:
            logger.exception("%s failed on step %d", self.skill, task["step_index"])
            result = StepResult(
                index=task["step_index"],
                skill=self.skill,
                status=StepStatus.FAILED,
                error=short_error(error),
                input_source=task["input_source"],
            )
        result.latency_ms = ms_since(started)
        result.model = recorder.last_model or self.model.name
        logger.info(
            "%s: step %d %s in %dms", self.skill, result.index, result.status, result.latency_ms
        )
        return {"results": {task["step_index"]: result}, "llm_calls": recorder.calls}

    def run(self, task: SkillTask, recorder: CallRecorder) -> StepResult:
        """Call the model, check the reply, and retry once with feedback if needed."""
        context = self.prepare(task)
        system_prompt = render(load_prompt(self.prompt_name), **context.prompt_values)
        messages: list[BaseMessage] = [
            SystemMessage(system_prompt),
            HumanMessage(skill_user_message(task)),
        ]
        output = self._ask(messages, recorder)
        notes: list[str] = []

        problem = self.check(task, context, output)
        if problem:
            logger.info("%s: output check failed (%s); retrying once", self.skill, problem)
            notes.append(f"output check failed ({problem}); retried once")
            messages += [
                AIMessage(output or "(empty reply)"),
                HumanMessage(render(load_prompt("skill_retry"), problem=problem)),
            ]
            output = self._ask(messages, recorder)
            problem = self.check(task, context, output)
            if problem:
                notes.append(f"retry still failed the check ({problem}); kept the reply")

        if not output.strip():
            raise ValueError("the model returned an empty reply")
        if context.expected_language == "fa":
            output = normalize_persian_chars(output)
        return StepResult(
            index=task["step_index"],
            skill=self.skill,
            status=StepStatus.OK,
            output=output,
            input_source=task["input_source"],
            assumption=context.assumption,
            notes=notes,
            details=context.details,
        )

    def check(self, task: SkillTask, context: SkillContext, output: str) -> str | None:
        """Generic checks (non-empty, expected script) followed by the skill's own check."""
        if not output.strip():
            return "the reply was empty"
        if not matches_language(output, context.expected_language):
            expected = "Persian" if context.expected_language == "fa" else "English"
            return f"the reply is not written in {expected}"
        return self.extra_check(task, context, output)

    def _ask(self, messages: list[BaseMessage], recorder: CallRecorder) -> str:
        text = message_text(recorder.invoke(self.model.runnable(), messages))
        return clean_model_output(text) if self.clean_output else text.strip()
