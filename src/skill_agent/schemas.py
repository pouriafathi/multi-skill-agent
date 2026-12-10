"""Pydantic models shared across the graph.

The most important one is `RoutePlan`: the router's raw JSON is validated here, so
everything after the routing step can trust that a plan has one or two steps, known
skill names and dependencies that point backwards.
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MAX_STEPS = 2  # the brief caps simultaneous skills at two


class Skill(str, Enum):
    """The four skills the agent can run."""

    SUMMARIZER = "summarizer"
    TRANSLATOR = "translator"
    CALCULATOR = "calculator"
    GENERAL_CHAT = "general_chat"

    def __str__(self) -> str:
        return self.value


class MissingInput(str, Enum):
    """What the user forgot to include, when a skill cannot run without it."""

    TEXT = "text"
    EXPRESSION = "expression"

    def __str__(self) -> str:
        return self.value


# Small models sometimes answer with a verb or a spaced label instead of the exact name.
_SKILL_ALIASES: dict[str, str] = {
    "summarize": "summarizer",
    "summary": "summarizer",
    "summarization": "summarizer",
    "summariser": "summarizer",
    "translate": "translator",
    "translation": "translator",
    "calculate": "calculator",
    "calculation": "calculator",
    "calc": "calculator",
    "math": "calculator",
    "general chat": "general_chat",
    "chat": "general_chat",
    "general": "general_chat",
    "small talk": "general_chat",
    "conversation": "general_chat",
}

_LANGUAGE_ALIASES: dict[str, str] = {
    "fa": "Persian",
    "fa-ir": "Persian",
    "farsi": "Persian",
    "persian": "Persian",
    "فارسی": "Persian",
    "en": "English",
    "eng": "English",
    "english": "English",
    "انگلیسی": "English",
}
_NULL_WORDS = {"", "null", "none", "n/a", "unknown"}


def canonical_language(value: str | None) -> str | None:
    """Map codes and aliases to one display name ("fa" -> "Persian"); None for empty values."""
    if value is None:
        return None
    cleaned = value.strip()
    if cleaned.lower() in _NULL_WORDS:
        return None
    return _LANGUAGE_ALIASES.get(cleaned.lower(), cleaned[:1].upper() + cleaned[1:])


def language_code(name: str | None) -> str | None:
    """Return 'fa' or 'en' for the two languages we can check by script, else None."""
    return {"Persian": "fa", "English": "en"}.get(canonical_language(name) or "")


def _is_null(value: Any) -> bool:
    return value is None or (isinstance(value, str) and value.strip().lower() in _NULL_WORDS)


# --- Preprocessing --------------------------------------------------------------------------


class PreprocessResult(BaseModel):
    """Output of the deterministic preprocessing node."""

    original: str
    normalized: str
    language: str  # fa | en | mixed | unknown (script of the whole prompt)
    request_language: str  # best guess of the language the request itself is written in
    normalization_steps: list[str] = Field(default_factory=list)
    word_count: int
    char_count: int
    persian_ratio: float
    has_digits: bool
    has_math_symbols: bool
    has_number_words: bool

    @property
    def looks_numeric(self) -> bool:
        """True if the prompt contains anything a calculator could use."""
        return self.has_digits or self.has_number_words


# --- Routing ----------------------------------------------------------------------------------


class PlanStep(BaseModel):
    """One skill invocation in the plan."""

    model_config = ConfigDict(extra="ignore")

    skill: Skill
    instruction: str = Field(default="", description="Short English imperative for the skill.")
    depends_on: int | None = Field(
        default=None, description="1-based index of the step whose output is this step's input."
    )
    target_language: str | None = Field(
        default=None, description="Translator only: the language to translate into."
    )

    @field_validator("skill", mode="before")
    @classmethod
    def _normalize_skill(cls, value: Any) -> Any:
        if not isinstance(value, str):
            return value
        key = " ".join(value.strip().lower().replace("_", " ").replace("-", " ").split())
        return _SKILL_ALIASES.get(key, key.replace(" ", "_"))

    @field_validator("instruction", mode="before")
    @classmethod
    def _clean_instruction(cls, value: Any) -> Any:
        return "" if value is None else str(value).strip()

    @field_validator("depends_on", mode="before")
    @classmethod
    def _zero_means_no_dependency(cls, value: Any) -> Any:
        return None if _is_null(value) or value in (0, "0") else value

    @field_validator("target_language", mode="before")
    @classmethod
    def _clean_target_language(cls, value: Any) -> Any:
        return canonical_language(value) if isinstance(value, str) else value


class RoutePlan(BaseModel):
    """Validated output of the routing node: which skills run, in which order."""

    model_config = ConfigDict(extra="ignore")

    reasoning: str = ""
    steps: list[PlanStep] = Field(default_factory=list)
    missing_input: MissingInput | None = None
    reply_language: str | None = None
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    # Set by validation, never by the model: steps beyond MAX_STEPS that will not run.
    dropped_steps: list[PlanStep] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _ignore_model_supplied_internal_fields(cls, data: Any) -> Any:
        if isinstance(data, dict) and "dropped_steps" in data:
            data = {key: value for key, value in data.items() if key != "dropped_steps"}
        return data

    @field_validator("missing_input", mode="before")
    @classmethod
    def _clean_missing_input(cls, value: Any) -> Any:
        return None if _is_null(value) or value is False else value

    @field_validator("reply_language", mode="before")
    @classmethod
    def _clean_reply_language(cls, value: Any) -> Any:
        return canonical_language(value) if isinstance(value, str) else value

    @field_validator("confidence", mode="before")
    @classmethod
    def _coerce_confidence(cls, value: Any) -> float:
        """Accept 0.85, "0.85", 85 (percent) or words; clamp into [0, 1]."""
        words = {"high": 0.9, "medium": 0.6, "low": 0.3}
        if isinstance(value, str) and value.strip().lower() in words:
            return words[value.strip().lower()]
        try:
            number = float(value)
        except (TypeError, ValueError):
            return 0.5
        if 1 < number <= 100:
            number /= 100
        return min(max(number, 0.0), 1.0)

    @model_validator(mode="after")
    def _check_steps(self) -> RoutePlan:
        unique: list[PlanStep] = []
        for step in self.steps:
            if step not in unique:  # exact duplicates add nothing
                unique.append(step)
        self.steps, self.dropped_steps = unique[:MAX_STEPS], unique[MAX_STEPS:]

        for position, step in enumerate(self.steps, start=1):
            if step.depends_on is not None and not 1 <= step.depends_on < position:
                raise ValueError(
                    f"step {position} ({step.skill}) depends on step {step.depends_on}; "
                    "a step can only use the output of an earlier step"
                )
        if not self.steps and self.missing_input is None:
            raise ValueError("the plan must contain at least one step")
        return self

    @property
    def skills(self) -> list[Skill]:
        return [step.skill for step in self.steps]

    @property
    def is_chain(self) -> bool:
        """True if any step consumes the output of another step."""
        return any(step.depends_on is not None for step in self.steps)


class RouteAttempt(BaseModel):
    """One routing attempt, by the router or by the escalation model."""

    stage: str  # "router" | "escalation"
    model: str
    plan: RoutePlan | None = None
    error: str | None = None
    raw_output: str = ""
    repaired: bool = False  # the JSON needed one repair round
    latency_ms: int = 0
    # The provider refused the call (rate limit, bad key, no connection): every model
    # behind the same API key would fail too, so there is no point in escalating.
    provider_error: bool = False


class GuardAction(str, Enum):
    """What the plan guard decided to do next."""

    DISPATCH = "dispatch"
    ESCALATE = "escalate"
    CLARIFY = "clarify"
    ABORT = "abort"  # the model provider is unavailable; stop without more calls

    def __str__(self) -> str:
        return self.value


class GuardReport(BaseModel):
    """The plan guard's decision plus the reasons behind it (shown in the trace)."""

    action: GuardAction
    flags: list[str] = Field(default_factory=list)
    plan_source: str = "router"  # "router" | "escalation" | "fallback"
    fallback_used: bool = False


# --- Execution ------------------------------------------------------------------------------


class StepStatus(str, Enum):
    OK = "ok"
    FAILED = "failed"
    SKIPPED = "skipped"

    def __str__(self) -> str:
        return self.value


class StepResult(BaseModel):
    """What one skill execution produced, or why it did not."""

    index: int
    skill: Skill
    status: StepStatus
    output: str = ""
    error: str | None = None
    input_source: str = "user_message"  # "user_message" or "step_<n>"
    model: str | None = None
    latency_ms: int = 0
    assumption: str | None = None  # shown to the user, e.g. a default target language
    notes: list[str] = Field(default_factory=list)  # trace-only: retries, failed checks
    details: dict[str, Any] = Field(default_factory=dict)  # skill-specific, e.g. expression

    @property
    def ok(self) -> bool:
        return self.status is StepStatus.OK


class LLMCall(BaseModel):
    """One chat-model request, recorded for the trace and the evaluation report."""

    node: str
    model: str
    latency_ms: int
    ok: bool
    error: str | None = None
