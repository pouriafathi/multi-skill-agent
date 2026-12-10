"""LangGraph state definitions.

`AgentState` is the shared state of the main graph. Keys that parallel skill branches
write to (`results`, `llm_calls`) use reducers, so two branches finishing in the same
step merge their updates instead of raising a conflict.
"""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from skill_agent.schemas import (
    GuardReport,
    LLMCall,
    PlanStep,
    PreprocessResult,
    RouteAttempt,
    RoutePlan,
    StepResult,
)


def merge_results(
    left: dict[int, StepResult] | None, right: dict[int, StepResult] | None
) -> dict[int, StepResult]:
    """Reducer for `results`: each branch adds the result for its own step index."""
    return {**(left or {}), **(right or {})}


class AgentState(TypedDict, total=False):
    """State shared by every node of the main graph."""

    user_input: str
    preprocessed: PreprocessResult
    route_attempts: Annotated[list[RouteAttempt], operator.add]
    escalated: bool
    plan: RoutePlan
    guard: GuardReport
    results: Annotated[dict[int, StepResult], merge_results]
    waves: Annotated[list[list[int]], operator.add]  # step indices started together
    llm_calls: Annotated[list[LLMCall], operator.add]
    final_answer: str


class SkillTask(TypedDict):
    """Payload the dispatcher sends (via LangGraph `Send`) to a skill node."""

    step_index: int
    step: PlanStep
    input_text: str  # the user's message, or the output of the step this one depends on
    input_source: str  # "user_message" or "step_<n>"
    original_prompt: str  # always passed, as the brief requires
    reply_language: str
