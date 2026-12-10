"""Wave dispatcher: runs the plan's steps in dependency order.

Every time it runs, the dispatcher starts all steps whose dependency is finished, in
parallel, using LangGraph's `Send`. The plan's `depends_on` fields decide everything:

- two independent steps form one wave of two branches running at the same time;
- a chain (step 2 uses step 1's output) becomes two waves of one step each.

Each skill node returns to the dispatcher, which starts the next wave or, when nothing
is left, hands over to the finalizer. There is no separate "parallel vs sequential" mode
that could contradict the dependencies.
"""

from __future__ import annotations

import logging

from langgraph.types import Send

from skill_agent.schemas import RoutePlan, Skill, StepResult, StepStatus
from skill_agent.state import AgentState, SkillTask

logger = logging.getLogger(__name__)

# Graph node name for each skill.
SKILL_NODES: dict[Skill, str] = {skill: skill.value for skill in Skill}


def ready_steps(plan: RoutePlan, results: dict[int, StepResult]) -> list[int]:
    """1-based indices of steps not yet run whose dependency (if any) succeeded."""
    ready = []
    for index, step in enumerate(plan.steps, start=1):
        if index in results:
            continue
        dependency = step.depends_on
        if dependency is None or (dependency in results and results[dependency].ok):
            ready.append(index)
    return ready


def blocked_steps(plan: RoutePlan, results: dict[int, StepResult]) -> dict[int, StepResult]:
    """SKIPPED results for steps whose dependency finished without success."""
    skipped = {}
    for index, step in enumerate(plan.steps, start=1):
        dependency = step.depends_on
        if index in results or dependency is None or dependency not in results:
            continue
        if not results[dependency].ok:
            skipped[index] = StepResult(
                index=index,
                skill=step.skill,
                status=StepStatus.SKIPPED,
                error=f"step {dependency} did not succeed",
                input_source=f"step_{dependency}",
            )
    return skipped


def build_task(state: AgentState, index: int) -> SkillTask:
    """Payload for one skill node: its step, its input and the original prompt."""
    plan = state["plan"]
    step = plan.steps[index - 1]
    if step.depends_on is None:
        input_text, source = state["preprocessed"].normalized, "user_message"
    else:
        input_text = state["results"][step.depends_on].output
        source = f"step_{step.depends_on}"
    return SkillTask(
        step_index=index,
        step=step,
        input_text=input_text,
        input_source=source,
        original_prompt=state["preprocessed"].normalized,
        reply_language=plan.reply_language or "English",
    )


def dispatcher_node(state: AgentState) -> dict:
    """Mark blocked steps as skipped and record which steps the next wave starts."""
    results = state.get("results", {})
    skipped = blocked_steps(state["plan"], results)
    ready = ready_steps(state["plan"], {**results, **skipped})
    update: dict = {}
    if skipped:
        logger.warning("dispatcher: skipping steps %s (dependency failed)", sorted(skipped))
        update["results"] = skipped
    if ready:
        logger.info("dispatcher: wave %d starts steps %s", len(state.get("waves", [])) + 1, ready)
        update["waves"] = [ready]
    return update


def schedule_steps(state: AgentState) -> list[Send] | str:
    """Conditional edge: one `Send` per ready step, or the finalizer when all are done."""
    ready = ready_steps(state["plan"], state.get("results", {}))
    if not ready:
        return "finalizer"
    plan = state["plan"]
    return [Send(SKILL_NODES[plan.steps[i - 1].skill], build_task(state, i)) for i in ready]
