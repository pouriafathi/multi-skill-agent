"""Runs the dataset through the routing-only graph and scores skill detection."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone

from skill_agent.evaluation.dataset import (
    EvalCase,
    Metric,
    expected_signature,
    predicted_signature,
)
from skill_agent.graph import build_routing_graph
from skill_agent.llm import ModelRoles, ms_since, short_error
from skill_agent.schemas import GuardAction, RoutePlan, Skill

logger = logging.getLogger(__name__)


@dataclass
class CaseResult:
    """Outcome of one evaluation case."""

    case: EvalCase
    plan: RoutePlan | None
    escalated: bool = False
    llm_calls: int = 0
    latency_ms: int = 0
    error: str | None = None

    @property
    def exact_match(self) -> bool:
        """Same skills, same dependency structure and same missing-input decision."""
        if self.plan is None:
            return False
        return (
            predicted_signature(self.plan) == expected_signature(self.case)
            and self.plan.missing_input == self.case.expected.missing_input
        )

    @property
    def skills_match(self) -> bool:
        """Same set of skills, ignoring order, dependencies and clarification."""
        if self.plan is None:
            return False
        return set(self.plan.skills) == {step.skill for step in self.case.expected.steps}


@dataclass
class EvalRun:
    """All case results of one configuration (prompt version, escalation on/off)."""

    prompt_version: str
    escalation: bool
    router_model: str
    escalation_model: str
    results: list[CaseResult] = field(default_factory=list)
    started_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    )
    stopped_early: str | None = None

    @property
    def label(self) -> str:
        return f"prompt {self.prompt_version}, escalation {'on' if self.escalation else 'off'}"

    def metric(self, predicate: Callable[[CaseResult], bool], subset=None) -> Metric:
        results = [r for r in self.results if subset is None or subset(r)]
        return Metric(correct=sum(predicate(r) for r in results), total=len(results))

    @property
    def exact(self) -> Metric:
        return self.metric(lambda r: r.exact_match)

    @property
    def skills(self) -> Metric:
        return self.metric(lambda r: r.skills_match)

    def per_skill(self) -> dict[Skill, tuple[float, float]]:
        """Precision and recall of each skill across the cases (multi-label)."""
        scores = {}
        for skill in Skill:
            true_pos = false_pos = false_neg = 0
            for result in self.results:
                expected = skill in {step.skill for step in result.case.expected.steps}
                predicted = result.plan is not None and skill in result.plan.skills
                true_pos += expected and predicted
                false_pos += predicted and not expected
                false_neg += expected and not predicted
            precision = true_pos / (true_pos + false_pos) if true_pos + false_pos else 0.0
            recall = true_pos / (true_pos + false_neg) if true_pos + false_neg else 0.0
            scores[skill] = (precision, recall)
        return scores


def evaluate_case(graph, case: EvalCase) -> tuple[CaseResult, bool]:
    """Run one case; also report whether the provider refused the call (stop signal)."""
    started = time.perf_counter()
    try:
        state = graph.invoke({"user_input": case.prompt})
    except Exception as error:  # a crash in one case must not lose the whole run
        logger.exception("evaluation case %s crashed", case.id)
        return CaseResult(case, None, error=short_error(error), latency_ms=ms_since(started)), False

    attempts = state.get("route_attempts", [])
    guard = state.get("guard")
    aborted = guard is not None and guard.action is GuardAction.ABORT
    # With escalation off, a flagged plan never reaches state["plan"]; score the router's own.
    router_plan = next((attempt.plan for attempt in reversed(attempts) if attempt.plan), None)
    plan = None if aborted else (state.get("plan") or router_plan)
    result = CaseResult(
        case=case,
        plan=plan,
        escalated=state.get("escalated", False),
        llm_calls=len(state.get("llm_calls", [])),
        latency_ms=ms_since(started),
        error=attempts[-1].error if attempts and plan is None else None,
    )
    return result, aborted


def run_evaluation(
    models: ModelRoles,
    cases: list[EvalCase],
    *,
    prompt_version: str = "v2",
    escalation: bool = True,
    delay_s: float = 4.0,
    on_result: Callable[[CaseResult], None] | None = None,
) -> EvalRun:
    """Evaluate skill detection on `cases`.

    Args:
        models: models for the router and escalation roles (skills are not called).
        cases: labelled prompts.
        prompt_version: router prompt to evaluate ("v1" baseline or "v2" final).
        escalation: include the plan guard's escalation step, as in production.
        delay_s: pause between cases; the free tier allows about 20 requests a minute.
        on_result: callback after each case (the CLI prints progress with it).
    """
    graph = build_routing_graph(models, prompt_version=prompt_version, escalation=escalation)
    run = EvalRun(
        prompt_version=prompt_version,
        escalation=escalation,
        router_model=models.router.name,
        escalation_model=models.escalation.name,
    )
    for position, case in enumerate(cases):
        if position and delay_s > 0:
            time.sleep(delay_s)
        result, aborted = evaluate_case(graph, case)
        run.results.append(result)
        if on_result:
            on_result(result)
        if aborted:
            # Rate limit or key problem: the remaining cases would fail the same way.
            run.stopped_early = f"provider unavailable at case '{case.id}': {result.error}"
            logger.warning("evaluation stopped early: %s", run.stopped_early)
            break
    return run
