"""Evaluation cases and how a predicted plan is compared with the expected one."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from skill_agent.schemas import MissingInput, RoutePlan, Skill

Category = Literal["clear", "multi", "ambiguous", "edge", "no_match"]
# A plan reduced to what matters for routing: (skill, skill it depends on).
PlanSignature = tuple[tuple[str, str | None], ...]


class ExpectedStep(BaseModel):
    skill: Skill
    depends_on: int | None = None


class ExpectedPlan(BaseModel):
    steps: list[ExpectedStep]
    missing_input: MissingInput | None = None


class EvalCase(BaseModel):
    id: str
    category: Category
    language: Literal["fa", "en", "mixed"]
    prompt: str
    expected: ExpectedPlan
    note: str = ""


def load_dataset(path: Path) -> list[EvalCase]:
    """Read and validate the JSON dataset."""
    cases = [EvalCase.model_validate(item) for item in json.loads(path.read_text("utf-8"))]
    ids = [case.id for case in cases]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate case ids in {path}")
    return cases


def signature(steps: list[tuple[Skill, int | None]]) -> PlanSignature:
    """Order-insensitive for independent steps, order-aware for chains.

    Dependencies are written as the skill they depend on, so [calculator, general_chat]
    equals [general_chat, calculator], but summarizer→translator differs from
    translator→summarizer.
    """
    skills = [skill for skill, _ in steps]
    pairs = [
        (skill.value, skills[depends_on - 1].value if depends_on else None)
        for skill, depends_on in steps
    ]
    return tuple(sorted(pairs, key=lambda pair: (pair[0], pair[1] or "")))


def expected_signature(case: EvalCase) -> PlanSignature:
    return signature([(step.skill, step.depends_on) for step in case.expected.steps])


def predicted_signature(plan: RoutePlan) -> PlanSignature:
    return signature([(step.skill, step.depends_on) for step in plan.steps])


def describe_steps(steps: list[tuple[Skill, int | None]], missing: MissingInput | None) -> str:
    """Short human-readable plan: 'summarizer → translator', 'calculator + general_chat'."""
    if not steps:
        text = "—"
    elif any(depends_on for _, depends_on in steps):
        text = " → ".join(skill.value for skill, _ in steps)
    else:
        text = " + ".join(skill.value for skill, _ in steps)
    return f"{text} (missing {missing.value})" if missing else text


def describe_expected(case: EvalCase) -> str:
    steps = [(step.skill, step.depends_on) for step in case.expected.steps]
    return describe_steps(steps, case.expected.missing_input)


def describe_plan(plan: RoutePlan | None) -> str:
    if plan is None:
        return "no plan"
    return describe_steps([(s.skill, s.depends_on) for s in plan.steps], plan.missing_input)


class Metric(BaseModel):
    """Correct-out-of-total pair with a percentage helper for the report."""

    correct: int = 0
    total: int = 0

    @property
    def percent(self) -> float:
        return 100 * self.correct / self.total if self.total else 0.0

    def __str__(self) -> str:
        return f"{self.correct}/{self.total} ({self.percent:.0f}%)"
