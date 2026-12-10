"""Unit tests for the routing plan schema and its validators."""

import pytest
from pydantic import ValidationError

from skill_agent.schemas import (
    MissingInput,
    PlanStep,
    RoutePlan,
    Skill,
    canonical_language,
    language_code,
)


def step(skill: str, depends_on=None, **extra) -> dict:
    return {"skill": skill, "instruction": f"do {skill}", "depends_on": depends_on, **extra}


class TestPlanStep:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("summarizer", Skill.SUMMARIZER),
            ("Summarize", Skill.SUMMARIZER),
            ("TRANSLATION", Skill.TRANSLATOR),
            ("calc", Skill.CALCULATOR),
            ("general chat", Skill.GENERAL_CHAT),
            ("General-Chat", Skill.GENERAL_CHAT),
        ],
    )
    def test_skill_aliases(self, raw, expected):
        assert PlanStep(skill=raw).skill is expected

    def test_unknown_skill_is_rejected(self):
        with pytest.raises(ValidationError):
            PlanStep(skill="web_search")

    @pytest.mark.parametrize("value", [None, 0, "0", "null", ""])
    def test_empty_dependency_values_mean_none(self, value):
        assert PlanStep(skill="translator", depends_on=value).depends_on is None

    def test_target_language_is_canonicalized(self):
        assert PlanStep(skill="translator", target_language="fa").target_language == "Persian"


class TestRoutePlan:
    def test_valid_chain(self):
        plan = RoutePlan.model_validate(
            {"steps": [step("summarizer"), step("translator", 1)], "reply_language": "en"}
        )

        assert plan.skills == [Skill.SUMMARIZER, Skill.TRANSLATOR]
        assert plan.is_chain
        assert plan.reply_language == "English"

    def test_more_than_two_steps_are_capped_and_recorded(self):
        plan = RoutePlan.model_validate(
            {"steps": [step("summarizer"), step("translator"), step("calculator")]}
        )

        assert plan.skills == [Skill.SUMMARIZER, Skill.TRANSLATOR]
        assert [s.skill for s in plan.dropped_steps] == [Skill.CALCULATOR]

    def test_model_cannot_set_dropped_steps(self):
        plan = RoutePlan.model_validate(
            {"steps": [step("calculator")], "dropped_steps": [step("translator")]}
        )

        assert plan.dropped_steps == []

    def test_exact_duplicates_are_removed(self):
        plan = RoutePlan.model_validate({"steps": [step("calculator"), step("calculator")]})

        assert plan.skills == [Skill.CALCULATOR]

    @pytest.mark.parametrize(
        "steps",
        [
            [step("summarizer", 1)],  # depends on itself
            [step("summarizer", 2), step("translator")],  # depends on a later step
        ],
    )
    def test_dependencies_must_point_backwards(self, steps):
        with pytest.raises(ValidationError, match="earlier step"):
            RoutePlan.model_validate({"steps": steps})

    def test_empty_plan_is_invalid_unless_input_is_missing(self):
        with pytest.raises(ValidationError, match="at least one step"):
            RoutePlan.model_validate({"steps": []})

        plan = RoutePlan.model_validate({"steps": [], "missing_input": "text"})
        assert plan.missing_input is MissingInput.TEXT

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [(0.8, 0.8), ("0.7", 0.7), (85, 0.85), ("high", 0.9), ("??", 0.5), (-2, 0.0)],
    )
    def test_confidence_is_coerced(self, raw, expected):
        plan = RoutePlan.model_validate({"steps": [step("calculator")], "confidence": raw})

        assert plan.confidence == pytest.approx(expected)

    def test_extra_keys_are_ignored(self):
        plan = RoutePlan.model_validate({"steps": [step("calculator")], "mood": "happy"})

        assert plan.skills == [Skill.CALCULATOR]


@pytest.mark.parametrize(
    ("value", "canonical", "code"),
    [
        ("fa", "Persian", "fa"),
        ("Farsi", "Persian", "fa"),
        ("english", "English", "en"),
        ("french", "French", None),
        ("null", None, None),
    ],
)
def test_language_helpers(value, canonical, code):
    assert canonical_language(value) == canonical
    assert language_code(value) == code
