"""Unit tests for the evaluation dataset, scoring, runner and report."""

from pathlib import Path

import pytest

from fakes import fake, make_roles, plan_json, step
from skill_agent.evaluation.dataset import (
    EvalCase,
    describe_expected,
    expected_signature,
    load_dataset,
    signature,
)
from skill_agent.evaluation.report import README_END, README_START, render_report, update_readme
from skill_agent.evaluation.runner import CaseResult, run_evaluation
from skill_agent.prompts import load_router_examples
from skill_agent.schemas import RoutePlan, Skill

DATASET = Path(__file__).parents[2] / "eval" / "dataset.json"


def case(case_id: str, prompt: str, steps: list[dict], **fields) -> EvalCase:
    return EvalCase.model_validate(
        {
            "id": case_id,
            "category": "clear",
            "language": "en",
            "prompt": prompt,
            "expected": {"steps": steps, **fields},
        }
    )


def plan(*steps: dict, **fields) -> RoutePlan:
    return RoutePlan.model_validate({"steps": list(steps), **fields})


class TestDataset:
    def test_shipped_dataset_matches_the_brief(self):
        cases = load_dataset(DATASET)

        assert 10 <= len(cases) <= 15
        assert {c.category for c in cases} == {"clear", "multi", "ambiguous", "edge", "no_match"}
        assert sum(c.language != "en" for c in cases) >= 5  # Persian or mixed
        assert any(len(c.expected.steps) == 2 for c in cases)

    def test_dataset_prompts_are_not_copied_from_the_few_shot_examples(self):
        few_shot = {example["input"] for example in load_router_examples()}

        assert not few_shot & {c.prompt for c in load_dataset(DATASET)}

    def test_duplicate_ids_are_rejected(self, tmp_path):
        path = tmp_path / "dup.json"
        item = '{"id": "a", "category": "clear", "language": "en", "prompt": "x", '
        item += '"expected": {"steps": [{"skill": "calculator"}]}}'
        path.write_text(f"[{item}, {item}]", encoding="utf-8")

        with pytest.raises(ValueError, match="duplicate"):
            load_dataset(path)


class TestScoring:
    def test_independent_steps_ignore_order_but_chains_do_not(self):
        calc, chat = Skill.CALCULATOR, Skill.GENERAL_CHAT
        summ, trans = Skill.SUMMARIZER, Skill.TRANSLATOR

        assert signature([(calc, None), (chat, None)]) == signature([(chat, None), (calc, None)])
        assert signature([(summ, None), (trans, 1)]) != signature([(trans, None), (summ, 1)])

    def test_exact_and_skill_set_match(self):
        chain = case("c", "p", [{"skill": "summarizer"}, {"skill": "translator", "depends_on": 1}])
        independent = plan({"skill": "summarizer"}, {"skill": "translator"})
        correct = plan({"skill": "summarizer"}, {"skill": "translator", "depends_on": 1})

        assert CaseResult(chain, correct).exact_match
        loose = CaseResult(chain, independent)
        assert not loose.exact_match and loose.skills_match
        assert not CaseResult(chain, None).skills_match

    def test_clarification_decision_is_part_of_the_exact_match(self):
        missing = case("m", "p", [{"skill": "summarizer"}], missing_input="text")

        assert CaseResult(missing, plan({"skill": "summarizer"}, missing_input="text")).exact_match
        assert not CaseResult(missing, plan({"skill": "summarizer"})).exact_match

    def test_descriptions(self):
        chain = case("c", "p", [{"skill": "summarizer"}, {"skill": "translator", "depends_on": 1}])

        assert describe_expected(chain) == "summarizer → translator"
        assert expected_signature(chain) == (("summarizer", None), ("translator", "summarizer"))


def scripted_router(answers: dict[str, str]):
    """Router reply chosen by which prompt the router receives."""

    def respond(messages):
        text = messages[-1].content
        return next(reply for prompt, reply in answers.items() if prompt in text)

    return respond


def test_run_evaluation_scores_each_case():
    cases = [
        case("calc", "What is 2 + 2?", [{"skill": "calculator"}]),
        case("chat", "Who wrote Hamlet?", [{"skill": "general_chat"}]),
    ]
    answers = {
        "What is 2 + 2?": plan_json(step("calculator")),
        "Who wrote Hamlet?": plan_json(step("translator", target_language="Persian")),
    }
    roles = make_roles(router=fake(*[scripted_router(answers)] * 2, name="small"))
    seen = []

    run = run_evaluation(roles, cases, delay_s=0, on_result=seen.append)

    assert [r.exact_match for r in run.results] == [True, False]
    assert str(run.exact) == "1/2 (50%)"
    assert run.router_model == "small"
    assert len(seen) == 2
    precision, recall = run.per_skill()[Skill.TRANSLATOR]
    assert (precision, recall) == (0.0, 0.0)


def test_run_without_escalation_scores_the_routers_own_plan():
    cases = [case("story", "Tell me a story", [{"skill": "general_chat"}])]
    roles = make_roles(router=fake(plan_json(step("general_chat"), confidence=0.2)))

    run = run_evaluation(roles, cases, escalation=False, delay_s=0)

    assert run.results[0].exact_match
    assert not run.results[0].escalated


def test_run_stops_early_when_the_provider_refuses():
    cases = [case("a", "one", [{"skill": "general_chat"}]), case("b", "two", [])]
    roles = make_roles(router=fake(RuntimeError("Error code: 429 - Rate limit exceeded")))

    run = run_evaluation(roles, cases, delay_s=0)

    assert len(run.results) == 1
    assert "provider unavailable" in run.stopped_early


def test_report_and_readme_block(tmp_path):
    cases = [case("calc", "What is 2 + 2?", [{"skill": "calculator"}])]
    roles = make_roles(router=fake(plan_json(step("calculator"))))
    run = run_evaluation(roles, cases, delay_s=0)
    readme = tmp_path / "README.md"
    readme.write_text(f"# Title\n{README_START}\nold\n{README_END}\nrest\n", encoding="utf-8")

    report = render_report([run], Path("eval/dataset.json"), 1)
    updated = update_readme(readme, [run], Path("eval/REPORT.md"))

    assert "| prompt v2, escalation on | 1/1 (100%) |" in report
    assert "| `calc` | en | clear | calculator | calculator | ✅ | ✅ |" in report
    assert updated
    text = readme.read_text(encoding="utf-8")
    assert "old" not in text and "1/1 (100%)" in text and text.endswith("rest\n")


def test_update_readme_without_markers_changes_nothing(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text("# No markers\n", encoding="utf-8")

    assert not update_readme(readme, [], Path("r.md"))
    assert readme.read_text(encoding="utf-8") == "# No markers\n"
