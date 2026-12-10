"""Opt-in smoke tests against the real OpenRouter API.

Run with `pytest -m live`. They need OPENROUTER_API_KEY (in .env or the environment)
and use about five free-tier requests in total.
"""

import pytest

from skill_agent.config import MissingApiKeyError, Settings
from skill_agent.graph import build_graph
from skill_agent.llm import ModelRoles
from skill_agent.schemas import Skill
from skill_agent.text.persian import matches_language

pytestmark = pytest.mark.live


@pytest.fixture(scope="module")
def graph():
    try:
        models = ModelRoles.from_settings(Settings())
    except MissingApiKeyError:
        pytest.skip("OPENROUTER_API_KEY is not set")
    return build_graph(models)


def test_persian_calculation_uses_the_tool(graph):
    state = graph.invoke({"user_input": "۱۲ ضربدر ۳۵ منهای ۴۰ چند میشه؟"})

    assert state["plan"].skills == [Skill.CALCULATOR]
    assert "۳۸۰" in state["final_answer"]


def test_translation_into_persian(graph):
    state = graph.invoke({"user_input": "Translate into Persian: Good morning, my friend."})

    assert Skill.TRANSLATOR in state["plan"].skills
    assert matches_language(state["final_answer"], "fa")
