"""Integration tests for the Typer CLI, with the graph built from scripted models."""

import json
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

import skill_agent.cli.app as cli
from fakes import fake, make_roles, plan_json, step, tool_call
from skill_agent.config import Settings
from skill_agent.graph import build_graph

runner = CliRunner()


@pytest.fixture
def settings(tmp_path, monkeypatch):
    """Settings with a dummy key and a log file inside the test's temp folder."""
    test_settings = Settings(
        _env_file=None, openrouter_api_key="sk-test", log_file=tmp_path / "agent.log"
    )
    monkeypatch.setattr(cli, "get_settings", lambda: test_settings)
    return test_settings


@pytest.fixture
def calculator_agent(settings, monkeypatch):
    """Patch the CLI to use a graph that answers one calculation per scripted reply."""

    def build(_settings):
        roles = make_roles(
            router=fake(*[plan_json(step("calculator")) for _ in range(5)], name="router-m"),
            calculator=fake(*[tool_call("6*7") for _ in range(5)], name="skill-m"),
        )
        return build_graph(roles)

    monkeypatch.setattr(cli, "build_agent", build)


def test_examples_and_graph_need_no_api_key(settings):
    examples = runner.invoke(cli.app, ["examples"])
    graph = runner.invoke(cli.app, ["graph"])

    assert examples.exit_code == 0 and "Try these" in examples.output
    assert graph.exit_code == 0 and "plan_guard" in graph.output


def test_ask_without_a_key_explains_how_to_fix_it(tmp_path, monkeypatch):
    monkeypatch.setattr(
        cli, "get_settings", lambda: Settings(_env_file=None, log_file=tmp_path / "a.log")
    )

    result = runner.invoke(cli.app, ["ask", "hello"])

    assert result.exit_code == 1
    assert "OPENROUTER_API_KEY" in result.output


def test_ask_with_trace_shows_every_stage(calculator_agent):
    result = runner.invoke(cli.app, ["ask", "What is 6 times 7?"])

    assert result.exit_code == 0, result.output
    for expected in ("Preprocess", "Router", "Plan guard", "Wave 1", "calculate → 42", "Answer"):
        assert expected in result.output
    assert "Run summary" in result.output and "router-m" in result.output


def test_ask_without_trace_prints_only_the_answer(calculator_agent):
    result = runner.invoke(cli.app, ["ask", "--no-trace", "What is 6 times 7?"])

    assert result.exit_code == 0
    assert "6×7 = 42" in result.output
    assert "Plan guard" not in result.output and "Run summary" not in result.output


def test_ask_json_output_is_machine_readable(calculator_agent):
    result = runner.invoke(cli.app, ["ask", "--json", "What is 6 times 7?"])

    state = json.loads(result.output)
    assert state["final_answer"] == "6×7 = **42**"
    assert state["plan"]["steps"][0]["skill"] == "calculator"


def test_ask_reads_the_prompt_text_from_a_file(calculator_agent, tmp_path):
    numbers = tmp_path / "numbers.txt"
    numbers.write_text("6 and 7", encoding="utf-8")

    result = runner.invoke(cli.app, ["ask", "--no-trace", "Multiply:", "--file", str(numbers)])

    assert result.exit_code == 0
    assert "42" in result.output


def test_ask_with_nothing_to_do(settings):
    result = runner.invoke(cli.app, ["ask"], input="")

    assert result.exit_code == 2
    assert "Nothing to do" in result.output


def test_chat_session_with_commands(calculator_agent):
    session = "/help\n/trace\nWhat is 6 times 7?\n/unknown\n/exit\n"

    result = runner.invoke(cli.app, ["chat"], input=session)

    assert result.exit_code == 0, result.output
    assert "Commands" in result.output
    assert "Trace is off." in result.output
    assert "6×7 = 42" in result.output
    assert "Unknown command /unknown" in result.output
    assert "Bye!" in result.output


def test_chat_paste_mode_sends_multiline_text(calculator_agent):
    session = "/paste\nWhat is\n6 times 7?\n/end\n/exit\n"

    result = runner.invoke(cli.app, ["chat", "--no-trace"], input=session)

    assert "6×7 = 42" in result.output


def test_running_without_a_command_starts_the_chat(calculator_agent):
    result = runner.invoke(cli.app, [], input="/exit\n")

    assert result.exit_code == 0
    assert "Each message is handled on its own" in result.output


def test_eval_command_writes_report_and_updates_readme(settings, tmp_path, monkeypatch):
    dataset = tmp_path / "eval" / "dataset.json"
    dataset.parent.mkdir()
    shutil.copy(Path(__file__).parents[2] / "eval" / "dataset.json", dataset)
    (tmp_path / "README.md").write_text(
        "<!-- EVAL-RESULTS:START -->\n<!-- EVAL-RESULTS:END -->\n", encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        cli,
        "build_models",
        lambda _settings: make_roles(router=fake(*[plan_json(step("summarizer"))] * 2)),
    )

    result = runner.invoke(cli.app, ["eval", "--limit", "2", "--delay", "0", "--update-readme"])

    assert result.exit_code == 0, result.output
    assert "en-summarize" in result.output and "Skill-detection accuracy" in result.output
    report = (tmp_path / "eval" / "REPORT.md").read_text(encoding="utf-8")
    assert "2/2 (100%)" in report  # both shipped cases are summarizer prompts
    assert "2/2 (100%)" in (tmp_path / "README.md").read_text(encoding="utf-8")


def test_eval_rejects_unknown_prompt_versions(settings):
    result = runner.invoke(cli.app, ["eval", "--prompt-version", "v7"])

    assert result.exit_code != 0


def test_ask_can_save_an_svg_screenshot(calculator_agent, tmp_path):
    svg = tmp_path / "shots" / "calc.svg"

    result = runner.invoke(cli.app, ["ask", "--save-svg", str(svg), "What is 6 times 7?"])

    assert result.exit_code == 0, result.output
    content = svg.read_text(encoding="utf-8")
    assert content.startswith("<svg") and "Answer" in content and "skill-agent" in content
    assert not cli.console.record  # recording does not leak into later commands


def test_screenshots_command_records_every_sample_and_updates_readme(
    settings, tmp_path, monkeypatch
):
    roles = make_roles(
        router=fake(*[plan_json(step("general_chat"))] * 4),
        general_chat=fake(*["Here you go."] * 4),
    )
    monkeypatch.setattr(cli, "build_agent", lambda _settings: build_graph(roles))
    (tmp_path / "README.md").write_text(
        "<!-- SCREENSHOTS:START -->\nplaceholder\n<!-- SCREENSHOTS:END -->\n", encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)

    result = runner.invoke(cli.app, ["screenshots", "--delay", "0", "--update-readme"])

    assert result.exit_code == 0, result.output
    shots = sorted(path.name for path in (tmp_path / "docs" / "screenshots").glob("*.svg"))
    assert shots == sorted(f"{name}.svg" for name, _, _ in cli.SCREENSHOT_EXAMPLES)
    readme = (tmp_path / "README.md").read_text(encoding="utf-8")
    assert "placeholder" not in readme
    assert (
        "![Calculator tool with Persian digits](docs/screenshots/calculator-persian.svg)" in readme
    )


def test_screenshots_do_not_reach_the_readme_when_a_run_fails(settings, tmp_path, monkeypatch):
    (tmp_path / "README.md").write_text(
        "<!-- SCREENSHOTS:START -->\nplaceholder\n<!-- SCREENSHOTS:END -->\n", encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)
    failing = [RuntimeError("Error code: 429 - Rate limit exceeded")] * 4
    monkeypatch.setattr(
        cli, "build_agent", lambda _s: build_graph(make_roles(router=fake(*failing)))
    )

    result = runner.invoke(cli.app, ["screenshots", "--delay", "0", "--update-readme"])

    assert "README not updated" in result.output
    assert "placeholder" in (tmp_path / "README.md").read_text(encoding="utf-8")
