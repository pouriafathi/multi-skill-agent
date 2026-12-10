"""Unit tests for the summarizer, translator and general-chat skills."""

import pytest

from fakes import fake
from skill_agent.llm import RoleModel
from skill_agent.schemas import PlanStep, Skill, StepStatus
from skill_agent.skills import GeneralChatSkill, SummarizerSkill, TranslatorSkill
from skill_agent.skills.base import language_rules, skill_user_message
from skill_agent.skills.summarizer import summary_length_hint
from skill_agent.skills.translator import default_target_language

LONG_ENGLISH_TEXT = " ".join(["The committee reviewed the annual budget in detail."] * 8)


def make_task(
    skill: Skill,
    text: str,
    *,
    instruction: str = "",
    reply_language: str = "English",
    source: str = "user_message",
    target_language: str | None = None,
    original: str | None = None,
) -> dict:
    return {
        "step_index": 1,
        "step": PlanStep(skill=skill, instruction=instruction, target_language=target_language),
        "input_text": text,
        "input_source": source,
        "original_prompt": original or text,
        "reply_language": reply_language,
    }


def run(skill_class, model, task):
    update = skill_class(RoleModel(model))(task)
    return update["results"][1], update["llm_calls"]


class TestSharedPromptParts:
    def test_user_message_for_a_direct_step(self):
        message = skill_user_message(
            make_task(Skill.SUMMARIZER, "Summarize: text", instruction="Summarize the text")
        )

        assert "<task>Summarize the text</task>" in message
        assert '<source_text origin="user_message">\nSummarize: text\n</source_text>' in message
        assert "<original_request>" not in message

    def test_user_message_for_a_chained_step_includes_the_original_request(self):
        message = skill_user_message(
            make_task(Skill.TRANSLATOR, "the summary", source="step_1", original="orig request")
        )

        assert '<source_text origin="previous_step">' in message
        assert "<original_request>\norig request\n</original_request>" in message

    def test_persian_rules_only_for_persian_output(self):
        rules = language_rules("Persian", "formal")

        assert "نیم‌فاصله" in rules and "formal" in rules
        assert language_rules("English", "formal") == ""

    @pytest.mark.parametrize(
        ("words", "expected"),
        [
            (30, "one or two"),
            (100, "two to four"),
            (500, "paragraph, or up to five"),
            (900, "seven"),
        ],
    )
    def test_summary_length_hint(self, words, expected):
        assert expected in summary_length_hint(words)


class TestSummarizer:
    def test_cleans_the_preamble_and_records_the_call(self):
        model = fake("Here is the summary:\nThe budget passed.", name="gemma-31b")

        result, calls = run(SummarizerSkill, model, make_task(Skill.SUMMARIZER, LONG_ENGLISH_TEXT))

        assert result.status is StepStatus.OK
        assert result.output == "The budget passed."
        assert result.model == "gemma-31b"
        assert len(calls) == 1
        system_prompt = model.calls[0][0].content
        assert "Write the summary in English" in system_prompt
        assert "two to four sentences" in system_prompt

    def test_wrong_language_triggers_one_retry_and_persian_cleanup(self):
        def second_reply(messages):
            assert "not written in Persian" in messages[-1].content
            return "بودجه تصويب شد."  # Arabic yeh, should be normalized

        model = fake("The budget passed.", second_reply)
        task = make_task(Skill.SUMMARIZER, LONG_ENGLISH_TEXT, reply_language="Persian")

        result, calls = run(SummarizerSkill, model, task)

        assert result.output == "بودجه تصویب شد."
        assert len(calls) == 2
        assert "retried once" in result.notes[0]
        assert "نیم‌فاصله" in model.calls[0][0].content  # Persian rules were in the prompt

    def test_explicit_language_in_the_instruction_wins(self):
        model = fake("The budget passed.")
        task = make_task(
            Skill.SUMMARIZER,
            LONG_ENGLISH_TEXT,
            instruction="Summarize in English",
            reply_language="Persian",
        )

        result, calls = run(SummarizerSkill, model, task)

        assert result.status is StepStatus.OK and len(calls) == 1

    def test_summary_longer_than_the_source_is_retried(self):
        model = fake(LONG_ENGLISH_TEXT + " Extra words.", "Short summary.")

        result, calls = run(SummarizerSkill, model, make_task(Skill.SUMMARIZER, LONG_ENGLISH_TEXT))

        assert result.output == "Short summary."
        assert len(calls) == 2

    def test_model_error_becomes_a_failed_step(self):
        result, calls = run(
            SummarizerSkill, fake(TimeoutError("slow")), make_task(Skill.SUMMARIZER, "text")
        )

        assert result.status is StepStatus.FAILED
        assert "TimeoutError" in result.error
        assert calls[0].ok is False

    def test_empty_reply_twice_fails(self):
        result, _ = run(SummarizerSkill, fake("", "   "), make_task(Skill.SUMMARIZER, "text"))

        assert result.status is StepStatus.FAILED
        assert "empty reply" in result.error


class TestTranslator:
    def test_target_language_drives_prompt_and_check(self):
        model = fake("Good morning, my friend.")
        task = make_task(Skill.TRANSLATOR, "صبح بخیر دوست من", target_language="English")

        result, _ = run(TranslatorSkill, model, task)

        assert result.output == "Good morning, my friend."
        assert result.assumption is None
        assert "Translate into English." in model.calls[0][0].content

    def test_missing_target_defaults_and_tells_the_user(self):
        model = fake("Good morning, my friend.")
        task = make_task(Skill.TRANSLATOR, "صبح بخیر دوست من", reply_language="Persian")

        result, _ = run(TranslatorSkill, model, task)

        assert result.details["target_language"] == "English"
        assert "انگلیسی" in result.assumption

    def test_reply_in_the_wrong_script_is_retried(self):
        model = fake("Hello my friend", "سلام دوست من")
        task = make_task(Skill.TRANSLATOR, "Hello my friend", target_language="Persian")

        result, calls = run(TranslatorSkill, model, task)

        assert result.output == "سلام دوست من"
        assert len(calls) == 2

    @pytest.mark.parametrize(
        ("text", "expected"), [("سلام دوست من", "English"), ("Hello friend", "Persian")]
    )
    def test_default_target_language(self, text, expected):
        assert default_target_language(text) == expected


class TestGeneralChat:
    def test_reply_is_kept_as_written(self):
        reply = "Here are two ideas:\n1. Walk\n2. Read"
        model = fake(reply)

        result, _ = run(GeneralChatSkill, model, make_task(Skill.GENERAL_CHAT, "Ideas?"))

        assert result.output == reply

    def test_persian_reply_language_reaches_the_prompt(self):
        model = fake("سلام! خوبم، ممنون.")
        task = make_task(Skill.GENERAL_CHAT, "سلام خوبی؟", reply_language="Persian")

        result, _ = run(GeneralChatSkill, model, task)

        assert result.status is StepStatus.OK
        assert "Reply in Persian" in model.calls[0][0].content
