"""Unit tests for JSON extraction and model-output cleanup."""

import pytest
from langchain_core.messages import AIMessage

from skill_agent.text.parsing import clean_model_output, extract_json_object, message_text


class TestExtractJsonObject:
    def test_plain_json(self):
        assert extract_json_object('{"a": 1}') == {"a": 1}

    def test_markdown_fence(self):
        assert extract_json_object('```json\n{"a": {"b": [1, 2]}}\n```') == {"a": {"b": [1, 2]}}

    def test_prose_around_the_object(self):
        reply = 'Sure, here is the plan:\n{"steps": [{"skill": "calculator"}]}\nHope it helps!'

        assert extract_json_object(reply) == {"steps": [{"skill": "calculator"}]}

    def test_skips_braces_that_are_not_json(self):
        assert extract_json_object('use {braces} wisely {"ok": true}') == {"ok": True}

    def test_ignores_reasoning_block(self):
        reply = '<think>maybe {"wrong": 1}</think>{"right": 2}'

        assert extract_json_object(reply) == {"right": 2}

    @pytest.mark.parametrize("reply", ["", "   ", "no json here", "[1, 2, 3]"])
    def test_raises_when_no_object(self, reply):
        with pytest.raises(ValueError):
            extract_json_object(reply)


class TestCleanModelOutput:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("Here is the translation:\nHello my friend", "Hello my friend"),
            ("Sure! Here's your summary:\n\nThe budget passed.", "The budget passed."),
            ("Translation: Good morning", "Good morning"),
            ("خلاصه: بودجه تصویب شد.", "بودجه تصویب شد."),
            ("در ادامه ترجمه آمده است:\nسلام دوست من", "سلام دوست من"),
            ('"Good morning, everyone."', "Good morning, everyone."),
            ("«صبح بخیر»", "صبح بخیر"),
            ("```\nplain text\n```", "plain text"),
        ],
    )
    def test_removes_wrappers(self, raw, expected):
        assert clean_model_output(raw) == expected

    def test_keeps_quotes_that_are_part_of_the_text(self):
        text = '"Stop," she said. "Now."'

        assert clean_model_output(text) == text

    def test_keeps_a_normal_first_sentence_with_colon(self):
        text = "Key points: the budget passed and taxes stay flat."

        assert clean_model_output(text) == text


def test_message_text_handles_content_blocks():
    message = AIMessage(
        content=[{"type": "text", "text": "Hello "}, {"type": "text", "text": "world"}]
    )

    assert message_text(message) == "Hello world"
