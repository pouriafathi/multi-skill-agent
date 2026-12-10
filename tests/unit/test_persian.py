"""Unit tests for Persian-aware normalization, script detection and digit helpers."""

import pytest

from skill_agent.text.persian import (
    ZWNJ,
    Language,
    detect_language,
    guess_request_language,
    input_signals,
    localize_number,
    matches_language,
    normalize_persian_chars,
    normalize_text,
    script_stats,
    to_latin_digits,
    to_persian_digits,
    word_count,
)


class TestNormalizeText:
    def test_replaces_arabic_lookalikes_and_reports_counts(self):
        result = normalize_text("كتاب علي")  # Arabic kaf and yeh

        assert result.text == "کتاب علی"
        descriptions = {step.description: step.count for step in result.steps}
        assert descriptions["Arabic kaf (ك) → Persian kaf (ک)"] == 1
        assert descriptions["Arabic yeh (ي) → Persian yeh (ی)"] == 1

    def test_removes_tatweel_and_invisible_marks(self):
        result = normalize_text("سـلام‏ دنیا﻿")

        assert result.text == "سلام دنیا"

    def test_keeps_valid_zwnj_but_fixes_misplaced_ones(self):
        valid = f"می{ZWNJ}شود"
        result = normalize_text(f"{valid} کتاب {ZWNJ} ها {ZWNJ}{ZWNJ}")

        assert valid in result.text
        assert f" {ZWNJ}" not in result.text
        assert f"{ZWNJ} " not in result.text

    def test_converts_pdf_presentation_forms(self):
        # U+FEFB is the lam-alef ligature; NFKC turns it into two letters.
        assert normalize_text("ﻻ").text == "لا"

    def test_collapses_whitespace_but_keeps_paragraphs(self):
        result = normalize_text("  first   line  \n\n\n\nsecond line  ")

        assert result.text == "first line\n\nsecond line"
        assert any(step.description == "Collapsed extra whitespace" for step in result.steps)

    def test_clean_text_reports_no_steps(self):
        assert normalize_text("Hello world").steps == ()

    def test_digits_are_left_untouched(self):
        assert normalize_text("۲۵ درصد از 380").text == "۲۵ درصد از 380"


class TestLanguageDetection:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("سلام، حالت چطوره؟", Language.PERSIAN),
            ("Hello, how are you?", Language.ENGLISH),
            ("Translate this: سلام دوست من", Language.MIXED),
            ("12 + 7 = ?", Language.UNKNOWN),
        ],
    )
    def test_detect_language(self, text, expected):
        assert detect_language(text) is expected

    def test_request_language_uses_the_start_of_mixed_prompts(self):
        persian_request = "این متن را خلاصه کن: The committee approved the new budget today."
        english_request = "Translate into English: امروز هوا خیلی خوب است و به پارک رفتیم"

        assert guess_request_language(persian_request) is Language.PERSIAN
        assert guess_request_language(english_request) is Language.ENGLISH

    def test_script_stats_ignore_digits_and_punctuation(self):
        stats = script_stats("abc ۱۲۳ سلام!")

        assert (stats.latin_letters, stats.persian_letters) == (3, 4)
        assert stats.persian_ratio == pytest.approx(4 / 7)

    @pytest.mark.parametrize(
        ("text", "code", "expected"),
        [
            ("این یک ترجمه است", "fa", True),
            ("This is a translation", "fa", False),
            ("This is a translation", "en", True),
            ("این یک ترجمه است", "en", False),
            ("12345", "fa", True),  # nothing to judge
            ("anything", None, True),  # unknown target language
        ],
    )
    def test_matches_language(self, text, code, expected):
        assert matches_language(text, code) is expected


class TestSignalsAndDigits:
    def test_detects_persian_digits_and_number_words(self):
        signals = input_signals("۲۵ درصد از سیصد هزار تومان")

        assert signals.has_digits and signals.has_number_words and signals.looks_numeric

    def test_plain_greeting_is_not_numeric(self):
        assert not input_signals("Hi there, how is it going?").looks_numeric

    def test_math_symbols(self):
        assert input_signals("3 × 4").has_math_symbols

    def test_digit_conversion_round_trip(self):
        assert to_latin_digits("۱۲۳ و ٤٥٦") == "123 و 456"
        assert to_persian_digits("2026") == "۲۰۲۶"

    def test_localize_number(self):
        assert localize_number("95,000.5") == "۹۵٬۰۰۰٫۵"

    def test_normalize_persian_chars_only_touches_lookalikes(self):
        assert normalize_persian_chars("يك test ـ") == "یک test "

    def test_word_count(self):
        assert word_count("one  two\nthree") == 3
