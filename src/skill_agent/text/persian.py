"""Persian-aware text helpers: character normalization, script detection and digits.

Everything here is deterministic, so preprocessing costs no LLM calls and is easy to
unit-test. Arabic-script text is treated as Persian and Latin-script text as English;
that covers the two languages this agent targets.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from enum import Enum

PERSIAN_DIGITS = "۰۱۲۳۴۵۶۷۸۹"
ARABIC_INDIC_DIGITS = "٠١٢٣٤٥٦٧٨٩"
LATIN_DIGITS = "0123456789"
ZWNJ = "‌"  # zero-width non-joiner (نیم‌فاصله), part of correct Persian spelling

_TO_LATIN_DIGITS = str.maketrans(PERSIAN_DIGITS + ARABIC_INDIC_DIGITS, LATIN_DIGITS * 2)
_TO_PERSIAN_DIGITS = str.maketrans(LATIN_DIGITS, PERSIAN_DIGITS)

# Arabic code points that Persian keyboards and web pages often use instead of the
# Persian ones. They look identical but break matching and confuse models.
# Each rule: (description shown in the CLI trace, old character, replacement).
_CHARACTER_RULES: tuple[tuple[str, str, str], ...] = (
    ("Arabic yeh (ي) → Persian yeh (ی)", "ي", "ی"),
    ("Arabic alef maksura (ى) → Persian yeh (ی)", "ى", "ی"),
    ("Arabic kaf (ك) → Persian kaf (ک)", "ك", "ک"),
    ("Removed tatweel/kashida (ـ)", "ـ", ""),
)

# Invisible characters that carry no meaning for the model (ZWNJ is kept on purpose).
_INVISIBLE_RE = re.compile("[​‎‏‪-‮⁦-⁩﻿]")
# Arabic presentation forms appear in text copied from PDFs; NFKC maps them to letters.
_PRESENTATION_FORMS_RE = re.compile("[ﭐ-﷿ﹰ-ﻼ]")
_REPEATED_ZWNJ_RE = re.compile(f"{ZWNJ}{{2,}}")
_ZWNJ_NEXT_TO_SPACE_RE = re.compile(f"[ \t]*{ZWNJ}[ \t]+|[ \t]+{ZWNJ}")
_INLINE_SPACES_RE = re.compile(r"[ \t]{2,}")
_TRAILING_SPACES_RE = re.compile(r"[ \t]+\n")
_EXTRA_BLANK_LINES_RE = re.compile(r"\n{3,}")

_DIGIT_RE = re.compile(r"[0-9۰-۹٠-٩]")
_MATH_SYMBOL_RE = re.compile(r"[+*/×÷^=√%٪]")
_ENGLISH_NUMBER_WORDS_RE = re.compile(
    r"\b(zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|twenty|thirty|"
    r"forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|billion|half|quarter|"
    r"dozen|percent|sqrt|square root|squared|cubed|factorial|plus|minus|times|divided|"
    r"multiplied|sum|average)\b",
    re.IGNORECASE,
)
# "نه" (nine) is left out on purpose: it is far more common as "no".
_PERSIAN_NUMBER_WORDS_RE = re.compile(
    r"(صفر|یک|دو|سه|چهار|پنج|شش|هفت|هشت|ده|بیست|سی|چهل|پنجاه|شصت|هفتاد|هشتاد|نود|صد|هزار|"
    r"میلیون|میلیارد|نصف|درصد|جذر|رادیکال|توان|ضرب|تقسیم|جمع|منها|به علاوه|میانگین)"
)


class Language(str, Enum):
    """Script-level language guess used for routing hints and output checks."""

    PERSIAN = "fa"
    ENGLISH = "en"
    MIXED = "mixed"
    UNKNOWN = "unknown"

    def __str__(self) -> str:
        return self.value


@dataclass(frozen=True)
class NormalizationStep:
    """One change made during normalization, reported in the CLI trace."""

    description: str
    count: int


@dataclass(frozen=True)
class NormalizedText:
    """Normalized text plus the list of changes that produced it."""

    text: str
    steps: tuple[NormalizationStep, ...]


@dataclass(frozen=True)
class ScriptStats:
    """Counts of letters per script (digits, spaces and punctuation are ignored)."""

    persian_letters: int
    latin_letters: int
    other_letters: int

    @property
    def persian_ratio(self) -> float:
        """Share of Persian letters among Persian + Latin letters (0.0 when there are none)."""
        known = self.persian_letters + self.latin_letters
        return self.persian_letters / known if known else 0.0


@dataclass(frozen=True)
class InputSignals:
    """Cheap hints about the prompt that the plan guard uses to sanity-check routing."""

    has_digits: bool
    has_math_symbols: bool
    has_number_words: bool

    @property
    def looks_numeric(self) -> bool:
        """True when the prompt contains anything a calculator could work with."""
        return self.has_digits or self.has_number_words


def normalize_persian_chars(text: str) -> str:
    """Replace Arabic look-alike characters with their Persian forms and drop tatweel."""
    for _, old, new in _CHARACTER_RULES:
        text = text.replace(old, new)
    return text


def normalize_text(text: str) -> NormalizedText:
    """Normalize a user prompt and report every change so the CLI can show it.

    Only safe, meaning-preserving fixes are applied: look-alike characters, invisible
    marks, PDF presentation forms, misplaced zero-width non-joiners and extra
    whitespace. Digits are left alone because the user's text must stay intact for
    the summarizer and translator; the calculator converts digits on its own.
    """
    steps: list[NormalizationStep] = []

    def record(description: str, count: int) -> None:
        if count:
            steps.append(NormalizationStep(description, count))

    text, count = _PRESENTATION_FORMS_RE.subn(
        lambda match: unicodedata.normalize("NFKC", match.group()), text
    )
    record("Arabic presentation forms → standard letters", count)

    for description, old, new in _CHARACTER_RULES:
        count = text.count(old)
        text = text.replace(old, new)
        record(description, count)

    text, count = _INVISIBLE_RE.subn("", text)
    record("Removed invisible direction/zero-width marks", count)

    text, repeated = _REPEATED_ZWNJ_RE.subn(ZWNJ, text)
    text, misplaced = _ZWNJ_NEXT_TO_SPACE_RE.subn(" ", text)
    record("Fixed misplaced zero-width non-joiners (نیم‌فاصله)", repeated + misplaced)

    text, inline = _INLINE_SPACES_RE.subn(" ", text)
    text, trailing = _TRAILING_SPACES_RE.subn("\n", text)
    text, blank = _EXTRA_BLANK_LINES_RE.subn("\n\n", text)
    stripped = text.strip()
    record("Collapsed extra whitespace", inline + trailing + blank + (stripped != text))

    return NormalizedText(text=stripped, steps=tuple(steps))


def _letter_script(char: str) -> str | None:
    """Return 'persian', 'latin' or 'other' for letters, None for anything else."""
    if not char.isalpha():
        return None
    name = unicodedata.name(char, "")
    if name.startswith("ARABIC"):
        return "persian"
    if name.startswith("LATIN"):
        return "latin"
    return "other"


def script_stats(text: str) -> ScriptStats:
    """Count letters per script."""
    counts = {"persian": 0, "latin": 0, "other": 0}
    for char in text:
        script = _letter_script(char)
        if script:
            counts[script] += 1
    return ScriptStats(counts["persian"], counts["latin"], counts["other"])


def detect_language(text: str) -> Language:
    """Classify text as Persian, English, mixed or unknown by its letters' scripts."""
    stats = script_stats(text)
    if stats.persian_letters + stats.latin_letters == 0:
        return Language.UNKNOWN
    ratio = stats.persian_ratio
    if ratio >= 0.85:
        return Language.PERSIAN
    if ratio <= 0.15:
        return Language.ENGLISH
    return Language.MIXED


def guess_request_language(text: str, sample_letters: int = 12) -> Language:
    """Guess the language of the user's *request* (not of a pasted text).

    Mixed prompts usually start with the request ("این متن را خلاصه کن: <English text>"
    or "Translate this: <Persian text>"), so for mixed text we look at the first few
    letters, and if those are mixed too, at the very first one.
    """
    overall = detect_language(text)
    if overall is not Language.MIXED:
        return overall
    head = [char for char in text if _letter_script(char) in ("persian", "latin")]
    guess = detect_language("".join(head[:sample_letters]))
    if guess is Language.MIXED:
        guess = Language.PERSIAN if _letter_script(head[0]) == "persian" else Language.ENGLISH
    return guess


def matches_language(text: str, code: str | None, *, min_persian_ratio: float = 0.5) -> bool:
    """Check that text is written in the expected script ('fa' or 'en').

    Unknown codes and texts without letters (e.g. only numbers) always pass, so the
    check never blocks a valid answer it cannot judge.
    """
    stats = script_stats(text)
    if code not in ("fa", "en") or stats.persian_letters + stats.latin_letters == 0:
        return True
    if code == "fa":
        return stats.persian_ratio >= min_persian_ratio
    return stats.persian_ratio <= 0.3


def input_signals(text: str) -> InputSignals:
    """Detect digits, math symbols and number words (English or Persian)."""
    return InputSignals(
        has_digits=bool(_DIGIT_RE.search(text)),
        has_math_symbols=bool(_MATH_SYMBOL_RE.search(text)),
        has_number_words=bool(
            _ENGLISH_NUMBER_WORDS_RE.search(text) or _PERSIAN_NUMBER_WORDS_RE.search(text)
        ),
    )


def word_count(text: str) -> int:
    """Number of whitespace-separated words."""
    return len(text.split())


def to_latin_digits(text: str) -> str:
    """Convert Persian (۰-۹) and Arabic-Indic (٠-٩) digits to 0-9."""
    return text.translate(_TO_LATIN_DIGITS)


def to_persian_digits(text: str) -> str:
    """Convert 0-9 to Persian digits (۰-۹)."""
    return text.translate(_TO_PERSIAN_DIGITS)


def localize_number(text: str) -> str:
    """Format a number for Persian readers: Persian digits, ٫ decimal point, ٬ grouping."""
    return to_persian_digits(text.replace(",", "٬").replace(".", "٫"))
