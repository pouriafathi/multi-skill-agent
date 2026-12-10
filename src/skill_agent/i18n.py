"""User-facing fixed messages in English and Persian.

Fixed texts (clarifications, failure notes, headings) come from templates instead of an
LLM, so they are instant, free and always correct.
"""

from __future__ import annotations

from skill_agent.schemas import Skill, language_code

_MESSAGES: dict[str, dict[str, str]] = {
    "en": {
        "heading.summarizer": "Summary",
        "heading.translator": "Translation",
        "heading.calculator": "Calculation",
        "heading.general_chat": "Answer",
        "clarify.text.summarizer": (
            "I can summarize that, but I don't see the text. "
            "Please send your request again with the text included."
        ),
        "clarify.text.translator": (
            "I can translate that, but I don't see the text to translate. "
            "Please send your request again with the text included."
        ),
        "clarify.text": (
            "I need the text to work on. Please send your request again with the text included."
        ),
        "clarify.expression": (
            "I can calculate that, but I couldn't find what to compute. "
            "Please send the numbers or the full expression."
        ),
        "step_failed": "The {skill} step failed: {error}",
        "step_skipped": "The {skill} step was skipped because the step it needed failed.",
        "dropped": "I can run at most two skills per request, so I skipped: {skills}.",
        "nothing": "Sorry, I couldn't produce an answer for that request.",
        "assumed_target": "No target language was given, so I translated into {language}.",
        "service_unavailable": (
            "I couldn't reach the language model service, so I stopped without using more "
            "of your quota. Please try again later. ({error})"
        ),
    },
    "fa": {
        "heading.summarizer": "خلاصه",
        "heading.translator": "ترجمه",
        "heading.calculator": "محاسبه",
        "heading.general_chat": "پاسخ",
        "clarify.text.summarizer": (
            "می‌توانم خلاصه کنم، اما متنی نمی‌بینم. لطفاً درخواستتان را همراه با متن دوباره بفرستید."
        ),
        "clarify.text.translator": (
            "می‌توانم ترجمه کنم، اما متنی برای ترجمه نمی‌بینم. "
            "لطفاً درخواستتان را همراه با متن دوباره بفرستید."
        ),
        "clarify.text": (
            "برای انجام این کار به متن نیاز دارم. لطفاً درخواستتان را همراه با متن دوباره بفرستید."
        ),
        "clarify.expression": (
            "می‌توانم محاسبه کنم، اما عبارتی برای محاسبه پیدا نکردم. "
            "لطفاً عددها یا عبارت کامل را بفرستید."
        ),
        "step_failed": "مرحلهٔ {skill} انجام نشد: {error}",
        "step_skipped": "مرحلهٔ {skill} اجرا نشد، چون مرحلهٔ پیش از آن ناموفق بود.",
        "dropped": "در هر درخواست حداکثر دو مهارت اجرا می‌شود؛ این موارد اجرا نشد: {skills}.",
        "nothing": "متأسفم، نتوانستم برای این درخواست پاسخی تولید کنم.",
        "assumed_target": "زبان مقصد مشخص نشده بود، بنابراین به {language} ترجمه کردم.",
        "service_unavailable": (
            "به سرویس مدل زبانی دسترسی نداشتم، بنابراین بدون مصرف بیشتر سهمیه متوقف شدم. "
            "لطفاً بعداً دوباره امتحان کنید. ({error})"
        ),
    },
}

_SKILL_NAMES = {
    "en": {skill: skill.value.replace("_", " ") for skill in Skill},
    "fa": {
        Skill.SUMMARIZER: "خلاصه‌سازی",
        Skill.TRANSLATOR: "ترجمه",
        Skill.CALCULATOR: "محاسبه",
        Skill.GENERAL_CHAT: "گفت‌وگو",
    },
}

_LANGUAGE_NAMES_FA = {
    "English": "انگلیسی",
    "Persian": "فارسی",
    "French": "فرانسوی",
    "German": "آلمانی",
    "Arabic": "عربی",
    "Spanish": "اسپانیایی",
    "Turkish": "ترکی",
    "Russian": "روسی",
    "Chinese": "چینی",
    "Japanese": "ژاپنی",
    "Italian": "ایتالیایی",
}


def ui_language(reply_language: str | None) -> str:
    """Template language for fixed messages: Persian replies get Persian, others English."""
    return "fa" if language_code(reply_language) == "fa" else "en"


def t(key: str, lang: str, **values: object) -> str:
    """Return the message for `key` in `lang` ('en' or 'fa'), filled with `values`."""
    templates = _MESSAGES.get(lang, _MESSAGES["en"])
    template = templates.get(key, _MESSAGES["en"][key])
    return template.format(**values)


def skill_label(skill: Skill, lang: str) -> str:
    """Human-readable skill name in the given UI language."""
    return _SKILL_NAMES.get(lang, _SKILL_NAMES["en"])[skill]


def language_label(language: str, lang: str) -> str:
    """Name of a language as shown to the user (e.g. "انگلیسی" in Persian replies)."""
    return _LANGUAGE_NAMES_FA.get(language, language) if lang == "fa" else language
