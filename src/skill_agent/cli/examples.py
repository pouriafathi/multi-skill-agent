"""Sample prompts shown by `skill-agent examples` and the /examples chat command."""

from __future__ import annotations

# (what it shows, prompt)
EXAMPLES: tuple[tuple[str, str], ...] = (
    (
        "Summarize (English)",
        "Summarize in one sentence: The new city library opens on Saturday with 20,000 books, "
        "a children's corner, a quiet study floor and free Wi-Fi for every visitor.",
    ),
    (
        "Summarize (Persian)",
        "این متن را خلاصه کن: کتابخانهٔ جدید شهر از شنبه با بیست هزار جلد کتاب، بخش کودکان، "
        "سالن مطالعهٔ آرام و اینترنت رایگان برای همهٔ مراجعان باز می‌شود.",
    ),
    ("Translate EN → FA", "Translate into Persian: Where is the nearest train station?"),
    ("Translate FA → EN", "این جمله را به انگلیسی ترجمه کن: فردا ساعت ده صبح جلسه داریم."),
    ("Calculate", "What is 18% of 2,350, plus 400?"),
    ("Calculate (Persian)", "جذر ۱۴۴ به اضافهٔ ۲ به توان ۵ چند می‌شود؟"),
    ("Chat (Persian)", "سلام! حالت چطوره؟"),
    (
        "Two skills, chained",
        "Summarize this and translate the summary into Persian: Remote work cut commuting "
        "time for millions of employees, but many companies now ask staff to return to the "
        "office at least three days a week to improve collaboration.",
    ),
    ("Two skills, parallel", "What's 15% of 80, and who wrote the Shahnameh?"),
    ("Clarification", "Can you summarize this for me?"),
    ("Out of scope", "Book me a flight to Istanbul for next Friday."),
)

# Recorded by `skill-agent screenshots`: (file name, caption, prompt). About 9 API calls.
SCREENSHOT_EXAMPLES: tuple[tuple[str, str, str], ...] = (
    (
        "chain-persian",
        "Persian request, two chained skills: summarize, then translate the summary",
        "این متن را خلاصه کن و بعد خلاصه را به انگلیسی ترجمه کن: شهرداری تهران اعلام کرد که "
        "از ماه آینده ده خط اتوبوس برقی جدید راه‌اندازی می‌شود. هدف این طرح کاهش آلودگی هوا و "
        "ترافیک در مرکز شهر است و قیمت بلیت تغییری نمی‌کند.",
    ),
    (
        "parallel-english",
        "Two independent skills in parallel",
        "What's 15% of 2,400, and who wrote the Shahnameh?",
    ),
    (
        "calculator-persian",
        "Calculator tool with Persian digits",
        "جذر ۱۴۴ به اضافهٔ ۲ به توان ۵ چند می‌شود؟",
    ),
    ("clarification", "Missing input: the agent asks for it", "Can you summarize this for me?"),
)
