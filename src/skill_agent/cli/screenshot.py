"""Save recorded terminal output as an SVG "screenshot" that renders Persian correctly.

Rich's SVG export draws every text run in a monospace font stretched to an exact number
of cells (`textLength`). That is right for Latin text, but monospace fonts rarely join
Persian letters and the stretching pulls them further apart. For runs that contain
Arabic-script letters we drop the stretching and use a proportional font that shapes
Persian; borders and other runs keep their exact positions because every run has its
own x coordinate.
"""

from __future__ import annotations

import re
from pathlib import Path

from rich.console import Console

_ARABIC_SCRIPT_RE = re.compile("[؀-ۿﭐ-﷿ﹰ-ﻼ]")
_TEXT_ELEMENT_RE = re.compile(r"<text\b[^>]*>[^<]*</text>")
_TEXT_LENGTH_RE = re.compile(r'\s+textLength="[^"]*"')
# Fonts that shape Persian, in order: common on macOS, Windows, Linux, then any sans-serif.
PERSIAN_FONTS = "Vazirmatn, 'Geeza Pro', Tahoma, 'Noto Sans Arabic', 'DejaVu Sans', sans-serif"


def fix_persian_text(svg: str) -> str:
    """Give text runs with Persian letters a shaping font and their natural width."""

    def fix(match: re.Match[str]) -> str:
        element = match.group()
        if not _ARABIC_SCRIPT_RE.search(element):
            return element
        element = _TEXT_LENGTH_RE.sub("", element, count=1)
        return element.replace("<text", f'<text font-family="{PERSIAN_FONTS}"', 1)

    return _TEXT_ELEMENT_RE.sub(fix, svg)


def save_svg(console: Console, path: Path, title: str) -> None:
    """Write everything the console recorded as an SVG file, then clear the recording."""
    path.parent.mkdir(parents=True, exist_ok=True)
    svg = console.export_svg(title=title, clear=True)
    path.write_text(fix_persian_text(svg), encoding="utf-8")
