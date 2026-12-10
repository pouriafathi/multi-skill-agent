"""Replace generated sections of the README, delimited by HTML comment markers.

A block named EVAL-RESULTS lives between `<!-- EVAL-RESULTS:START -->` and
`<!-- EVAL-RESULTS:END -->`; everything outside the markers is left untouched.
"""

from __future__ import annotations

import re
from pathlib import Path


def markers(name: str) -> tuple[str, str]:
    """Start and end markers for a block name."""
    return f"<!-- {name}:START -->", f"<!-- {name}:END -->"


def replace_block(path: Path, name: str, body: str) -> bool:
    """Write `body` between the block's markers; False if the markers are missing."""
    start, end = markers(name)
    text = path.read_text(encoding="utf-8")
    pattern = re.compile(f"{re.escape(start)}.*?{re.escape(end)}", re.DOTALL)
    if not pattern.search(text):
        return False
    block = f"{start}\n{body.strip()}\n{end}"
    path.write_text(pattern.sub(lambda _: block, text, count=1), encoding="utf-8")
    return True
