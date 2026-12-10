"""Unit tests for SVG screenshots."""

from rich.console import Console

from skill_agent.cli.screenshot import fix_persian_text, save_svg


def test_only_persian_runs_lose_their_fixed_width():
    svg = (
        '<text class="a" x="0" y="0" textLength="120">Hello</text>'
        '<text class="a" x="0" y="20" textLength="120">سلام دنیا</text>'
    )

    fixed = fix_persian_text(svg)

    assert '<text class="a" x="0" y="0" textLength="120">Hello</text>' in fixed
    persian = fixed.split("</text>")[1]
    assert "textLength" not in persian
    assert "font-family=" in persian and persian.endswith("سلام دنیا")


def test_save_svg_writes_the_recording_and_clears_it(tmp_path):
    console = Console(record=True, width=60)
    console.print("سلام، حالت چطوره؟")

    save_svg(console, tmp_path / "shots" / "hi.svg", title="demo")

    content = (tmp_path / "shots" / "hi.svg").read_text(encoding="utf-8")
    assert content.startswith("<svg") and "سلام،" in content
    assert console.export_text() == ""  # the recording was cleared
