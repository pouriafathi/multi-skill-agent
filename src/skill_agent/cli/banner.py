"""ASCII-art banner (pre-rendered with pyfiglet, so it adds no runtime dependency)."""

from __future__ import annotations

# Font "ANSI Shadow": needs about 85 columns.
WIDE_BANNER = (
    "███████╗██╗  ██╗██╗██╗     ██╗          █████╗  ██████╗ ███████╗███╗   ██╗████████╗",
    "██╔════╝██║ ██╔╝██║██║     ██║         ██╔══██╗██╔════╝ ██╔════╝████╗  ██║╚══██╔══╝",
    "███████╗█████╔╝ ██║██║     ██║         ███████║██║  ███╗█████╗  ██╔██╗ ██║   ██║",
    "╚════██║██╔═██╗ ██║██║     ██║         ██╔══██║██║   ██║██╔══╝  ██║╚██╗██║   ██║",
    "███████║██║  ██╗██║███████╗███████╗    ██║  ██║╚██████╔╝███████╗██║ ╚████║   ██║",
    "╚══════╝╚═╝  ╚═╝╚═╝╚══════╝╚══════╝    ╚═╝  ╚═╝ ╚═════╝ ╚══════╝╚═╝  ╚═══╝   ╚═╝",
)

# Font "small": fits an 80-column terminal.
COMPACT_BANNER = (
    " ___ _   _ _ _     _                _",
    "/ __| |_(_) | |   /_\\  __ _ ___ _ _| |_",
    "\\__ \\ / / | | |  / _ \\/ _` / -_) ' \\  _|",
    "|___/_\\_\\_|_|_| /_/ \\_\\__, \\___|_||_\\__|",
    "                      |___/",
)

# Left-to-right colour ramp applied line by line.
BANNER_COLORS = (
    "bright_cyan",
    "cyan",
    "deep_sky_blue1",
    "dodger_blue1",
    "medium_purple1",
    "magenta",
)


def banner_lines(width: int) -> tuple[str, ...]:
    """The widest banner that fits the terminal width."""
    return WIDE_BANNER if width >= 90 else COMPACT_BANNER
