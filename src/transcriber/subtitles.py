"""Serialización de subtítulos en formato SubRip con extensión .sub."""

from typing import TextIO


def format_timestamp(seconds: float) -> str:
    """Convierte segundos a HH:MM:SS,mmm."""
    milliseconds = max(0, round(seconds * 1000))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    whole_seconds, milliseconds = divmod(remainder, 1000)
    return f"{hours:02}:{minutes:02}:{whole_seconds:02},{milliseconds:03}"


def write_segment(
    output: TextIO,
    sequence: int,
    start: float,
    end: float,
    text: str,
) -> None:
    """Escribe un cue SubRip; el llamador controla el índice y el orden."""
    output.write(
        f"{sequence}\n"
        f"{format_timestamp(start)} --> {format_timestamp(end)}\n"
        f"{text.strip()}\n\n"
    )
