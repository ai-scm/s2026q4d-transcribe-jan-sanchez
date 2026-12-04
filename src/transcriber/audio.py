"""Operaciones de FFmpeg para inspeccionar y extraer audio por bloques."""

import subprocess
from pathlib import Path


def get_duration(path: Path) -> float:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    try:
        duration = float(result.stdout.strip())
    except ValueError as exc:
        raise RuntimeError(f"No se pudo determinar la duración de {path}") from exc
    if duration <= 0:
        raise RuntimeError(f"El archivo no tiene una duración válida: {path}")
    return duration


def extract_audio_chunk(
    source: Path,
    destination: Path,
    *,
    start: float,
    duration: float,
) -> None:
    """Decodifica sólo el bloque solicitado a WAV mono de 16 kHz."""
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            str(start),
            "-i",
            str(source),
            "-t",
            str(duration),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            "-y",
            str(destination),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
