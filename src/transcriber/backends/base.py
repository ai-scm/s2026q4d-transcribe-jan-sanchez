"""Tipos comunes para implementaciones del motor de reconocimiento."""

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Protocol


@dataclass(frozen=True)
class TranscriptSegment:
    start: float
    end: float
    text: str


class TranscriptionBackend(Protocol):
    def transcribe(
        self, audio_path: Path, language: str
    ) -> Iterable[TranscriptSegment]:
        """Reconoce un bloque de audio y produce segmentos relativos al bloque."""
