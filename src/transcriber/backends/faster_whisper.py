"""Adaptador de faster-whisper a la interfaz común del servicio."""

from collections.abc import Iterator
from pathlib import Path

from transcriber.backends.base import TranscriptSegment


class FasterWhisperBackend:
    def __init__(
        self,
        *,
        model_name: str,
        device: str,
        compute_type: str | None,
        beam_size: int,
        cpu_threads: int = 4,
    ) -> None:
        # La dependencia pesada se carga sólo cuando se inicia una transcripción.
        from faster_whisper import WhisperModel

        self._model = WhisperModel(
            model_name,
            device=device,
            compute_type=compute_type or ("int8" if device == "cpu" else "float16"),
            cpu_threads=cpu_threads,
        )
        self._beam_size = beam_size

    def transcribe(
        self, audio_path: Path, language: str
    ) -> Iterator[TranscriptSegment]:
        segments, _info = self._model.transcribe(
            str(audio_path),
            language=language,
            beam_size=self._beam_size,
            vad_filter=True,
        )
        for segment in segments:
            text = segment.text.strip()
            if text:
                yield TranscriptSegment(
                    start=segment.start,
                    end=segment.end,
                    text=text,
                )
