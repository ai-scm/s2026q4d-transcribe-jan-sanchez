"""Configuración validada para una transcripción."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TranscriptionConfig:
    model: str = "small"
    language: str = "es"
    device: str = "cpu"
    compute_type: str | None = None
    chunk_seconds: int = 180
    cpu_threads: int = 4
    beam_size: int = 5
    overlap_seconds: float = 1.0

    def validate(self) -> None:
        if self.device not in {"auto", "cpu", "cuda", "vulkan"}:
            raise ValueError("El dispositivo debe ser 'auto', 'cpu', 'cuda' o 'vulkan'")
        if self.chunk_seconds < 1:
            raise ValueError("--chunk-seconds debe ser mayor que cero")
        if self.beam_size < 1:
            raise ValueError("--beam-size debe ser mayor que cero")
        if self.cpu_threads < 1:
            raise ValueError("--cpu-threads debe ser mayor que cero")
        if self.overlap_seconds < 0:
            raise ValueError("El solapamiento no puede ser negativo")
        if self.overlap_seconds >= self.chunk_seconds:
            raise ValueError("El solapamiento debe ser menor que el bloque")
