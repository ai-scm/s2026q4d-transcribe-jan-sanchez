"""Orquestación de FFmpeg, backend y escritura atómica de subtítulos."""

import os
import sys
import tempfile
from dataclasses import replace
from math import ceil
from pathlib import Path
from typing import TextIO

from transcriber.audio import extract_audio_chunk, get_duration
from transcriber.backends.base import TranscriptionBackend
from transcriber.backends.faster_whisper import FasterWhisperBackend
from transcriber.backends.vulkan import VulkanBackend, VulkanError
from transcriber.config import TranscriptionConfig
from transcriber.hardware import validate_device, vulkan_available
from transcriber.subtitles import write_segment


def transcribe_file(
    source: Path,
    output: Path,
    config: TranscriptionConfig,
    *,
    backend: TranscriptionBackend | None = None,
    progress: TextIO = sys.stderr,
) -> int:
    """Transcribe; en auto intenta Vulkan y reinicia limpiamente en CPU si falla."""
    config.validate()
    validate_device(config.device)
    if backend is not None:
        return _transcribe_file(source, output, config, backend, progress)

    device = config.device
    model_is_default = config.model in {"small", "/opt/models/small"}
    vulkan_chunk_supported = config.chunk_seconds <= 600
    if device == "vulkan" and not vulkan_chunk_supported:
        raise ValueError("Vulkan admite --chunk-seconds de hasta 600 segundos")
    try_vulkan = device == "vulkan" or (
        device == "auto" and model_is_default and config.compute_type is None
        and vulkan_chunk_supported and vulkan_available()
    )
    if try_vulkan:
        try:
            selected = VulkanBackend(
                language=config.language,
                beam_size=config.beam_size,
                cpu_threads=config.cpu_threads,
                max_audio_seconds=config.chunk_seconds + config.overlap_seconds,
            )
            return _transcribe_file(source, output, config, selected, progress)
        except VulkanError as exc:
            if device == "vulkan":
                raise
            print(f"Vulkan no disponible: {exc}. Se reintentará en CPU.", file=progress)
            config = replace(config, device="cpu")
    elif device == "vulkan":
        raise VulkanError("no se encontró el worker Vulkan; construye la imagen --target vulkan")
    elif device == "auto":
        config = replace(config, device="cpu")

    selected = FasterWhisperBackend(
        model_name=config.model,
        device=config.device,
        compute_type=config.compute_type,
        beam_size=config.beam_size,
        cpu_threads=config.cpu_threads,
    )
    return _transcribe_file(source, output, config, selected, progress)


def _transcribe_file(
    source: Path,
    output: Path,
    config: TranscriptionConfig,
    backend: TranscriptionBackend,
    progress: TextIO,
) -> int:
    """Realiza una pasada por bloques y publica el resultado atómicamente."""
    total_duration = get_duration(source)

    sequence = 0
    previous_end = 0.0
    chunk_count = ceil(total_duration / config.chunk_seconds)
    temporary_output: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=output.parent,
            prefix=f".{output.name}.",
            suffix=".tmp",
            delete=False,
        ) as subtitle_file:
            temporary_output = Path(subtitle_file.name)
            with tempfile.TemporaryDirectory(prefix="transcribir-") as temp_dir:
                chunk_path = Path(temp_dir) / "chunk.wav"
                offset = 0.0
                chunk_number = 0

                while offset < total_duration:
                    chunk_number += 1
                    chunk_start = max(0.0, offset - config.overlap_seconds)
                    chunk_end = min(offset + config.chunk_seconds, total_duration)
                    chunk_duration = chunk_end - chunk_start

                    print(
                        f"Procesando bloque {chunk_number}/{chunk_count} "
                        f"({offset:.1f}–{chunk_end:.1f} s)",
                        file=progress,
                    )
                    extract_audio_chunk(
                        source,
                        chunk_path,
                        start=chunk_start,
                        duration=chunk_duration,
                    )

                    for segment in backend.transcribe(chunk_path, config.language):
                        absolute_start = chunk_start + segment.start
                        absolute_end = chunk_start + segment.end
                        midpoint = (absolute_start + absolute_end) / 2

                        # En la zona solapada se conserva sólo el cue cuyo punto
                        # medio pertenece al intervalo de este bloque.
                        if midpoint < offset or midpoint >= chunk_end:
                            continue

                        absolute_start = max(absolute_start, previous_end)
                        absolute_end = min(absolute_end, total_duration)
                        if absolute_end <= absolute_start:
                            continue

                        sequence += 1
                        write_segment(
                            subtitle_file,
                            sequence,
                            absolute_start,
                            absolute_end,
                            segment.text,
                        )
                        previous_end = absolute_end

                    subtitle_file.flush()
                    offset += config.chunk_seconds

        if sequence == 0:
            raise RuntimeError("Whisper no detectó texto; no se generó un .sub vacío")

        # NamedTemporaryFile crea por defecto con permisos 0600.
        temporary_output.chmod(0o644)
        os.replace(temporary_output, output)
        temporary_output = None
        return sequence
    finally:
        if temporary_output is not None:
            temporary_output.unlink(missing_ok=True)
        close = getattr(backend, "close", None)
        if close is not None:
            close()
