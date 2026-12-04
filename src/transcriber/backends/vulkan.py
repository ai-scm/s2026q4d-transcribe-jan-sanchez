"""Backend whisper.cpp sobre Vulkan (Mesa/RADV para GPU Radeon)."""

from __future__ import annotations

import select
import shutil
import struct
import subprocess
import sys
import wave
from collections.abc import Iterator
from pathlib import Path

from transcriber.backends.base import TranscriptSegment


class VulkanError(RuntimeError):
    """El worker Vulkan no pudo inicializarse o completar un bloque."""


class VulkanBackend:
    def __init__(
        self,
        *,
        language: str,
        beam_size: int,
        cpu_threads: int,
        max_audio_seconds: float = 601,
        model_path: str = "/opt/models/vulkan/ggml-small-q5_1.bin",
        vad_path: str = "/opt/models/vulkan/ggml-silero-v5.1.2.bin",
        use_vad: bool = True,
    ) -> None:
        executable = shutil.which("transcribir-vulkan")
        if not executable:
            raise VulkanError("no se encontró el worker transcribir-vulkan")
        if not Path(model_path).is_file():
            raise VulkanError(f"no se encontró el modelo Vulkan: {model_path}")
        if use_vad and not Path(vad_path).is_file():
            raise VulkanError(f"no se encontró el modelo VAD Vulkan: {vad_path}")
        if max_audio_seconds <= 0:
            raise VulkanError("el límite del bloque Vulkan debe ser positivo")
        self._max_audio_seconds = max_audio_seconds
        command = [
            executable, model_path, str(cpu_threads), language, str(beam_size),
            vad_path if use_vad else "", str(max_audio_seconds),
        ]
        try:
            self._process = subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=None, bufsize=0,
            )
        except OSError as exc:
            raise VulkanError(f"no se pudo iniciar Vulkan: {exc}") from exc
        try:
            if not select.select([self._process.stdout], [], [], 90)[0]:
                raise VulkanError("tiempo agotado al iniciar Vulkan")
            status = self._process.stdout.readline().decode("utf-8", "replace").strip()
            backend, separator, device = status.partition("\t")
            if backend != "Vulkan" or not separator or not device:
                raise VulkanError("whisper.cpp no detectó una GPU Vulkan")
            print(f"Motor: Vulkan ({device})", file=sys.stderr)
        except (OSError, ValueError, VulkanError) as exc:
            self.close()
            if isinstance(exc, VulkanError):
                raise
            raise VulkanError(f"falló la inicialización Vulkan: {exc}") from exc

    def transcribe(self, audio_path: Path, _language: str) -> Iterator[TranscriptSegment]:
        try:
            import numpy as np

            with wave.open(str(audio_path), "rb") as wav:
                if wav.getnchannels() != 1 or wav.getframerate() != 16000 or wav.getsampwidth() != 2:
                    raise VulkanError("el bloque debe ser WAV mono PCM 16 kHz")
                pcm = wav.readframes(wav.getnframes())
            audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
            if not 0 < audio.size <= self._max_audio_seconds * 16000:
                raise VulkanError(
                    f"el bloque está vacío o excede los {self._max_audio_seconds:g} segundos"
                )
            self._process.stdin.write(struct.pack("=I", audio.size))
            self._process.stdin.write(audio.astype("<f4", copy=False).tobytes())
            self._process.stdin.flush()
            if not select.select([self._process.stdout], [], [], 300)[0]:
                raise VulkanError("tiempo agotado procesando el bloque Vulkan")
            segments: list[TranscriptSegment] = []
            while True:
                line = self._process.stdout.readline()
                if line == b"\n":
                    break
                if not line:
                    raise VulkanError("el worker Vulkan terminó inesperadamente")
                start, end, text = line.decode("utf-8", "replace").rstrip("\n").split("\t", 2)
                segments.append(TranscriptSegment(int(start) / 100, int(end) / 100, text.strip()))
            yield from (segment for segment in segments if segment.text)
        except (OSError, ValueError, struct.error) as exc:
            raise VulkanError(f"falló la comunicación con Vulkan: {exc}") from exc

    def close(self) -> None:
        process = getattr(self, "_process", None)
        if process is None:
            return
        try:
            if process.poll() is None:
                if process.stdin:
                    process.stdin.close()
                process.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            process.kill()
            process.wait()
        finally:
            if process.stdout:
                process.stdout.close()

    def __del__(self) -> None:
        self.close()
