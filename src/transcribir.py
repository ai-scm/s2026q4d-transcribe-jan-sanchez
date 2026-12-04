#!/usr/bin/env python3
"""Transcribe archivos MP3 y MP4 a subtítulos SubRip con extensión .sub."""

import argparse
from contextlib import contextmanager, suppress
import math
import os
from pathlib import Path
import select
import shutil
import struct
import subprocess
import sys
from tempfile import NamedTemporaryFile
from types import SimpleNamespace

from faster_whisper import WhisperModel
import numpy as np
from onnxruntime import disable_telemetry_events


SAMPLE_RATE = 16_000
BYTES_PER_SAMPLE = 2
DEFAULT_MODEL = Path("/opt/models/small")
VULKAN_MODELS = Path("/opt/models/vulkan")


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("debe ser mayor que cero")
    return number


def chunk_seconds(value):
    seconds = int(value)
    if not 15 <= seconds <= 180:
        raise argparse.ArgumentTypeError("debe estar entre 15 y 120 segundos")
    return seconds


def parse_args():
    parser = argparse.ArgumentParser(
        description="Transcribe un MP3 o MP4 y escribe subtítulos .sub a su lado.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("input", type=Path, help="archivo .mp3 o .mp4")
    parser.add_argument("-f", "--force", action="store_true", help="sobrescribe sin preguntar")
    parser.add_argument("--model", type=Path, default=os.getenv("TRANSCRIBE_MODEL", str(DEFAULT_MODEL)),
                        help="directorio local del modelo CTranslate2")
    parser.add_argument("--language", default=os.getenv("TRANSCRIBE_LANGUAGE", "es"),
                        help="código de idioma del audio")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default=os.getenv("TRANSCRIBE_DEVICE", "auto"),
                        help="auto prueba Vulkan y, si no funciona, usa CPU; cuda requiere la imagen NVIDIA")
    parser.add_argument("--compute-type", default=os.getenv("TRANSCRIBE_COMPUTE_TYPE"),
                        help="precisión de CTranslate2; por omisión int8 en CPU y float16 en CUDA")
    parser.add_argument("--chunk-seconds", type=chunk_seconds, default=os.getenv("TRANSCRIBE_CHUNK_SECONDS", "60"),
                        help="duración máxima de cada bloque de audio")
    parser.add_argument("--cpu-threads", type=positive_int, default=os.getenv("TRANSCRIBE_CPU_THREADS", "8"),
                        help="número de hilos de inferencia en CPU")
    parser.add_argument("--beam-size", type=positive_int, default=os.getenv("TRANSCRIBE_BEAM_SIZE", "3"),
                        help="número de hipótesis de texto evaluadas durante la búsqueda")
    parser.add_argument("--no-vad", action="store_true", help="desactiva el filtro de voz de Silero")
    args = parser.parse_args()
    if args.device not in {"auto", "cpu", "cuda"}:
        parser.error("TRANSCRIBE_DEVICE debe ser auto, cpu o cuda")
    return args


def allow_overwrite(destination, force):
    if force or not os.path.lexists(destination):
        return force
    if not sys.stdin.isatty():
        raise ValueError(f"Ya existe {destination}. Usa docker exec -it para confirmar o --force para sobrescribir.")
    print(f"Ya existe {destination}. ¿Sobrescribir? [s/N] ", end="", file=sys.stderr, flush=True)
    if sys.stdin.readline().strip().casefold() not in {"s", "sí", "si"}:
        raise ValueError("Sobrescritura cancelada.")
    return True


@contextmanager
def decoded_audio(source):
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-xerror",
        "-copyts", "-start_at_zero", "-threads", "1", "-i", str(source),
        "-map", "0:a:0", "-vn", "-sn", "-dn", "-filter_threads", "1",
        "-af", f"aresample={SAMPLE_RATE}:async=1:first_pts=0",
        "-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le", "-f", "s16le", "pipe:1",
    ]
    # stderr se hereda: los errores son visibles y no llenan una segunda tubería.
    with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
        try:
            yield process.stdout
            if process.wait() != 0:
                raise ValueError("FFmpeg no pudo decodificar la pista de audio completa.")
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            process.stdout.close()


def srt_timestamp(milliseconds):
    seconds, millis = divmod(milliseconds, 1000)
    minutes, second = divmod(seconds, 60)
    hours, minute = divmod(minutes, 60)
    return f"{hours:02}:{minute:02}:{second:02},{millis:03}"


class VulkanError(RuntimeError):
    """El proceso Vulkan no se pudo iniciar o completar la inferencia."""


class VulkanModel:
    def __init__(self, process):
        self.process = process

    def transcribe(self, audio, **_options):
        segments = []
        try:
            self.process.stdin.write(struct.pack("=I", audio.size))
            self.process.stdin.write(audio.tobytes())
            self.process.stdin.flush()
            if not select.select([self.process.stdout], [], [], 300)[0]:
                raise VulkanError("Vulkan no devolvió el resultado del bloque a tiempo")
            for line in self.process.stdout:
                if line == b"\n":
                    return segments, None
                start, end, text = line.decode("utf-8", errors="replace").split("\t", 2)
                # whisper.cpp expresa los tiempos en centésimas de segundo.
                segments.append(SimpleNamespace(start=int(start) / 100, end=int(end) / 100, text=text))
        except (OSError, ValueError) as error:
            raise VulkanError("falló la comunicación con whisper.cpp") from error
        raise VulkanError("whisper.cpp terminó antes de completar un bloque")


@contextmanager
def open_vulkan_model(executable, args):
    command = [
        executable, str(VULKAN_MODELS / "ggml-small-q5_1.bin"),
        str(args.cpu_threads), args.language, str(args.beam_size),
        "" if args.no_vad else str(VULKAN_MODELS / "ggml-silero-v5.1.2.bin"),
    ]
    try:
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    except OSError as error:
        raise VulkanError(str(error)) from error

    try:
        if not select.select([process.stdout], [], [], 90)[0]:
            raise VulkanError("se agotó el tiempo de inicialización de Vulkan")
        status = process.stdout.readline().decode("utf-8", errors="replace")
        backend, _, device = status.strip().partition("\t")
        if backend != "Vulkan" or not device:
            raise VulkanError("whisper.cpp no pudo inicializar una GPU Vulkan")
        print(f"Motor: Vulkan ({device})", file=sys.stderr)
        yield VulkanModel(process)
        try:
            process.stdin.close()
            status = process.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired) as error:
            raise VulkanError("whisper.cpp no terminó correctamente") from error
        if status != 0:
            raise VulkanError(f"whisper.cpp terminó con código {status}")
    finally:
        if process.poll() is None:
            process.kill()
        process.wait()
        process.stdout.close()
        with suppress(BrokenPipeError):
            process.stdin.close()


def write_subtitles(source, output, model, args):
    block_bytes = args.chunk_seconds * SAMPLE_RATE * BYTES_PER_SAMPLE
    offset_samples = subtitle_count = previous_end = 0
    with decoded_audio(source) as audio_stream:
        while pcm := audio_stream.read(block_bytes):
            if len(pcm) % BYTES_PER_SAMPLE:
                raise ValueError("FFmpeg entregó una muestra PCM incompleta.")
            audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
            audio /= 32768.0
            segments, _ = model.transcribe(
                audio, language=args.language, beam_size=args.beam_size,
                vad_filter=not args.no_vad, condition_on_previous_text=False,
            )
            offset_ms = offset_samples * 1000 // SAMPLE_RATE
            offset_samples += audio.size
            block_end_ms = offset_samples * 1000 // SAMPLE_RATE
            for segment in segments:
                text = " ".join(segment.text.split())
                if not text or not (math.isfinite(segment.start) and math.isfinite(segment.end)):
                    continue
                start = max(offset_ms + round(segment.start * 1000), previous_end)
                end = min(offset_ms + round(segment.end * 1000), block_end_ms)
                if end <= start:
                    continue
                subtitle_count += 1
                output.write(f"{subtitle_count}\n{srt_timestamp(start)} --> {srt_timestamp(end)}\n{text}\n\n")
                previous_end = end
    return subtitle_count


def infer_subtitles(source, output, args):
    model_path = args.model.absolute()
    if args.device == "auto" and model_path == DEFAULT_MODEL and args.compute_type is None:
        executable = shutil.which("transcribir-vulkan")
        if executable:
            try:
                with open_vulkan_model(executable, args) as model:
                    return write_subtitles(source, output, model, args)
            except VulkanError as error:
                print(f"Vulkan no disponible: {error}. Se reintentará en CPU.", file=sys.stderr)
                output.seek(0)
                output.truncate()

    device = "cpu" if args.device == "auto" else args.device
    compute_type = args.compute_type
    if compute_type is None:
        compute_type = "int8" if device == "cpu" else "float16"
    for filename in ("model.bin", "config.json", "tokenizer.json"):
        if not (model_path / filename).is_file():
            raise ValueError(f"Falta {filename} en el modelo local {model_path}.")
    disable_telemetry_events()
    model = WhisperModel(
        str(model_path), device=device, compute_type=compute_type,
        cpu_threads=args.cpu_threads, local_files_only=True,
    )
    print(f"Motor: {device.upper()} (Faster Whisper, {compute_type})", file=sys.stderr)
    return write_subtitles(source, output, model, args)


def transcribe(args):
    source = args.input.absolute()
    if source.suffix.lower() not in {".mp3", ".mp4"}:
        raise ValueError("Formato no admitido: usa un archivo .mp3 o .mp4.")
    if not source.is_file():
        raise ValueError(f"No se encontró el archivo de entrada: {source}")

    destination = source.with_suffix(".sub")
    overwrite = allow_overwrite(destination, args.force)
    temporary = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=destination.parent,
            prefix=".transcribir-", suffix=".tmp", delete=False,
        ) as output:
            temporary = Path(output.name)
            count = infer_subtitles(source, output, args)
        if count == 0:
            raise ValueError("No se detectó voz transcribible; no se generó un subtítulo.")
        if overwrite:
            os.replace(temporary, destination)
        else:
            # Crear el nombre definitivo exclusivamente, incluso ante otra ejecución concurrente.
            try:
                os.link(temporary, destination)
            except FileExistsError as error:
                raise ValueError(f"Ya existe {destination}; se creó durante la transcripción.") from error
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(f"{destination} ({count} subtítulos)")


def main():
    args = parse_args()
    try:
        transcribe(args)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Transcripción interrumpida.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
