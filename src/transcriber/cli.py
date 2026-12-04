"""Interfaz de línea de comandos del transcriptor."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from transcriber.config import TranscriptionConfig
from transcriber.engine import transcribe_file

SUPPORTED_EXTENSIONS = {".mp3", ".mp4"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="transcribir",
        description="Transcribe localmente un archivo .mp3 o .mp4 a un .sub.",
    )
    parser.add_argument("archivo", type=Path, help="Ruta al archivo de audio/video")
    parser.add_argument("-f", "--force", action="store_true")
    parser.add_argument(
        "--language", default=os.getenv("TRANSCRIBE_LANGUAGE", "es")
    )
    parser.add_argument("--model", default=os.getenv("TRANSCRIBE_MODEL", "small"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "vulkan"),
                        default=os.getenv("TRANSCRIBE_DEVICE", "cpu"))
    parser.add_argument(
        "--compute-type",
        default=os.getenv("TRANSCRIBE_COMPUTE_TYPE"),
        help="precisión CTranslate2 (por defecto int8 en CPU y float16 en CUDA)",
    )
    parser.add_argument(
        "--chunk-seconds",
        type=int,
        default=int(os.getenv("TRANSCRIBE_CHUNK_SECONDS", "600")),
    )
    parser.add_argument(
        "--beam-size",
        type=int,
        default=int(os.getenv("TRANSCRIBE_BEAM_SIZE", "5")),
    )
    parser.add_argument("--cpu-threads", type=int,
                        default=int(os.getenv("TRANSCRIBE_CPU_THREADS", "4")))
    parser.add_argument(
        "--overlap-seconds",
        type=float,
        default=float(os.getenv("TRANSCRIBE_OVERLAP_SECONDS", "1")),
    )
    return parser


def confirm_overwrite(output: Path, force: bool) -> bool:
    if not output.exists() or force:
        return True
    if not sys.stdin.isatty():
        print(
            f"El archivo de salida ya existe: {output}. "
            "Use --force para sobrescribirlo.",
            file=sys.stderr,
        )
        return False
    answer = input(f"{output} ya existe. ¿Sobrescribir? [s/N] ").strip().lower()
    return answer in {"s", "si", "sí", "y", "yes"}


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    source = args.archivo.expanduser()

    if not source.is_file():
        parser.error(f"no existe el archivo: {source}")
    if source.suffix.lower() not in SUPPORTED_EXTENSIONS:
        parser.error("solo se admiten archivos .mp3 y .mp4")

    output = source.with_suffix(".sub")
    if not confirm_overwrite(output, args.force):
        return 1

    config = TranscriptionConfig(
        model=args.model,
        language=args.language,
        device=args.device,
        compute_type=args.compute_type,
        chunk_seconds=args.chunk_seconds,
        beam_size=args.beam_size,
        cpu_threads=args.cpu_threads,
        overlap_seconds=args.overlap_seconds,
    )

    try:
        count = transcribe_file(source, output, config)
    except (OSError, subprocess.CalledProcessError, RuntimeError, ValueError) as exc:
        detail = getattr(exc, "stderr", None)
        message = detail.strip() if isinstance(detail, str) and detail.strip() else str(exc)
        print(f"Error al transcribir: {message}", file=sys.stderr)
        return 1

    print(f"Transcripción guardada: {output} ({count} segmentos)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
