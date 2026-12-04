"""Mide y valida el comando real desde el contenedor, con entradas de prueba nuevas."""

import argparse
import re
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


TIMESTAMP = r"(\d{2,}):([0-5]\d):([0-5]\d),(\d{3})"
INTERVAL = re.compile(f"{TIMESTAMP} --> {TIMESTAMP}")


def milliseconds(parts):
    hours, minutes, seconds, millis = map(int, parts)
    return 1000 * (3600 * hours + 60 * minutes + seconds) + millis


def check_subtitles(path, duration):
    entries = path.read_text(encoding="utf-8").strip().split("\n\n")
    previous_end = 0
    for index, entry in enumerate(entries, start=1):
        lines = entry.splitlines()
        if len(lines) < 3 or lines[0] != str(index) or not all(line.strip() for line in lines[2:]):
            raise ValueError(f"{path}: subtítulo vacío o numeración inválida en la entrada {index}")
        interval = INTERVAL.fullmatch(lines[1])
        if not interval:
            raise ValueError(f"{path}: formato de tiempo inválido en la entrada {index}")
        start = milliseconds(interval.groups()[:4])
        end = milliseconds(interval.groups()[4:])
        # Margen para redondeo, padding del códec y duración estimada del contenedor.
        if not previous_end <= start < end <= duration * 1000 + 250:
            raise ValueError(f"{path}: tiempo solapado o fuera del medio en la entrada {index}: {lines[1]}")
        previous_end = end
    return len(entries), previous_end


def validate(source):
    destination = source.with_suffix(".sub")
    if destination.exists() or destination.is_symlink():
        raise ValueError(f"Usa una entrada de prueba sin subtítulos previos: {destination}")
    duration = float(subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(source)],
        text=True,
    ))
    with TemporaryDirectory() as directory:
        timing = Path(directory) / "tiempo"
        subprocess.run(
            ["/usr/bin/time", "-f", "%e %M", "-o", str(timing), "transcribir", str(source)],
            stdin=subprocess.DEVNULL, check=True,
        )
        seconds, rss_kib = timing.read_text().split()

    count, last_end = check_subtitles(destination, duration)
    original_stat = destination.stat()
    second_run = subprocess.run(
        ["transcribir", str(source)], stdin=subprocess.DEVNULL, text=True, capture_output=True,
    )
    if second_run.returncode != 1 or "Ya existe" not in second_run.stderr or destination.stat() != original_stat:
        raise ValueError(f"{source}: la segunda ejecución no respetó la salida existente")

    elapsed = float(seconds)
    print(f"{source.name}: duración={duration:.2f} s; tiempo={elapsed:.2f} s; "
          f"RTF={elapsed / duration:.3f}; RSS máx.={int(rss_kib) / 1024:.1f} MiB; "
          f"entradas={count}; último fin={last_end / 1000:.3f} s; segunda ejecución protegida")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    for source in parser.parse_args().inputs:
        validate(source.absolute())
