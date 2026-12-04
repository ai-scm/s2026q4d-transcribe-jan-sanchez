from contextlib import nullcontext
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import transcribir


class TranscribirTests(unittest.TestCase):
    def test_desplaza_recorta_y_ordena_los_tiempos_entre_bloques(self):
        def segment(start, end, text):
            return SimpleNamespace(start=start, end=end, text=text)

        options = SimpleNamespace(chunk_seconds=15, language="es", beam_size=3, no_vad=False)
        pcm = BytesIO(b"\x00\x00" * (16 * transcribir.SAMPLE_RATE))
        model = Mock()
        model.transcribe.side_effect = [
            (iter([segment(0.5, 16, "  primer\n texto  ")]), None),
            (iter([segment(-0.1, 0.75, "segundo"), segment(0.8, 1, " ")]), None),
        ]
        output = StringIO()
        with patch.object(transcribir, "decoded_audio", return_value=nullcontext(pcm)):
            count = transcribir.write_subtitles(Path("audio.mp3"), output, model, options)

        self.assertEqual(count, 2)
        self.assertEqual(output.getvalue(), "1\n00:00:00,500 --> 00:00:15,000\nprimer texto\n\n"
                                           "2\n00:00:15,000 --> 00:00:15,750\nsegundo\n\n")
        self.assertEqual([len(call.args[0]) for call in model.transcribe.call_args_list], [240_000, 16_000])

    def test_no_reemplaza_si_falla_una_transcripcion_forzada(self):
        def failed_write(source, output, model, args):
            output.write("resultado parcial")
            raise ValueError("pista dañada")

        self.check_failed_publication(failed_write, force=True, expected_error="pista dañada")

    def test_no_reemplaza_un_archivo_creado_por_otra_ejecucion(self):
        def concurrent_write(source, output, model, args):
            output.write("otro resultado")
            source.with_suffix(".sub").write_text("original", encoding="utf-8")
            return 1

        self.check_failed_publication(concurrent_write, force=False, expected_error="se creó durante")

    def check_failed_publication(self, write, force, expected_error):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            source = folder / "audio.mp3"
            source.touch()
            destination = source.with_suffix(".sub")
            if force:
                destination.write_text("original", encoding="utf-8")
            model = folder / "modelo"
            model.mkdir()
            for name in ("model.bin", "config.json", "tokenizer.json"):
                (model / name).touch()
            args = SimpleNamespace(input=source, model=model, force=force,
                                   device="cpu", compute_type="int8", cpu_threads=4)
            modules = {
                "faster_whisper": SimpleNamespace(WhisperModel=Mock()),
                "onnxruntime": SimpleNamespace(disable_telemetry_events=Mock()),
            }
            with (patch.dict("sys.modules", modules),
                  patch.object(transcribir, "write_subtitles", side_effect=write),
                  self.assertRaisesRegex(ValueError, expected_error)):
                transcribir.transcribe(args)
            self.assertEqual(destination.read_text(encoding="utf-8"), "original")
            self.assertFalse(list(folder.glob("*.tmp")))

    def test_confirmacion_interactiva_y_fuerza(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "audio.sub"
            output.touch()
            with patch("sys.stdin") as stdin, patch("sys.stderr", new_callable=StringIO) as stderr:
                stdin.isatty.return_value = True
                stdin.readline.return_value = "n\n"
                with self.assertRaisesRegex(ValueError, "cancelada"):
                    transcribir.allow_overwrite(output, False)
                self.assertIn("¿Sobrescribir?", stderr.getvalue())
                stdin.readline.return_value = "sí\n"
                self.assertTrue(transcribir.allow_overwrite(output, False))
                stdin.reset_mock()
                self.assertTrue(transcribir.allow_overwrite(output, True))
                stdin.readline.assert_not_called()


if __name__ == "__main__":
    unittest.main()
