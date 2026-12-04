from io import StringIO
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from transcriber.config import TranscriptionConfig
from transcriber.backends.vulkan import VulkanError
from transcriber.engine import transcribe_file
from transcriber.hardware import validate_device
from transcriber.subtitles import format_timestamp


class TranscribirTests(unittest.TestCase):
    def test_configuracion_cuda_valida(self):
        config = TranscriptionConfig(device="cuda", compute_type="float16")
        config.validate()
        validate_device(config.device)

    def test_rechaza_dispositivo_no_soportado(self):
        with self.assertRaisesRegex(ValueError, "Dispositivo no soportado"):
            validate_device("metal")

    def test_timestamp_admite_horas_largas(self):
        self.assertEqual(format_timestamp(3661.234), "01:01:01,234")

    def test_auto_reinicia_en_cpu_si_falla_vulkan(self):
        config = TranscriptionConfig(device="auto")
        cpu_backend = Mock()
        with (
            patch("transcriber.engine.vulkan_available", return_value=True),
            patch("transcriber.engine.VulkanBackend", return_value=Mock()),
            patch("transcriber.engine.FasterWhisperBackend", return_value=cpu_backend),
            patch(
                "transcriber.engine._transcribe_file",
                side_effect=[VulkanError("GPU no disponible"), 2],
            ) as run,
        ):
            count = transcribe_file(
                Path("entrada.mp4"), Path("salida.sub"), config, progress=StringIO()
            )

        self.assertEqual(count, 2)
        self.assertEqual(run.call_count, 2)
        self.assertEqual(run.call_args.args[2].device, "cpu")

    def test_vulkan_recibe_limite_que_incluye_el_solapamiento(self):
        config = TranscriptionConfig(device="auto")
        with (
            patch("transcriber.engine.vulkan_available", return_value=True),
            patch("transcriber.engine.VulkanBackend") as vulkan_backend,
            patch("transcriber.engine._transcribe_file", return_value=1),
        ):
            transcribe_file(
                Path("entrada.mp3"), Path("salida.sub"), config, progress=StringIO()
            )

        self.assertEqual(
            vulkan_backend.call_args.kwargs["max_audio_seconds"],
            config.chunk_seconds + config.overlap_seconds,
        )


if __name__ == "__main__":
    unittest.main()
