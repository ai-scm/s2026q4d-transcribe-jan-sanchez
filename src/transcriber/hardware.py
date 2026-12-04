"""Selección y validación de dispositivos de inferencia."""

from shutil import which

SUPPORTED_DEVICES = {"auto", "cpu", "cuda", "vulkan"}


def validate_device(device: str) -> None:
    if device not in SUPPORTED_DEVICES:
        choices = ", ".join(sorted(SUPPORTED_DEVICES))
        raise ValueError(f"Dispositivo no soportado: {device}. Opciones: {choices}")


def vulkan_available() -> bool:
    """Comprueba que la imagen incluye el worker Vulkan."""
    return which("transcribir-vulkan") is not None
