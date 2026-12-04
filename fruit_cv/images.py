"""Decode the same oriented RGB pixels for the application and the CLI."""
from os import PathLike
from typing import BinaryIO

from PIL import Image, ImageOps, UnidentifiedImageError


def load_image(source: str | PathLike[str] | BinaryIO) -> Image.Image:
    try:
        with Image.open(source, formats=("JPEG", "PNG")) as decoded:
            return ImageOps.exif_transpose(decoded).convert("RGB")
    except ModuleNotFoundError as error:
        # Ultralytics patches Pillow's opener and tries HEIF after a failed decode.
        if error.name != "pi_heif":
            raise
        raise UnidentifiedImageError("Не удалось декодировать JPEG или PNG") from error
