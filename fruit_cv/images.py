"""Decode the same oriented RGB pixels for the application and the CLI."""
from os import PathLike
from typing import BinaryIO

from PIL import Image, ImageOps


def load_image(source: str | PathLike[str] | BinaryIO) -> Image.Image:
    with Image.open(source, formats=("JPEG", "PNG")) as decoded:
        return ImageOps.exif_transpose(decoded).convert("RGB")
