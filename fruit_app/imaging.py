from functools import lru_cache
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from .catalog import FRUITS


class ImageError(ValueError):
    pass


def read_photo(data: bytes) -> Image.Image:
    try:
        with Image.open(BytesIO(data)) as source:
            if source.format not in {"JPEG", "PNG"}:
                raise ImageError("Выберите фотографию в формате JPEG или PNG.")
            if source.width * source.height > 32_000_000:
                raise ImageError("Уменьшите фотографию до 32 мегапикселей.")
            source.load()
            return ImageOps.exif_transpose(source).convert("RGB")
    except ImageError:
        raise
    except ModuleNotFoundError as exc:
        # Ultralytics tries its optional HEIF decoder after an unrecognizable file.
        if exc.name != "pi_heif":
            raise
        raise ImageError("Не удалось открыть фотографию. Выберите исправный JPEG или PNG.") from exc
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ImageError("Не удалось открыть фотографию. Выберите исправный JPEG или PNG.") from exc


@lru_cache(maxsize=32)
def label_font(size):
    return ImageFont.truetype(Path(__file__).with_name("assets") / "DejaVuSans.ttf", size)


def annotate(image, result):
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    scale = max(1, round(min(image.size) / 260))
    font = label_font(max(12, round(min(image.size) / 23)))
    for detection in result["detections"]:
        fruit = FRUITS[detection["label"]]
        x1, y1, x2, y2 = detection["bbox_xyxy"]
        draw.rectangle((int(x1), int(y1), min(int(x2), image.width - 1), min(int(y2), image.height - 1)),
                       outline=fruit.color, width=scale)
        text = f'{fruit.singular} {detection["confidence"]:.0%}'
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        width, height = right - left + 6, bottom - top + 6
        x = max(0, min(x1, image.width - width))
        y = y1 - height if y1 >= height else y1
        draw.rectangle((x, y, x + width, y + height), fill=fruit.color)
        draw.text((x + 3 - left, y + 3 - top), text, font=font, fill="white")
    return canvas


def png_bytes(image):
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()
