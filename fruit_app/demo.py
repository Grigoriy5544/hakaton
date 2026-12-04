"""Контрольные сцены. Геометрия известна до запуска тестового адаптера."""
from functools import lru_cache
from math import ceil
from pathlib import Path
from PIL import Image, ImageDraw

from .catalog import FRUITS

SCENES = {
    "mixed": ("Лоток с разными фруктами", ["apple", "banana", "pear", "orange"]),
    "single": ("Одно яблоко", ["apple"]),
    "bananas": ("Три банана", ["banana"] * 3),
    "empty": ("Пустой лоток", []),
    "many": ("Двадцать фруктов", list(FRUITS) * 5),
    "error": ("Ошибка обработки", ["orange"]),
}


@lru_cache(maxsize=4)
def sprite(label):
    with Image.open(Path(__file__).with_name("assets") / f"{label}.png") as source:
        return source.convert("RGBA")


def layout(scene, size):
    width, height = size
    labels = SCENES[scene][1]
    cols = min(5, len(labels)) or 1
    rows = ceil(len(labels) / cols) or 1
    cell_w, cell_h = width * .88 / cols, height * .78 / rows
    for i, label in enumerate(labels):
        cx = width * .06 + (i % cols + .5) * cell_w
        cy = height * .11 + (i // cols + .5) * cell_h
        obj = sprite(label)
        scale = min(cell_w * .80 / obj.width, cell_h * .84 / obj.height)
        w, h = max(1, round(obj.width * scale)), max(1, round(obj.height * scale))
        x = max(0, min(width - w, round(cx - w / 2)))
        y = max(0, min(height - h, round(cy - h / 2)))
        yield label, [x, y, x + w, y + h]


def control_image(scene, size=(1000, 480)):
    image = Image.new("RGB", size, "#e1dbd0")
    draw = ImageDraw.Draw(image)
    width, height = size
    for inset, fill in [(10, "#c8bfaa"), (13, "#f7f3e8"), (26, "#e3daca"), (29, "#f4efe4")]:
        draw.rounded_rectangle((inset, inset, width - inset, height - inset),
                               radius=35, fill=fill)
    for label, (x, y, right, bottom) in layout(scene, size):
        obj = sprite(label).resize((right - x, bottom - y), Image.Resampling.LANCZOS)
        image.paste(obj, (x, y), obj)
    return image


def detect(image, scene="mixed"):
    if scene == "error":
        raise RuntimeError("Искусственная ошибка контрольного сценария")
    counts = dict.fromkeys(FRUITS, 0)
    detections = []
    for i, (label, box) in enumerate(layout(scene, image.size)):
        counts[label] += 1
        detections.append(dict(class_id=FRUITS[label].id, label=label,
                               confidence=round(.96 - (i % 5) * .02, 2), bbox_xyxy=box))
    return dict(width=image.width, height=image.height, detections=detections,
                counts=counts, model_version="mock-v1")
