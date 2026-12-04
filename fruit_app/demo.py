"""Контрольные сцены. Геометрия известна до запуска тестового адаптера."""
from math import ceil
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


def layout(scene, size):
    width, height = size
    labels = SCENES[scene][1]
    cols = min(5, len(labels)) or 1
    rows = ceil(len(labels) / cols) or 1
    cell_w, cell_h = width * .88 / cols, height * .78 / rows
    for i, label in enumerate(labels):
        cx = width * .06 + (i % cols + .5) * cell_w
        cy = height * .11 + (i // cols + .5) * cell_h
        radius = min(cell_w * .38, cell_h * .40)
        yield label, [max(0, int(cx - radius)), max(0, int(cy - radius)),
                      min(width, ceil(cx + radius)), min(height, ceil(cy + radius))]


def control_image(scene, size=(1000, 560)):
    image = Image.new("RGB", size, "#e7e1d6")
    draw = ImageDraw.Draw(image)
    width, height = size
    draw.rounded_rectangle((12, 12, width - 12, height - 12), radius=38,
                           fill="#f7f3e8", outline="#cbbfa9", width=5)
    for label, (x, y, right, bottom) in layout(scene, size):
        w, h = right - x, bottom - y
        def points(coords):
            return [(x + a*w, y + b*h) for a, b in coords]
        if label == "banana":
            draw.polygon(points([(0,.34),(.14,.57),(.36,.66),(.61,.60),(.80,.41),
                                 (.91,.16),(1,0),(.98,.37),(.86,.65),(.64,.88),
                                 (.36,1),(.14,.87),(.03,.65)]), fill="#e6b943")
            draw.line(points([(.05,.46),(.22,.72),(.43,.78),(.66,.68),(.84,.48)]),
                      fill="#f6d567", width=3)
        elif label == "pear":
            draw.polygon(points([(.46,.13),(.65,.12),(.69,.44),(.92,.66),(.96,.82),
                                 (.81,.96),(.36,1),(.08,.88),(.02,.71),(.19,.51),
                                 (.34,.36)]), fill="#a2b857")
            draw.line(points([(.53,.19),(.61,0)]), fill="#665035", width=5)
        elif label == "apple":
            draw.ellipse(points([(0,.16),(.73,1)]), fill="#c74a46")
            draw.ellipse(points([(.28,.11),(1,.99)]), fill="#c74a46")
            draw.ellipse(points([(.13,.25),(.25,.43)]), fill="#e98374")
            draw.line(points([(.49,.24),(.54,.02)]), fill="#684633", width=5)
            draw.ellipse(points([(.54,.01),(.84,.14)]), fill="#497a43")
        else:
            draw.ellipse((x,y,right,bottom), fill="#e59437")
            draw.ellipse(points([(.18,.16),(.33,.31)]), fill="#f2bc74")
            draw.ellipse(points([(.49,.02),(.58,.08)]), fill="#768145")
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
