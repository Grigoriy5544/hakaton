from math import isfinite

from . import demo
from .catalog import FRUITS


class DetectorUnavailable(RuntimeError):
    pass


def number(value):
    return type(value) in (float, int) and isfinite(value)


def validate(result, size):
    """Проверяем контракт, сохраняя исходные рамки, уверенности и счётчики."""
    try:
        width, height = size
        if (result["width"], result["height"]) != size:
            raise ValueError("Размер ответа отличается от размера изображения")
        if not isinstance(result["model_version"], str) or not result["model_version"].strip():
            raise ValueError("Отсутствует версия модели")
        counts = result["counts"]
        if counts.keys() != FRUITS.keys() or any(type(n) is not int or n < 0 for n in counts.values()):
            raise ValueError("Некорректные счётчики")
        if not isinstance(result["detections"], list):
            raise ValueError("Ожидался список детекций")
        for item in result["detections"]:
            if item["class_id"] != FRUITS[item["label"]].id:
                raise ValueError("Класс и ID не совпадают")
            if not number(item["confidence"]) or not 0 <= item["confidence"] <= 1:
                raise ValueError("Некорректная уверенность")
            x1, y1, x2, y2 = item["bbox_xyxy"]
            if not all(number(v) for v in (x1, y1, x2, y2)) or not (
                0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height
            ):
                raise ValueError("Некорректные координаты")
    except (KeyError, AttributeError, IndexError, TypeError) as exc:
        raise ValueError("Нарушена структура ответа детектора") from exc
    return result


def analyze(uploaded_file, preview, scene=None):
    if scene is not None:
        image = preview
        result = demo.detect(image, scene)
    else:
        try:
            from fruit_cv import DetectorError, detect
            from fruit_cv.images import load_image
        except ImportError as exc:
            raise DetectorUnavailable("Модуль распознавания недоступен. Проверьте установку fruit_cv.") from exc
        try:
            uploaded_file.seek(0)
            image = load_image(uploaded_file)
            result = detect(image)
        except FileNotFoundError as exc:
            raise DetectorUnavailable("Файлы модели не найдены. Проверьте веса и конфигурацию детектора.") from exc
        except DetectorError as exc:
            raise DetectorUnavailable(
                "Не удалось запустить модель. Проверьте файл весов, его SHA-256 и настройки детектора."
            ) from exc
    return image, validate(result, image.size)
