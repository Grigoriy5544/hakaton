"""Shared fruit inference and JSON serialization."""
from dataclasses import dataclass
from functools import lru_cache
from hashlib import file_digest
from math import isfinite
import os
from pathlib import Path
from threading import Lock

import yaml
from PIL import Image

CLASSES = ("apple", "banana", "pear", "orange")
CLASS_IDS = {label: index for index, label in enumerate(CLASSES, start=1)}
COLLECTION_CONFIDENCE = 0.001
CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "detector.yaml"
CONFIG_ENV = "FRUIT_CV_CONFIG"


class DetectorError(RuntimeError):
    """Weights, settings or inference failed."""


@dataclass(frozen=True)
class BananaRefinement:
    weights: Path
    weights_sha256: str
    confidence: float
    pear_iou: float


@dataclass(frozen=True)
class DetectorConfig:
    weights: Path
    weights_sha256: str
    model_version: str
    imgsz: int
    confidence: float
    nms_iou: float
    max_det: int
    device: str
    class_confidence: dict[str, float] | None = None
    cross_class_iou: float | None = None
    banana_refinement: BananaRefinement | None = None


def read_config(path: Path = CONFIG_PATH) -> DetectorConfig:
    try:
        values = yaml.safe_load(path.read_text(encoding="utf-8"))
        refinement = values.get("banana_refinement") if isinstance(values, dict) else None
        if refinement is not None:
            values["banana_refinement"] = BananaRefinement(**{
                **refinement,
                "weights": (path.parent / refinement["weights"]).resolve(),
            })
        config = DetectorConfig(**{
            **values,
            "weights": (path.parent / values["weights"]).resolve(),
        })
        if not (COLLECTION_CONFIDENCE <= config.confidence <= 1):
            raise ValueError("confidence вне допустимого диапазона")
        if not 0 < config.nms_iou <= 1 or config.imgsz < 32 or config.max_det < 1:
            raise ValueError("некорректные настройки инференса")
        if len(config.weights_sha256) != 64:
            raise ValueError("нужна контрольная сумма SHA-256 весов")
        if config.class_confidence is not None and (
            set(config.class_confidence) != set(CLASSES)
            or any(not COLLECTION_CONFIDENCE <= score <= 1 for score in config.class_confidence.values())
        ):
            raise ValueError("нужны допустимые пороги уверенности для всех четырёх классов")
        if config.cross_class_iou is not None and not 0 < config.cross_class_iou <= 1:
            raise ValueError("cross_class_iou вне допустимого диапазона")
        refinement = config.banana_refinement
        if refinement is not None and (
            len(refinement.weights_sha256) != 64
            or not COLLECTION_CONFIDENCE <= refinement.confidence <= 1
            or not 0 < refinement.pear_iou <= 1
        ):
            raise ValueError("некорректные настройки уточнения бананов")
        return config
    except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError) as error:
        raise DetectorError(f"Конфигурация детектора {path}: {error}") from error


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def load_checkpoint(path: Path):
    """Load a local checkpoint with Ultralytics network features disabled."""
    if not path.is_file():
        raise FileNotFoundError(path)
    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    from ultralytics import YOLO

    return YOLO(str(path.resolve()), task="detect")


def predict(model, image, *, imgsz, nms_iou, max_det, device):
    """Collect target classes after class-aware NMS, using the checkpoint's names."""
    available = {idx: label for idx, label in model.names.items() if label in CLASS_IDS}
    results = model.predict(
        image, imgsz=imgsz, conf=COLLECTION_CONFIDENCE, iou=nms_iou,
        max_det=max_det, device=device, classes=list(available),
        agnostic_nms=False, verbose=False, save=False,
    )
    boxes = results[0].boxes.cpu()
    detections = []
    for xyxy, score, index in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist(), strict=True):
        label = available[int(index)]
        if not all(isfinite(value) for value in [*xyxy, score]) or not 0 <= score <= 1:
            raise DetectorError("Модель вернула недопустимые координаты или уверенность")
        x0, y0, x1, y1 = xyxy
        x0, x1 = max(0.0, x0), min(float(image.width), x1)
        y0, y1 = max(0.0, y0), min(float(image.height), y1)
        if x1 > x0 and y1 > y0:
            detections.append({
                "class_id": CLASS_IDS[label], "label": label,
                "confidence": score, "bbox_xyxy": [x0, y0, x1, y1],
            })
    return sorted(detections, key=lambda d: (-d["confidence"], d["class_id"], d["bbox_xyxy"]))


def box_iou(a, b):
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    overlap = max(0, min(ax1, bx1) - max(ax0, bx0)) * max(0, min(ay1, by1) - max(ay0, by0))
    union = (ax1-ax0)*(ay1-ay0) + (bx1-bx0)*(by1-by0) - overlap
    return overlap / union if union else 0


def keep_candidates(candidates, confidence, class_confidence=None, cross_class_iou=None):
    """Apply the configured thresholds and remove near-identical cross-class boxes."""
    filtered = [d for d in candidates if d["confidence"] >=
                (class_confidence[d["label"]] if class_confidence is not None else confidence)]
    if cross_class_iou is None:
        return filtered
    keep = []
    for candidate in sorted(filtered, key=lambda d: -d["confidence"]):
        if not any(other["label"] != candidate["label"] and
                   box_iou(candidate["bbox_xyxy"], other["bbox_xyxy"]) >= cross_class_iou
                   for other in keep):
            keep.append(candidate)
    return keep


def refine_banana_bunch(detections, candidates, confidence, pear_iou):
    """Resolve a pear/banana conflict when the specialist sees a bunch."""
    bananas = [d for d in candidates if d["label"] == "banana" and d["confidence"] >= confidence]
    if len(bananas) < 2:
        return detections
    conflicts = [d for d in detections if d["label"] == "pear" and
                 any(box_iou(d["bbox_xyxy"], b["bbox_xyxy"]) >= pear_iou for b in bananas)]
    if not conflicts:
        return detections
    kept = [d for d in detections if d not in conflicts and not (
        d["label"] == "banana"
        and any(box_iou(d["bbox_xyxy"], b["bbox_xyxy"]) >= 0.50 for b in bananas)
    )]
    return sorted(kept + bananas, key=lambda d: (-d["confidence"], d["class_id"], d["bbox_xyxy"]))


def build_result(image, candidates, confidence, model_version, class_confidence=None, cross_class_iou=None):
    detections = keep_candidates(candidates, confidence, class_confidence, cross_class_iou)
    counts = dict.fromkeys(CLASSES, 0)
    for detection in detections:
        counts[detection["label"]] += 1
    return {
        "width": image.width, "height": image.height,
        "detections": detections, "counts": counts, "model_version": model_version,
    }


def _verified_checkpoint(weights: Path, expected_sha256: str):
    if not weights.is_file():
        raise DetectorError(f"Файл весов отсутствует: {weights}")
    if sha256(weights) != expected_sha256:
        raise DetectorError(f"Контрольная сумма весов не совпала: {weights}")
    model = load_checkpoint(weights)
    if tuple(model.names.values()) != CLASSES:
        raise DetectorError(f"Классы весов не совпали с контрактом: {model.names}")
    return model


@lru_cache(maxsize=1)
def _load_detector(config_path: Path):
    config = read_config(config_path)
    model = _verified_checkpoint(config.weights, config.weights_sha256)
    refinement = config.banana_refinement
    specialist = _verified_checkpoint(refinement.weights, refinement.weights_sha256) if refinement else None
    return model, config, specialist


_INFERENCE_LOCK = Lock()


def detect(image: Image.Image) -> dict:
    """Return a JSON-compatible result for an EXIF-oriented PIL RGB image."""
    if image.mode != "RGB":
        raise ValueError("Детектор ожидает изображение RGB после поворота по EXIF")
    with _INFERENCE_LOCK:
        try:
            config_path = Path(os.environ.get(CONFIG_ENV) or CONFIG_PATH).resolve()
            model, config, specialist = _load_detector(config_path)
            options = {"imgsz": config.imgsz, "nms_iou": config.nms_iou,
                       "max_det": config.max_det, "device": config.device}
            detections = keep_candidates(
                predict(model, image, **options), config.confidence,
                config.class_confidence, config.cross_class_iou,
            )
            refinement = config.banana_refinement
            if refinement and any(row["label"] == "pear" for row in detections):
                detections = refine_banana_bunch(
                    detections, predict(specialist, image, **options), refinement.confidence, refinement.pear_iou,
                )
        except DetectorError:
            raise
        except Exception as error:
            raise DetectorError(f"Ошибка запуска модели: {error}") from error
    return build_result(image, detections, 0, config.model_version)
