import io
import sys
import types
from copy import deepcopy

import pytest
from PIL import Image, ImageOps

from fruit_app import demo
from fruit_app.catalog import FRUITS
from fruit_app.detector import DetectorUnavailable, analyze, validate
from fruit_app.imaging import ImageError, annotate, read_photo
from fruit_app.nutrition import calculate_portion


def encoded(image, fmt="PNG", **settings):
    stream = io.BytesIO()
    image.save(stream, format=fmt, **settings)
    return stream.getvalue()


@pytest.mark.parametrize("scene,counts", [
    ("single", [1, 0, 0, 0]), ("mixed", [1, 1, 1, 1]), ("bananas", [0, 3, 0, 0]),
    ("many", [5, 5, 5, 5]), ("empty", [0, 0, 0, 0]),
])
def test_control_response_and_pixels(scene, counts):
    image = demo.control_image(scene)
    _, result = analyze(b"", image, scene)
    assert list(result["counts"].values()) == counts
    assert len(result["detections"]) == sum(counts)
    pixels = image.tobytes()
    rendered = annotate(image, result)
    assert image.tobytes() == pixels
    assert rendered.size == image.size
    if not sum(counts):
        assert rendered.tobytes() == pixels
    for detection in result["detections"]:
        x1, y1, x2, y2 = detection["bbox_xyxy"]
        assert rendered.getpixel((x1, (y1+y2)//2)) == Image.new(
            "RGB", (1, 1), FRUITS[detection["label"]].color).getpixel((0, 0))
        assert x2 <= image.width


def test_exif_rotation_and_rgb():
    image = Image.new("L", (40, 20), 210)
    image.paste(20, (0, 0, 20, 20))
    exif = Image.Exif()
    exif[274] = 6
    oriented = read_photo(encoded(image, "JPEG", exif=exif))
    assert oriented.mode == "RGB" and oriented.size == (20, 40)
    assert oriented.getpixel((10, 5))[0] < 30
    assert oriented.getpixel((10, 35))[0] > 200


@pytest.mark.parametrize("data", [b"", b"bad", encoded(Image.new("L", (8, 8)), "GIF"),
                                  encoded(Image.new("L", (64, 64)), "JPEG")[:200]])
def test_bad_files(data):
    with pytest.raises(ImageError):
        read_photo(data)


@pytest.fixture
def image():
    return Image.new("RGB", (48, 36))


@pytest.mark.parametrize("field,value", [
    ("confidence", 1.01), ("confidence", float("nan")), ("bbox_xyxy", [1, 2, 0, 3]),
    ("bbox_xyxy", [0, 0, 90, 90]), ("class_id", 4), ("label", "unknown"),
])
def test_bad_detection(image, field, value):
    result = demo.detect(image, "single")
    result["detections"][0][field] = value
    with pytest.raises(ValueError):
        validate(result, image.size)


@pytest.mark.parametrize("field,value", [
    ("width", 100), ("model_version", ""), ("counts", {"apple": 1}), ("detections", {}),
])
def test_bad_result(image, field, value):
    result = demo.detect(image)
    result[field] = value
    with pytest.raises(ValueError):
        validate(result, image.size)


def test_values_are_preserved(image):
    result = demo.detect(image, "single")
    result["detections"][0].update(confidence=.00001, bbox_xyxy=[.25, 1.2, 47.99, 36])
    before = deepcopy(result)
    assert validate(result, image.size) == before
    annotate(image, result)
    assert result == before


def test_demo_failure_and_unavailable_package(monkeypatch, image):
    with pytest.raises(RuntimeError):
        analyze(b"", image, "error")
    monkeypatch.setitem(sys.modules, "fruit_cv", None)
    with pytest.raises(DetectorUnavailable, match="fruit_cv"):
        analyze(b"", image)


def test_real_adapter_uses_supplied_loader_and_detector(monkeypatch, image):
    supplied = types.ModuleType("fruit_cv")
    supplied.DetectorError = type("DetectorError", (RuntimeError,), {})
    loaders = types.ModuleType("fruit_cv.images")
    loaders.load_image = lambda stream: ImageOps.mirror(read_photo(stream.read()))
    expected = demo.detect(image, "empty")
    expected["model_version"] = "integration-fixture"
    supplied.detect = lambda decoded: expected
    monkeypatch.setitem(sys.modules, "fruit_cv", supplied)
    monkeypatch.setitem(sys.modules, "fruit_cv.images", loaders)
    uploaded = io.BytesIO(encoded(image))
    uploaded.seek(0, 2)
    actual_image, result = analyze(uploaded, Image.new("RGB", (1, 1)))
    assert actual_image.size == image.size and result is expected

    def missing_weights(_):
        raise FileNotFoundError("weights.pt")
    supplied.detect = missing_weights
    with pytest.raises(DetectorUnavailable, match="веса"):
        analyze(uploaded, image)


def test_nutrition():
    masses = {"apple": 150, "banana": 80, "pear": 75.5, "orange": 100}
    result = calculate_portion(masses)
    assert result["masses_g"] == masses
    assert result["method"] == "manual"
    assert "USDA" in result["source"]
    assert [result[k] for k in ("mass_g", "kcal", "protein_g", "fat_g", "carbs_g")] == [
        405.5, 239.24, 2.47, 0.74, 62.24,
    ]


@pytest.mark.parametrize("value", [-1, float("inf"), float("nan"), True])
def test_invalid_portion(value):
    with pytest.raises(ValueError):
        calculate_portion({**dict.fromkeys(FRUITS, 0), "apple": value})
