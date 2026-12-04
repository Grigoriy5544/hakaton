import io

import pytest
from PIL import Image, UnidentifiedImageError

from fruit_cv import DetectorError
from fruit_cv.cli import run_batch
from fruit_cv.detector import build_result, read_config
from fruit_cv.images import load_image


def test_exif_rotation():
    with io.BytesIO() as data:
        image = Image.new("RGB", (30, 20))
        exif = image.getexif()
        exif[274] = 6
        image.save(data, format="JPEG", exif=exif)
        data.seek(0)
        decoded = load_image(data)
        assert decoded.size == (20, 30)
        assert decoded.mode == "RGB"
        assert not decoded.getexif().get(274)
        assert not data.closed


def test_missing_optional_heif_decoder_is_a_decode_error(monkeypatch):
    def patched_opener(*_args, **_kwargs):
        raise ModuleNotFoundError("No module named 'pi_heif'", name="pi_heif")

    monkeypatch.setattr(Image, "open", patched_opener)
    with pytest.raises(UnidentifiedImageError):
        load_image(io.BytesIO(b"bad"))


def test_incomplete_config_is_rejected(tmp_path):
    config = tmp_path / "detector.yaml"
    config.write_text("confidence: null\n", encoding="utf-8")
    with pytest.raises(DetectorError, match="Конфигурация"):
        read_config(config)


def test_threshold_and_zero_counts():
    score = 0.6
    frame = Image.new("RGB", (30, 20))
    bbox = {"label": "pear", "class_id": 3, "confidence": score, "bbox_xyxy": [1, 2, 3, 4]}
    result = build_result(frame, [bbox], score, "test")
    assert result["counts"] == {"apple": 0, "banana": 0, "pear": 1, "orange": 0}
    assert result["detections"] == [bbox]
    assert build_result(frame, [bbox], 0.9, "test")["detections"] == []


def test_batch_keeps_empty_images_and_damaged_files(tmp_path, monkeypatch):
    Image.new("RGB", (10, 20)).save(tmp_path / "empty.png")
    (tmp_path / "damaged.jpg").write_bytes(b"bad")
    (tmp_path / "skip.txt").write_text("skip", encoding="utf-8")

    def detect(image):
        return build_result(image, [], 0.5, "test")

    monkeypatch.setattr("fruit_cv.cli.detect", detect)
    rows = run_batch(tmp_path)
    assert [r["file"] for r in rows] == ["damaged.jpg", "empty.png"]
    assert rows[0]["status"] == "error"
    assert rows[1]["result"] == detect(load_image(tmp_path / "empty.png"))
