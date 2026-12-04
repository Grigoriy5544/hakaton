import pytest
from PIL import Image

from scripts.openimages import write_json
from scripts.prepare_data import reviewed_rows, validate_quotas


def test_keeps_photo_and_annotation_sources_separate(tmp_path):
    photos = tmp_path / "photos"
    photos.mkdir()
    Image.new("RGB", (43, 29)).save(photos / "a.jpg")
    write_json(tmp_path / "candidates.json", [{
        "id": "a", "source_split": "train", "photo": {"landing_url": "https://example.test/a"},
        "annotations": {"source": "Open Images", "boxes": [
            {"label": "pear", "xyxy": [0.1, 0.1, 0.8, 0.9], "flags": ["IsGroupOf"]},
        ]},
    }])
    review = tmp_path / "review.json"
    write_json(review, [{"id": "a"}])
    with pytest.raises(ValueError, match="исправление"):
        reviewed_rows(tmp_path, review)
    replacement = [{"label": "pear", "xyxy": [0.3, 0.2, 0.8, 0.9]}]
    write_json(review, [{"id": "a", "boxes": replacement, "reason": "Проверили один различимый плод"}])
    rows = reviewed_rows(tmp_path, review)
    assert rows[0]["boxes"] == replacement
    assert rows[0]["annotations"]["boxes"][0]["flags"] == ["IsGroupOf"]
    assert rows[0]["photo"]["landing_url"] == "https://example.test/a"
    assert (rows[0]["width"], rows[0]["height"]) == (43, 29)
    with pytest.raises(ValueError, match="цель"):
        validate_quotas(rows)
