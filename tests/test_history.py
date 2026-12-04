import json
import sqlite3

import pytest

from fruit_app import demo, storage
from fruit_app.export import export_json
from fruit_app.imaging import annotate, png_bytes
from fruit_app.nutrition import calculate_portion


def test_persistence_history_and_exports(tmp_path):
    path = tmp_path / "nested" / "test.sqlite3"
    assert storage.records(path) == []
    expected = {}
    for scene in ("mixed", "empty"):
        image = demo.control_image(scene)
        raw = png_bytes(image)
        result = demo.detect(image, scene)
        masses = dict.fromkeys(result["counts"], 0 if scene == "empty" else 85)
        nutrition = calculate_portion(masses)
        marked = png_bytes(annotate(image, result))
        args = path, scene, "Кухня.png", result, nutrition, raw, marked
        storage.save(*args)
        storage.save(*args)
        expected[scene] = (result, nutrition, marked)
        with sqlite3.connect(path) as connection:
            assert connection.execute("SELECT original FROM analyses WHERE id=?", (scene,)).fetchone()[0] == raw

    rows = storage.records(path)
    assert [row["id"] for row in rows] == ["empty", "mixed"]
    for row in rows:
        result, nutrition, marked = expected[row["id"]]
        assert all(row[field] == value for field, value in result.items())
        assert row["nutrition"] == nutrition
        assert row["saved_at"].endswith("+00:00")
        assert storage.photo(path, row["id"]) == marked
        exported = export_json(row)
        assert "Кухня.png".encode("utf-8") in exported
        assert json.loads(exported) == row
    assert json.loads(export_json(rows)) == rows


def test_missing_record_and_failed_save(tmp_path):
    path = tmp_path / "test.db"
    with pytest.raises(LookupError):
        storage.photo(path, "missing")
    with pytest.raises(sqlite3.IntegrityError):
        storage.save(path, "x", "кадр.png", {}, {}, None, b"")
    assert storage.records(path) == []
    with pytest.raises((OSError, sqlite3.Error)):
        storage.records(path / "invalid")
