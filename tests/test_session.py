import sqlite3
import sys
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from fruit_app import detector, storage


def test_rerun_save_retry_and_scene_change(monkeypatch, tmp_path):
    path = tmp_path / "history.sqlite3"
    monkeypatch.setenv("FRUIT_APP_DB", str(path))
    monkeypatch.setattr(sys, "argv", ["app.py", "--demo"])
    with patch.object(detector, "analyze", wraps=detector.analyze) as detect:
        app = AppTest.from_file("../app.py").run()
        app.button[0].click().run()
        assert detect.call_count == 1
        app.run()
        assert detect.call_count == 1
        app.number_input[0].set_value(125.5).run()
        assert detect.call_count == 1
        with patch.object(storage, "save", side_effect=sqlite3.OperationalError("locked")):
            app.button[0].click().run()
            assert "Сохранить анализ не удалось" in app.error[0].value
        app.button[0].click().run()
        app.run()
        row, = storage.records(path)
        assert row["nutrition"]["masses_g"]["apple"] == 125.5
        assert row["nutrition"]["kcal"] == 65.26
        assert detect.call_count == 1
        app.selectbox[0].select("empty").run()
        assert app.button[0].label == "Запустить анализ"
        app.button[0].click().run()
        assert all(widget.value == 0 for widget in app.number_input)
        assert not app.exception
