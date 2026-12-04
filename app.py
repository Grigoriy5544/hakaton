import logging
import os
import sys
from pathlib import Path
from uuid import uuid4

import streamlit as st

from fruit_app import demo
from fruit_app.catalog import FRUITS
from fruit_app.detector import DetectorUnavailable, analyze
from fruit_app.imaging import ImageError, annotate, png_bytes, read_photo

LOG = logging.getLogger("fruit_app")
ROOT = Path(__file__).resolve().parent
DEMO = "--demo" in sys.argv
DB = Path(os.environ.get("FRUIT_APP_DB", ROOT / "data" / "history.sqlite3"))

st.set_page_config(page_title="Фотоучёт фруктов", page_icon="🍐", layout="wide")
st.html((ROOT / "fruit_app" / "style.css").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def control_png(scene):
    return png_bytes(demo.control_image(scene))


def counters(result):
    counts = result["counts"]
    total = sum(counts.values())
    st.subheader(f"Всего фруктов · {total}" if total else "Фрукты не обнаружены")
    for label, fruit in FRUITS.items():
        st.html(f'<div class="fruit-row"><span><i style="background:{fruit.color}"></i>'
                f'{fruit.plural}</span><b>{counts[label]}</b></div>')


def analysis_page():
    scene = None
    if DEMO:
        st.info("Тестовый режим. Рамки и счётчики заданы выбранным сценарием.")
        scene = st.selectbox("Контрольный сценарий", list(demo.SCENES),
                             format_func=lambda key: demo.SCENES[key][0])
    uploaded = st.file_uploader("Загрузите фотографию лотка", type=["jpg", "jpeg", "png"])
    if uploaded is not None:
        key = (uploaded.file_id, scene)
        filename = uploaded.name
    elif DEMO:
        key = ("control", scene)
        filename = f"{demo.SCENES[scene][0]}.png"
    else:
        st.session_state.pop("analysis", None)
        st.caption("После загрузки вы сможете проверить фотографию и запустить анализ.")
        return

    if st.session_state.get("analysis", {}).get("key") != key:
        state = {"key": key}
        st.session_state.analysis = state
        data = uploaded.getvalue() if uploaded is not None else control_png(scene)
        try:
            state.update(preview=read_photo(data), data=data)
        except ImageError as exc:
            LOG.warning("Ошибка чтения изображения", exc_info=True)
            state["error"] = str(exc)
    state = st.session_state.analysis
    if "error" in state:
        st.error(state["error"])
        return

    photo, details = st.columns([1.7, 1], gap="large")
    with details:
        if "result" not in state:
            st.subheader("Фотография готова")
            st.caption("Проверьте кадр и запустите анализ.")
            if st.button("Запустить анализ", type="primary", width="stretch"):
                try:
                    with st.spinner("Обрабатываем изображение…"):
                        image, result = analyze(state["data"], state["preview"], scene)
                        marked = png_bytes(annotate(image, result))
                    state.update(result=result, marked=marked, id=str(uuid4()))
                except DetectorUnavailable as exc:
                    LOG.exception("Детектор недоступен")
                    st.error(str(exc))
                except Exception:
                    LOG.exception("Ошибка обработки фотографии")
                    st.error("Не удалось выполнить анализ. Попробуйте ещё раз или выберите другую фотографию.")
                else:
                    st.rerun()
        else:
            counters(state["result"])
    with photo:
        st.image(state.get("marked", state["preview"]), width="stretch")
        width, height = state["preview"].size
        st.caption(f"{filename} · {width} × {height} пикс.")


st.title("Фотоучёт фруктов")
analysis_page()
