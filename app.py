import logging
import os
import sqlite3
import sys
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import streamlit as st

from fruit_app import demo, storage
from fruit_app.catalog import FRUITS
from fruit_app.detector import DetectorUnavailable, analyze
from fruit_app.export import export_json
from fruit_app.imaging import ImageError, annotate, png_bytes, read_photo
from fruit_app.nutrition import SOURCE, SOURCE_URL, calculate_portion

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
    st.html("".join(
        f'<div class="fruit-row"><span><i style="background:{fruit.color}"></i>'
        f'{fruit.plural}</span><b>{counts[label]}</b></div>'
        for label, fruit in FRUITS.items()
    ))


def quantity(value):
    return f"{value:.2f}".rstrip("0").rstrip(".").replace(".", ",")


def portion_inputs(state):
    st.subheader("Масса порции")
    st.caption("Введите вес съедобной части каждого вида в граммах. Для отсутствующих в порции оставьте 0.")
    columns = st.columns(2)
    masses = {}
    previous = state.get("nutrition", {}).get("masses_g", {})
    for i, (label, fruit) in enumerate(FRUITS.items()):
        masses[label] = columns[i % 2].number_input(
            f"{fruit.plural}, г", min_value=0.0, max_value=float(2**53 - 1),
            value=float(previous.get(label, 0)),
            step=1.0, format="%.2f", key=f"mass-{state['id']}-{label}",
        )
    return calculate_portion(masses)


def nutrition_panel(values, *, saved):
    with st.expander("Масса и КБЖУ", expanded=True):
        st.markdown(f'**{quantity(values["mass_g"])} г** · **{quantity(values["kcal"])} ккал**')
        st.text(f'Белки {quantity(values["protein_g"])} г · Жиры {quantity(values["fat_g"])} г\n'
                f'Углеводы {quantity(values["carbs_g"])} г')
        if values.get("method") == "manual":
            if saved:
                st.caption("Введённая масса: " + " · ".join(
                    f"{fruit.plural.lower()} {quantity(values['masses_g'][label])} г"
                    for label, fruit in FRUITS.items()
                ))
        else:
            st.caption("В этой записи использована средняя масса плода.")
        st.caption(f'Справочные значения на 100 г: '
                   f'[{values.get("source", SOURCE)}]({values.get("source_url", SOURCE_URL)}).')


def analysis_page():
    scene = None
    if DEMO:
        st.caption("**Тестовый режим** · Рамки и счётчики заданы выбранным сценарием.")
        files, scenarios = st.columns([1.7, 1], gap="large")
        scene = scenarios.selectbox("Контрольный сценарий", list(demo.SCENES),
                                    format_func=lambda key: demo.SCENES[key][0])
        uploaded = files.file_uploader("Загрузите фотографию лотка")
    else:
        uploaded = st.file_uploader("Загрузите фотографию лотка")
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
            if Path(filename).suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                raise ImageError("Выберите фотографию в формате JPEG или PNG.")
            state.update(preview=read_photo(data), data=data)
        except ImageError as exc:
            LOG.warning("Ошибка чтения изображения", exc_info=True)
            state["error"] = str(exc)
    state = st.session_state.analysis
    if "error" in state:
        st.error(state["error"])
        return

    photo, details = st.columns([1.7, 1], gap="large")
    with photo:
        st.image(state.get("marked", state["preview"]), width="stretch",
                 output_format="PNG" if "marked" in state else "auto")
        width, height = state["preview"].size
        st.caption(f"{filename} · {width} × {height} пикс.")
        if "result" in state and not state.get("saved"):
            state["nutrition"] = portion_inputs(state)
    with details:
        if "result" not in state:
            st.subheader("Фотография готова")
            st.caption("Проверьте кадр и запустите анализ.")
            if st.button("Запустить анализ", type="primary", width="stretch"):
                try:
                    with st.spinner("Обрабатываем изображение…"):
                        image, result = analyze(uploaded, state["preview"], scene)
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
            nutrition_panel(state["nutrition"], saved=state.get("saved", False))
            if state.get("saved"):
                st.success("Анализ сохранён в истории.")
            elif st.button("Сохранить анализ", type="primary", width="stretch"):
                try:
                    storage.save(DB, state["id"], filename, state["result"], state["nutrition"],
                                 state["data"], state["marked"])
                except (OSError, sqlite3.Error):
                    LOG.exception("Ошибка сохранения в SQLite")
                    st.error("Сохранить анализ не удалось. Проверьте свободное место и доступ к папке базы.")
                else:
                    state["saved"] = True
                    st.rerun()


def local_time(row):
    return datetime.fromisoformat(row["saved_at"]).astimezone().strftime("%d.%m.%Y %H:%M")


def history_page():
    try:
        rows = storage.records(DB)
        if not rows:
            st.info("История пока пуста. Сохраните результат на экране «Анализ».")
            return
        listing, selected = st.columns([1, 1.8], gap="large")
        with listing:
            st.subheader("Сохранённые анализы")
            entries = {row["id"]: row for row in rows}

            def title(record_id):
                row = entries[record_id]
                return f'{local_time(row)} · {row["filename"]} · {sum(row["counts"].values())} шт.'

            record_id = st.radio("Выберите запись", list(entries), format_func=title)
            row = entries[record_id]
            st.download_button("Скачать всю историю в JSON", export_json(rows),
                               "fruit-history.json", "application/json", on_click="ignore")
        with selected:
            st.image(storage.photo(DB, record_id), width="stretch", output_format="PNG")
            st.caption(f'{row["filename"]} · {row["width"]} × {row["height"]} пикс. · {local_time(row)}')
            if row["model_version"] == "mock-v1":
                st.caption("Тестовый режим · контрольные рамки")
            counters(row)
            if row["nutrition"]:
                nutrition_panel(row["nutrition"], saved=True)
            st.download_button("Скачать запись в JSON", export_json(row),
                               f"fruit-{record_id}.json", "application/json", on_click="ignore")
    except (sqlite3.Error, OSError, ValueError, LookupError):
        LOG.exception("Ошибка чтения истории")
        st.error("Не удалось открыть историю. Проверьте доступ к базе данных.")


heading, navigation = st.columns([2, 1], vertical_alignment="center")
heading.title("Фотоучёт фруктов")
page = navigation.radio("Раздел", ("Анализ", "История"), horizontal=True,
                        key="navigation", label_visibility="collapsed")
st.divider()
if page == "История":
    history_page()
else:
    analysis_page()
