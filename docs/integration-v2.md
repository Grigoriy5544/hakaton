# Подключение fruit-yolo11s-dfv16-v2.1

Модельная ветка `codex/fruit-model-v2` совместима с `integration/v1`. Streamlit и CLI вызывают тот же `fruit_cv.detect`. Выберите профиль v2.1 через `FRUIT_CV_CONFIG` при запуске. Профиль без этой переменной задан в `configs/detector.yaml`.

## Установка

После объединения ветки с интеграцией скачайте [комплект v2.1](https://github.com/Grigoriy5544/hakaton/releases/tag/fruit-yolo11s-v2.1). Для скачивания нужен доступ к приватному репозиторию.

```bash
gh release download fruit-yolo11s-v2.1 --repo Grigoriy5544/hakaton --pattern fruit-yolo11s-v2.1-handoff.zip
unzip fruit-yolo11s-v2.1-handoff.zip -d data/fruit-yolo11s-v2.1
mkdir -p weights
cp data/fruit-yolo11s-v2.1/weights/*.pt weights/
uv sync --locked
```

Файл `configs/detector-v2.yaml` содержит пути и SHA-256 обоих чекпойнтов. Детектор проверяет их при загрузке.

| Вес | SHA-256 |
|---|---|
| `fruit-yolo11s-dfv16-v2.pt` | `7a08b13694a055eec8f75c25ee83a2a0b4c54bd3e3b8ce93cbf06771fbddac89` |
| `fruit-yolo11s-openimages-v2.pt` | `eba1511a12423f9b6ef835117326f36b5a30455845a1dd9da7efde7e6d6ac54b` |

## Контрольный прогон

```bash
FRUIT_CV_CONFIG=configs/detector-v2.yaml uv run --locked python -m fruit_cv.cli \
  --input data/fruit-yolo11s-v2.1/check --output results/check-v2.1.json
FRUIT_CV_CONFIG=configs/detector-v2.yaml uv run --locked streamlit run app.py
```

На `sample.jpg` и `exif.jpg` ожидаются два яблока и одна груша, на `banana-bunch.png` — три банана, на `empty.png` — четыре нуля. Во всех ответах ожидается версия `fruit-yolo11s-dfv16-v2.1`. Полный ответ CLI лежит в `expected_batch.json` комплекта. В приложении загрузите те же фото в обычном режиме распознавания. Размеры, классы, счётчики и рамки сверяйте с JSON CLI.

Команда для конкурсного каталога использует тот же конфиг и те же веса после совместного выбора версии.

```bash
FRUIT_CV_CONFIG=configs/detector-v2.yaml uv run --locked python -m fruit_cv.cli \
  --input data/competition --output results/competition-v2.1.json
```

## Что проверяет исправление

Основной YOLO11s использует размер 640 px, confidence 0,48 и NMS IoU 0,60. Если основной детектор нашёл грушу, второй YOLO11s проверяет бананы. Коррекция срабатывает при двух или более бананах с уверенностью от 0,34 и пересечении хотя бы одного из них с рамкой груши при IoU ≥ 0,55. Пересекающиеся рамки первого прохода удаляются, а общая структура результата остаётся прежней.

На контрольной связке предыдущий кандидат возвращал одну грушу. v2.1 возвращает три отдельные рамки бананов. На 239 отложенных фото из четырёх наборов исправление сохранило прежние детекции и счётчики. На внутренней валидации улучшило один кадр, с 65 до 66 точных кадров из 98. Рамки и счётчики из этих наборов описаны в отчёте релиза.

Модель обучена на публичных фото [Open Images V7](https://storage.googleapis.com/openimages/web/download_v7.html) и [DFV16](https://doi.org/10.5281/zenodo.22783222). Индивидуальные источники и авторы лежат в `dataset-provenance.zip` внутри комплекта. [Отчёт основного эксперимента](experiment-11s-expansion.md).
