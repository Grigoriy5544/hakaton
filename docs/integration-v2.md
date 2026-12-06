# Подключение fruit-yolo11s-dfv16-v2.1

Профиль v2.1 входит в `main` и в проверенный тег `app-v2.1-rc1`. Streamlit и CLI вызывают `fruit_cv.detect`. Оба процесса выбирают v2.1 через `FRUIT_CV_CONFIG=configs/detector-v2.yaml`. Команды выполняются из корня клона. [Как получить код и запустить сайт](../README.md#запуск-приложения).

## Установка

Скачайте архив и `SHA256SUMS` из [релиза модели](https://github.com/Grigoriy5544/hakaton/releases/tag/fruit-yolo11s-v2.1). Положите оба файла в `data/model-download/` внутри клона. Если установлен GitHub CLI, скачайте их командой ниже.

```sh
gh release download fruit-yolo11s-v2.1 --repo Grigoriy5544/hakaton --pattern fruit-yolo11s-v2.1-handoff.zip --pattern SHA256SUMS --dir data/model-download
```

В macOS или Linux проверьте архив и распакуйте комплект.

```bash
(cd data/model-download && shasum -a 256 -c SHA256SUMS && unzip fruit-yolo11s-v2.1-handoff.zip -d ../fruit-yolo11s-v2.1) &&
  mkdir -p weights &&
  cp data/fruit-yolo11s-v2.1/weights/*.pt weights/ &&
  uv sync --locked
```

В Linux можно использовать `sha256sum -c SHA256SUMS`. В Windows воспользуйтесь PowerShell.

```powershell
$expected = (Get-Content data/model-download/SHA256SUMS -Raw).Trim() -split '\s+'
$actual = (Get-FileHash data/model-download/fruit-yolo11s-v2.1-handoff.zip -Algorithm SHA256).Hash
if ($actual -ne $expected[0]) { throw "SHA-256 архива не совпадает" }
Expand-Archive data/model-download/fruit-yolo11s-v2.1-handoff.zip -DestinationPath data/fruit-yolo11s-v2.1
New-Item -ItemType Directory -Force weights | Out-Null
Copy-Item data/fruit-yolo11s-v2.1/weights/*.pt weights/
uv sync --locked
```

Файл `configs/detector-v2.yaml` содержит пути и SHA-256 обоих чекпойнтов. Детектор проверяет их при загрузке.

| Вес | SHA-256 |
|---|---|
| `fruit-yolo11s-dfv16-v2.pt` | `7a08b13694a055eec8f75c25ee83a2a0b4c54bd3e3b8ce93cbf06771fbddac89` |
| `fruit-yolo11s-openimages-v2.pt` | `eba1511a12423f9b6ef835117326f36b5a30455845a1dd9da7efde7e6d6ac54b` |

## Контрольный прогон

В macOS и Linux выполните команды ниже. Флаг `--count 4` указывает на четыре файла из комплекта.

```bash
export FRUIT_CV_CONFIG=configs/detector-v2.yaml
uv run --locked python -m fruit_cv.cli --input data/fruit-yolo11s-v2.1/check --output results/check-v2.1.json
uv run --locked python -m scripts.check_batch --input data/fruit-yolo11s-v2.1/check --output results/check-v2.1.json --count 4
```

В PowerShell установите `$env:FRUIT_CV_CONFIG = "configs/detector-v2.yaml"` и выполните обе команды `uv run`.

| Файл | Ожидаемые счётчики |
|---|---|
| `sample.jpg` | 2 яблока и 1 груша |
| `exif.jpg` | 2 яблока и 1 груша |
| `banana-bunch.png` | 3 банана |
| `empty.png` | 0 по каждому виду |

Все четыре записи должны иметь `status: "ok"` и `model_version: "fruit-yolo11s-dfv16-v2.1"`. Эталонный JSON лежит в `expected_batch.json` комплекта. На одной машине сравните все поля ответа сайта и CLI. С эталоном с другой платформы сначала сверяйте счётчики и классы. Небольшие расхождения координат и уверенности между системами измерены [в отчёте приёмки](app.md#приёмка-v21-на-windows-5-декабря-2026-года).

## Конкурсный прогон

Фактически полученный архив `to_test` содержит 367 изображений. Распакуйте его и передайте каталог `to_test/images` в обе команды. Запускайте их из корня проекта с весами из релиза.

В macOS и Linux:

```bash
export FRUIT_CV_CONFIG=configs/detector-v2.yaml
uv run --locked python -m fruit_cv.cli --input to_test/images --output results/competition-v2.1.json
uv run --locked python -m scripts.check_batch --input to_test/images --output results/competition-v2.1.json --count 367
```

В Windows (PowerShell):

```powershell
$env:FRUIT_CV_CONFIG = "configs/detector-v2.yaml"
uv run --locked python -m fruit_cv.cli --input to_test/images --output results/competition-v2.1.json
uv run --locked python -m scripts.check_batch --input to_test/images --output results/competition-v2.1.json --count 367
```

Проверка сверяет имена, количество, статусы и версию модели. Результат CLI имеет внутренний формат приложения. При передаче следуйте формату, который выдали организаторы, и сохраняйте предсказания для всех входных кадров. [Фактический результат и метрики](competition-results.md).

## Что проверяет исправление

Основной YOLO11s использует размер 640 px, confidence 0,48 и NMS IoU 0,60. Если основной детектор нашёл грушу, второй YOLO11s проверяет бананы. Коррекция срабатывает при двух или более бананах с уверенностью от 0,34 и пересечении хотя бы одного из них с рамкой груши при IoU ≥ 0,55. Первый проход убирает конфликтующие рамки груш, а также рамки бананов, дублирующие кандидатов второго прохода при IoU ≥ 0,50.

На контрольной связке предыдущий кандидат возвращал одну грушу. v2.1 возвращает три отдельные рамки бананов. На 239 отложенных фото из четырёх наборов исправление сохранило прежние детекции и счётчики. На внутренней валидации улучшило один кадр, с 65 до 66 точных кадров из 98. Рамки и счётчики из этих наборов описаны в отчёте релиза.

Модель обучена на публичных фото [Open Images V7](https://storage.googleapis.com/openimages/web/download_v7.html) и [DFV16](https://doi.org/10.5281/zenodo.22783222). По каждому кадру доступны автор, лицензия и исходная публикация. Полные исходные записи лежат в `dataset-provenance.zip` внутри комплекта. [Реестр фотографий](photo-sources.md) · [Отчёт основного эксперимента](experiment-11s-expansion.md) · [Команды и журнал обучения](training-v2.md).
