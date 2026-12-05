# Эксперимент с YOLO11s

`v1` остаётся зафиксированной версией приложения. Обучение и оценка эксперимента используют отдельные каталоги. Для сравнения сохранены четыре класса, размер входа 640 и настройки подавления рамок.

## Данные

Сохраняем 180 обучающих и 60 валидационных кадров `v1` в прежних частях. Дополнительные фотографии из исходного Open Images Train разделяем по авторам. При отборе просматриваем все добавляемые кадры и рамки. Неоднозначные общие рамки, пропуски на плотной выкладке, нарезка и неверные классы исключаются. У нескольких понятных связок заменяем одну групповую рамку отдельными рамками. В манифесте отдельно сохраняются исходные рамки, исправления, фотоисточник и лицензия. [Каталог Open Images V7](https://storage.googleapis.com/openimages/web/download_v7.html).

Отложенная проверка собрана из исходного Open Images Test. При её сборке исключены авторы из `v1`. При расширении train/val исключены авторы отложенной проверки. Проверки включают ID, нормализованную ссылку, SHA-256, пиксельный хеш и перцептивный хеш. Сетка проверки специально включает негативы и сложные сцены, так что итоговая доля точных кадров зависит от её состава. Фотографии организаторов в эксперименте не использовались.

Списки кандидатов, файлы решений ручного просмотра и атрибуция остаются в архиве данных вне Git. Скрипту отбора нужны исходные CSV из инструкции для `v1`, а для исходной части test также [рамки](https://storage.googleapis.com/openimages/v5/test-annotations-bbox.csv) и [метаданные](https://storage.googleapis.com/openimages/2018_04/test/test-images-with-rotation.csv) в `data/openimages-v2/raw`.

## Воспроизведение

```bash
uv sync --locked
uv run --locked python -m scripts.curate_v2 select train
uv run --locked python -m scripts.curate_v2 select test
uv run --locked python -m scripts.curate_v2 download train
uv run --locked python -m scripts.curate_v2 download test
uv run --locked python -m scripts.curate_v2 sheets train
uv run --locked python -m scripts.curate_v2 sheets test
```

`data/openimages-v2/decisions/{train,test}.json` фиксируют номера на листах, метки и исправления. Для повторного прогона используйте архивированную пару каталогов кандидатов и решений. После восстановления исходных фото:

```bash
uv run --locked python -m scripts.build_v2
uv run --locked python -m scripts.train --data data/dataset-v2/data.yaml --weights weights/yolo11s.pt --device mps --smoke --run runs/v2-smoke-11s
uv run --locked python -m scripts.train --data data/dataset-v2/data.yaml --weights weights/yolo11s.pt --device mps --run runs/v2-main-11s
uv run --locked python -m scripts.benchmark_v2 --candidate runs/v2-main-11s/fit/weights/best.pt --output runs/v2-benchmark
```

Для обучения использован [официальный файл YOLO11s](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt), SHA-256 `85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5`.

## Метод сравнения

На валидации выбираем порог кандидата по доле кадров с верными четырьмя счётчиками. При равенстве сравниваем средний MAE счёта по классам, затем Macro F1. Выпуск `v1` оценивается со своим зафиксированным порогом. Тестовые фотографии не участвуют ни в подборе порога, ни в выборе чекпойнта.

Показываем долю точных кадров с негативами и отдельно на положительных сценах, MAE общего счёта, средний MAE по классам, Macro F1, mAP, полноту бананов на связках и долю негативов с ложными находками. Для разницы долей точного счёта оцениваем интервал методом парного бутстрэпа по авторам. AP получаем из предсказаний на низком пороге. Точность, полноту и F1 фиксируем в рабочей точке при IoU ≥ 0,50. Время инференса считаем на CPU без первого вызова и без чтения фото.
