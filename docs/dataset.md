# Подготовка данных

Используем [Open Images V7](https://storage.googleapis.com/openimages/web/download_v7.html). Каталог V7 ссылается на таблицы рамок, опубликованные в предыдущих версиях. В манифесте указываем, из какого файла взята аннотация, а авторство и лицензию фотографии берём из отдельной таблицы.

Скачать таблицы в `data/openimages/raw`.

| Файл | Источник |
|---|---|
| `classes.csv` | [Справочник классов](https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions-boxable.csv) |
| `train-boxes.csv` | [Рамки train](https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv) |
| `validation-boxes.csv` | [Рамки validation](https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv) |
| `train-images.csv` | [Метаданные train](https://storage.googleapis.com/openimages/2018_04/train/train-images-boxable-with-rotation.csv) |
| `validation-images.csv` | [Метаданные validation](https://storage.googleapis.com/openimages/2018_04/validation/validation-images-with-rotation.csv) |

```bash
uv run --locked python -m scripts.openimages select
uv run --locked python -m scripts.openimages download
uv run --locked python -m scripts.openimages sheets
```

Скрипт загружает отдельные фотографии кандидатов из зеркала CVDF. Начать можно с выборки, ограничив загрузку флагом `--limit` на каждую группу train/validation и positive/negative. Просмотрите листы из `data/openimages/review/` и откройте оригиналы сложных кадров в полном размере.

В положительных кадрах проверьте все целевые фрукты, пропуски и точность рамок. Каждый различимый плод в связке имеет свою рамку. Спорные по количеству и типу объекта сцены исключаем. Фотографии без целевых рамок считаются кандидатами в негативы. Подтвердите визуально отсутствие всех четырёх настоящих фруктов. Отдельно проверяйте фотографии подтверждённых муляжей и помечайте их `artificial`. Для учебных негативов и проверочных негативов используем публичные фотографии.

После проверки внесите только одобренные ID в `data/openimages/review.json`. Пример структуры с условным ID.

```json
[
  {"id": "0000000000000001", "tags": ["banana_bunch"]},
  {
    "id": "0000000000000002",
    "scene": "same-session-02",
    "reason": "Заменили общую рамку раздельными рамками",
    "boxes": [
      {"label": "banana", "xyxy": [0.1, 0.1, 0.4, 0.5]},
      {"label": "banana", "xyxy": [0.4, 0.1, 0.7, 0.5]}
    ]
  }
]
```

Координаты правок в диапазоне от 0 до 1 относительно кадра после EXIF. `boxes` заменяет все исходные рамки на кадре. Оставьте `boxes` без переопределения при сохранении исходной разметки. Проверенный негатив с исходной пустой разметкой достаточно включить по ID. Связанные ракурсы объедините в `scene`. Если нужны переносы групп, используйте `split` со значением `train` или `validation` для всех кадров группы. Уберите точные дубли и подтвердите близкие пары по хешам и по виду сцены.

```bash
uv run --locked python -m scripts.prepare_data \
  --review data/openimages/review.json --output data/dataset-v1
```

Проверка отклоняет недопустимые рамки, дубли, подозрительно близкие кадры из разных групп, пересечение групп между выборками и невыполненные квоты. Выход содержит ориентированные изображения, разметку YOLO, COCO-эталон и манифест с источниками, хешами, группами и правками. Папки с фотографиями и аннотациями остаются вне Git. Перед выкладкой на Яндекс Диск проверьте права на распространение и приложите данные об авторстве.
