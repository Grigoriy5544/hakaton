# Источники фотографий

Для модели v2.1 сверены **2 079 уникальных фотографий**. Сюда входят 1 742 кадра обучения основного YOLO11s, 98 кадров валидации, 87 кадров диагностического теста и три отдельные проверки на 107, 32 и 13 кадрах. Фотографии дополнительного чекпойнта Open Images уже входят в этот реестр. В нём также есть все 240 снимков из набора v1.

| Реестр | Фото | Как найти оригинал |
|---|---:|---|
| [Open Images V7, Flickr и Wikimedia Commons](photo-sources-public.csv) | 841 | Откройте ссылку из `photo_source_url` в строке с нужным `image_id`. |
| [Duhok-FruitVeg16 (DFV16)](photo-sources-dfv16.csv) | 1 238 | Скачайте архив по DOI из `photo_source_url` и откройте файл по пути из `original_archive_path`. |

Каждая строка указывает автора фотографии, ссылку на лицензию, исходную публикацию и источник разметки в отдельном поле `annotation_source`. Поле `manifest` указывает папку в исходном архиве реестра, а `split` — роль кадра в эксперименте. Если имя автора начинается с `@`, ведущий апостроф в CSV позволяет открыть его в таблице как текст. Исходное написание сохранено в JSON.

Полная версия с исходными аннотациями, правками команды и контрольными суммами находится в `dataset-provenance.zip` внутри `fruit-yolo11s-v2.1-handoff.zip`. [Релиз модели v2.1](https://github.com/Grigoriy5544/hakaton/releases/tag/fruit-yolo11s-v2.1).

## Контрольные изображения из комплекта

| Файл | Автор и изменения | Источник и лицензия |
|---|---|---|
| `sample.jpg` | David in Lisburn | [Публикация на Flickr](https://www.flickr.com/photos/tatchie/8386785152) · [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |
| `exif.jpg` | David in Lisburn. Команда изменила ориентацию и добавила EXIF-тег. | [Публикация на Flickr](https://www.flickr.com/photos/tatchie/8386785152) · [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |
| `banana-bunch.png` | Kris. Команда конвертировала фото в PNG. | [Публикация на Flickr](https://www.flickr.com/photos/kables/8776207) · [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |
| `empty.png` | Команда проекта. Синтетический однотонный кадр. | Создан для проверки пустого кадра. |

Сцены режима `--demo` и снимки интерфейса в руководстве используют синтетические иллюстрации. [Источники иллюстраций и лицензии](../fruit_app/assets/SOURCES.md).
