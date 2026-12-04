# Подключение детектора

Детектор принимает ориентированное изображение Pillow в режиме RGB. Один и тот же загрузчик и детектор вызываются из интерфейса и CLI.

```python
from fruit_cv import detect
from fruit_cv.images import load_image

result = detect(load_image(uploaded_file))
```

Результат включает `width`, `height`, `detections`, `counts` и `model_version`. Счётчики содержат все четыре ключа. Координаты относятся к ориентированным пикселям изображения. Пустой результат сохраняется как обычный анализ с четырьмя нулями. При ошибке инференса обработайте `fruit_cv.DetectorError`.

Настройки `fruit-yolo11n-v1` зафиксированы в `configs/detector.yaml`. Путь к весам отсчитывается от файла конфига. Скопируйте `model/fruit-yolo11n-v1.pt` из комплекта в `weights/fruit-yolo11n-v1.pt`. Выполните `shasum -a 256 weights/fruit-yolo11n-v1.pt` и сравните результат с `9c379de1dc52a03d17494688ba2b5fdd88e35c9bdd60156334259d14de691a88`.

Для контрольного запуска скопируйте изображения из `integration/check/` комплекта в `data/check/`. Сравните результаты с `integration/expected_batch.json`.

```bash
uv sync --locked
uv run --locked python -m fruit_cv.cli --input data/check --output results/check.json
```

CLI создаёт запись `file`, `status`, `result` для каждого JPEG или PNG в корне папки. Для повреждённого файла создаётся запись со статусом `error` и текстом ошибки. При наличии ошибок код завершения ненулевой. После передачи сравните результат CLI и Streamlit на контрольном изображении с фактическим JSON модели. На одной машине размеры, классы, счётчики и рамки должны совпасть. При проверке на разных машинах допускайте погрешность только в значениях с плавающей точкой.
