# Обучение и оценка

Поместите [официальный файл весов YOLO11n](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt) в `weights/yolo11n.pt`. SHA-256 исходного файла в проверенном окружении — `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`. Команды выполняются из корня проекта с подготовленным датасетом. Для MPS на Mac процессу нужен доступ к GPU.

```bash
export YOLO_CONFIG_DIR="$PWD/runs/yolo-config"
export MPLCONFIGDIR="$PWD/runs/matplotlib"
export YOLO_AUTOINSTALL=false
mkdir -p runs
set -o pipefail

uv run --locked python -m scripts.train --data data/dataset-v1/data.yaml --device mps --smoke --run runs/smoke-mps 2>&1 | tee runs/smoke-mps.log
uv run --locked python -m scripts.train --data data/dataset-v1/data.yaml --device mps --run runs/main-mps 2>&1 | tee runs/main-mps.log
```

После пробного запуска оцените время по второй и третьей эпохам с запасом на тепловое ограничение. При нехватке памяти проверьте MPS с `--batch 4`. CPU-профиль использует 512 px, батч 4 и до 25 эпох. Для основного запуска используйте исходные веса. Веса пробного запуска исключены из итогового выбора.

```bash
uv run --locked python -m scripts.evaluate \
  --dataset data/dataset-v1 --baseline weights/yolo11n.pt \
  --trained runs/main-mps/fit/weights/best.pt --output runs/evaluation-v1
```

Для CPU укажите путь соответствующего запуска. Скрипт оценивает обе модели на одних 60 кадрах и собирает кандидатов при confidence 0,001 с NMS IoU 0,60. COCOeval считает AP отдельно. Для рабочей точки используется сопоставление рамок одного класса при IoU ≥ 0,50. Выбираем confidence по максимуму Macro F1, при равенстве по меньшему MAE общего числа плодов и затем по большему confidence. Для исходной модели COCO в наборе классов отсутствует груша. Дополнительно отчёт показывает AP и Macro F1 по трём общим классам. Используем все кадры, включая проверенные негативные сцены.

Это валидационные метрики, поскольку эта выборка участвует в выборе порога и чекпойнта. Срезы по грушам, связкам бананов, негативам и муляжам содержат фактическое число кадров. В демо показываем эталон и предсказание на удачном кадре и на примере повторяющейся ошибки.

После выбора весов и confidence заполните SHA-256 и порог в конфиге. Фиксация версии и пакетный прогон описаны в архитектуре. Публикуем измеренные показатели после завершённого прогона.
