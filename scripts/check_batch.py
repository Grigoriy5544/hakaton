"""Сверить список конкурсных файлов с JSON общего CLI перед отправкой."""
import argparse
import json
from pathlib import Path

from fruit_cv.cli import EXTENSIONS


def verify(folder, output, expected_count, version):
    names = {path.name for path in folder.iterdir() if path.is_file() and path.suffix.lower() in EXTENSIONS}
    if len(names) != expected_count:
        raise ValueError(f"В каталоге {len(names)} фотографий, ожидалось {expected_count}")
    rows = json.loads(output.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or len(rows) != expected_count:
        raise ValueError(f"Ожидался массив из {expected_count} записей")
    seen = set()
    for row in rows:
        name = row["file"]
        if name not in names or name in seen:
            raise ValueError(f"Лишнее или повторяющееся имя: {name}")
        if row.get("status") != "ok":
            raise ValueError(f"Ошибка обработки {name}: {row.get('error', 'нет описания')}")
        if row["result"].get("model_version") != version:
            raise ValueError(f"Неожиданная версия модели у {name}")
        seen.add(name)
    return len(seen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--version", default="fruit-yolo11s-dfv16-v2.1")
    args = parser.parse_args()
    try:
        count = verify(args.input, args.output, args.count, args.version)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        parser.exit(1, f"Проверка не пройдена: {error}\n")
    print(f"Проверено файлов: {count}. Имена совпали, статус всех записей ok, версия {args.version}.")


if __name__ == "__main__":
    main()
