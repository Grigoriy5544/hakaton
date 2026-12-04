"""Run the shared detector for JPEG and PNG images in a folder."""
import argparse
import json
from pathlib import Path

from fruit_cv import DetectorError, detect
from fruit_cv.images import load_image

EXTENSIONS = {".jpg", ".jpeg", ".png"}


def run_batch(folder: Path) -> list:
    files = sorted(path for path in folder.iterdir()
                   if path.is_file() and path.suffix.lower() in EXTENSIONS)
    if not files:
        raise ValueError(f"Нет JPEG или PNG в {folder}")
    rows = []
    for path in files:
        try:
            result = detect(load_image(path))
            rows.append({"file": path.name, "status": "ok", "result": result})
        except (OSError, ValueError, DetectorError) as error:
            rows.append({"file": path.name, "status": "error", "error": str(error)})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        rows = run_batch(args.input)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                               encoding="utf-8")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    errors = sum(row["status"] == "error" for row in rows)
    print(f"Записей: {len(rows)}, ошибок: {errors}. {args.output}")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
