import json


def export_json(value):
    """Метаданные одной записи или массив истории в UTF-8."""
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")
