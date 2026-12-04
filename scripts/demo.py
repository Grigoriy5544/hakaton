"""Render one representative success and one real model error."""
import argparse
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from fruit_cv.detector import CLASSES
from fruit_cv.images import load_image
from scripts.evaluate import match, truths_by_frame
from scripts.openimages import load_json, write_json

COLORS = dict(zip(CLASSES, ("#e63946", "#e7bb25", "#238342", "#ff802d")))


def panel(image, rows, caption, size):
    width, height = image.size
    image = image.copy()
    image.thumbnail(size)
    sx, sy = image.width / width, image.height / height
    canvas = Image.new("RGB", (size[0], size[1] + 88), "#f6f7fa")
    canvas.paste(image, ((size[0] - image.width) // 2, 33))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=17)
    offset = (size[0] - image.width) // 2
    for detection in rows:
        label = detection["label"]
        x0, y0, x1, y1 = detection["bbox_xyxy"]
        coords = (offset + x0 * sx, 33 + y0 * sy, offset + x1 * sx, 33 + y1 * sy)
        color = COLORS[label]
        draw.rectangle(coords, outline=color, width=3)
        score = detection.get("confidence")
        name = f"{label} {score:.2f}" if score is not None else label
        text_box = draw.textbbox((coords[0], coords[1]), name, font=font)
        draw.rectangle(text_box, fill="#19212b")
        draw.text((coords[0], coords[1]), name, font=font, fill="white")
    counts = Counter(d["label"] for d in rows)
    draw.text((12, 8), caption, font=font, fill="#19212b")
    draw.text((12, size[1] + 48), "   ".join(f"{c}: {counts[c]}" for c in CLASSES),
              font=font, fill="#19212b")
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    coco = load_json(args.dataset / "val-coco.json")
    truth = truths_by_frame(coco)
    predictions = {
        tag: {r["file"]: r["result"]["detections"] for r in load_json(args.evaluation / f"{tag}-results.json")}
        for tag in ("baseline", "trained")
    }
    frames = []
    for row in coco["images"]:
        y = truth[row["id"]]
        ground_truth = [
            {"label": CLASSES[cid - 1], "bbox_xyxy": [x, yy, x + w, yy + h]}
            for cid, boxes in y.items() for x, yy, w, h in boxes
        ]
        detections = predictions["trained"][row["file_name"]]
        actual = Counter(d["label"] for d in ground_truth)
        predicted = Counter(d["label"] for d in detections)
        tp = sum(p[3] for p in match({row["id"]: detections}, truth))
        frames.append((row, ground_truth, actual, predicted, tp))
    good = [f for f in frames if f[2] and f[2] == f[3] and f[4] == sum(f[2].values())]
    errors = [f for f in frames if f[4] < max(sum(f[2].values()), sum(f[3].values()))]
    choices = {}
    if good:
        choices["success"] = max(good, key=lambda f: (len(f[2]), sum(f[2].values()), f[2]["pear"]))
    if errors:
        choices["error"] = max(errors, key=lambda f: (
            "banana_bunch" in f[0]["tags"] and f[2]["banana"] > f[3]["banana"],
            "artificial" in f[0]["tags"] and not f[2],
            sum(abs(f[2][cls] - f[3][cls]) for cls in CLASSES),
        ))
    args.output.mkdir(parents=True, exist_ok=True)
    summary = {}
    for kind, (row, boxes, actual, predicted, tp) in choices.items():
        name = row["file_name"]
        image = load_image(args.dataset / "images" / "val" / name)
        size = (460, 360)
        canvas = Image.new("RGB", (size[0] * 3, size[1] + 88))
        for index, (items, title) in enumerate((
            (boxes, "Ground truth"), (predictions["baseline"][name], "COCO YOLO11n"),
            (predictions["trained"][name], "Fine-tuned YOLO11n"),
        )):
            canvas.paste(panel(image, items, title, size), (index * size[0], 0))
        canvas.save(args.output / f"{kind}.jpg", quality=92)
        summary[kind] = {"file": name, "tags": row["tags"], "truth": dict(actual),
                         "prediction": dict(predicted), "matched": tp}
    write_json(args.output / "examples.json", summary)


if __name__ == "__main__":
    main()
