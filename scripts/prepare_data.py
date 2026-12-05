"""Validate the reviewed Open Images selection and create YOLO and COCO datasets."""
import argparse
import hashlib
import math
from collections import Counter
from pathlib import Path

import imagehash
import yaml

from fruit_cv.detector import CLASSES
from fruit_cv.images import load_image
from scripts.openimages import DEFAULT_ROOT, SPLITS, load_json, write_json

CLASS_INDEX = {label: index for index, label in enumerate(CLASSES)}


def reviewed_rows(root, review_path, allowed_splits=SPLITS):
    candidates = {row["id"]: row for row in load_json(root / "candidates.json")}
    chosen = set()
    hashes = set()
    previous = []
    groups = {}
    manifest = []
    for review in load_json(review_path):
        image_id = review["id"]
        if image_id in chosen:
            raise ValueError(f"{image_id}: повторный выбор")
        chosen.add(image_id)
        row = candidates[image_id]
        split = review.get("split", row["source_split"])
        scene = review.get("scene", image_id)
        tags = review.get("tags", [])
        raw_boxes = row["annotations"]["boxes"]
        reason = review.get("reason", "")
        if "boxes" in review:
            if not reason.strip():
                raise ValueError(f"{image_id}: опиши причину правки")
            boxes = review["boxes"]
        else:
            if any(set(box["flags"]) & {"IsGroupOf", "IsDepiction", "IsInside"} for box in raw_boxes):
                raise ValueError(f"{image_id}: требуется исправление исходной разметки")
            boxes = [{"label": b["label"], "xyxy": b["xyxy"]} for b in raw_boxes]
        for box in boxes:
            x0, y0, x1, y1 = box["xyxy"]
            if (box["label"] not in CLASS_INDEX or not all(math.isfinite(v) for v in box["xyxy"])
                    or not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1)):
                raise ValueError(f"{image_id}: недопустимая рамка {box}")
        if split not in allowed_splits or groups.setdefault(scene, split) != split:
            raise ValueError(f"{image_id}: группа {scene} пересекает выборки")
        path = root / "photos" / f"{image_id}.jpg"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in hashes:
            raise ValueError(f"{image_id}: точный дубль")
        hashes.add(digest)
        image = load_image(path)
        phash = imagehash.phash(image)
        pixel_digest = hashlib.sha256(image.tobytes()).hexdigest()
        for prior_id, prior_hash, prior_digest, prior_scene, prior_url in previous:
            if prior_digest == pixel_digest or prior_url == row["photo"]["landing_url"]:
                raise ValueError(f"{image_id}: дубль {prior_id}")
            if prior_hash - phash <= 4 and prior_scene != scene:
                raise ValueError(f"{image_id}: похож на {prior_id}, проверь пару и группу")
        previous.append((image_id, phash, pixel_digest, scene, row["photo"]["landing_url"]))
        manifest.append({
            **row, "split": split, "scene": scene, "tags": tags, "verified": True,
            "sha256": digest, "phash": str(phash), "width": image.width, "height": image.height,
            "review_reason": reason, "boxes": boxes,
        })
    return manifest


def validate_quotas(manifest):
    for split, (frames, negatives, minimum) in SPLITS.items():
        rows = [r for r in manifest if r["split"] == split]
        empty = sum(not r["boxes"] for r in rows)
        counts = Counter(box["label"] for row in rows for box in row["boxes"])
        print(f"{split}: {len(rows)} кадров, {empty} негативных, {dict(counts)}")
        if (len(rows), empty) != (frames, negatives) or min(counts[c] for c in CLASSES) < minimum:
            raise ValueError(f"{split}: цель {frames} кадров, {negatives} негативных, ≥{minimum} рамок класса")


def build_dataset(root, output, manifest):
    coco_sets = {split: {"images": [], "annotations": [], "categories": [
        {"id": index + 1, "name": label} for index, label in enumerate(CLASSES)
    ]} for split in ("val", "test")}
    for row in manifest:
        split = "val" if row["split"] == "validation" else row["split"]
        images, labels = output / "images" / split, output / "labels" / split
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        filename = f"{row['id']}.png"
        load_image(root / "photos" / f"{row['id']}.jpg").save(images / filename)
        lines = []
        for box in row["boxes"]:
            x0, y0, x1, y1 = box["xyxy"]
            values = ((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0)
            lines.append(f"{CLASS_INDEX[box['label']]} " + " ".join(f"{v:.10f}" for v in values))
        (labels / f"{row['id']}.txt").write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
        if split in coco_sets:
            coco = coco_sets[split]
            image_id = len(coco["images"]) + 1
            w, h = row["width"], row["height"]
            coco["images"].append({"id": image_id, "file_name": filename, "width": w, "height": h,
                                   "tags": row["tags"]})
            for box in row["boxes"]:
                x0, y0, x1, y1 = box["xyxy"]
                width, height = (x1 - x0) * w, (y1 - y0) * h
                coco["annotations"].append({
                    "id": len(coco["annotations"]) + 1, "image_id": image_id,
                    "category_id": CLASS_INDEX[box["label"]] + 1, "iscrowd": 0,
                    "bbox": [x0 * w, y0 * h, width, height], "area": width * height,
                })
    write_json(output / "manifest.json", manifest)
    for split, coco in coco_sets.items():
        if coco["images"]:
            write_json(output / f"{split}-coco.json", coco)
    (output / "data.yaml").write_text(
        yaml.safe_dump({"path": str(output.resolve()), "train": "images/train",
                        "val": "images/val", "names": list(CLASSES)}), encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Укажи новый каталог версии датасета")
    manifest = reviewed_rows(args.root, args.review)
    validate_quotas(manifest)
    build_dataset(args.root, args.output, manifest)


if __name__ == "__main__":
    main()
