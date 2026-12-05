"""Verify and add DFV16 v1.0 originals to training, preserving the local holdouts."""
import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import math
from pathlib import Path
import random
from zipfile import ZipFile

import imagehash
import yaml

from fruit_cv.detector import CLASSES
from fruit_cv.images import load_image
from scripts.expand_v2 import AUDIT, inherit_training, summarize
from scripts.openimages import load_json, read_csv, write_json
from scripts.prepare_data import CLASS_INDEX

DOI = "https://doi.org/10.5281/zenodo.22783222"
PHOTO_AUTHOR = "Batool Abdulsatar Abdulghani"
LICENSE = "https://creativecommons.org/licenses/by/4.0/"
PREFIX = "01_YOLO_Detection"
CAPTURE_CAP = 12
SOURCE_LABELS = {
    "Apple Red": "apple", "Apple Yellow": "apple", "Banana": "banana", "Orange": "orange", "Pear": "pear",
}


def decode_labels(payload, names):
    raw_boxes, boxes, lines = [], [], []
    for raw in payload.decode("utf-8").splitlines():
        class_id, x, y, w, h = raw.split()
        index = int(class_id)
        if not 0 <= index < len(names):
            raise ValueError(f"unknown source class {class_id}")
        source = names[index]
        x, y, w, h = map(float, (x, y, w, h))
        xyxy = (x - w / 2, y - h / 2, x + w / 2, y + h / 2)
        if (not all(math.isfinite(v) and -.0001 <= v <= 1.0001 for v in xyxy)
                or w <= 0 or h <= 0):
            raise ValueError(f"invalid source box {raw}")
        clipped = [max(0.0, min(1.0, v)) for v in xyxy]
        raw_boxes.append({"label": source, "xyxy": clipped})
        if source in SOURCE_LABELS:
            label = SOURCE_LABELS[source]
            boxes.append({"label": label, "xyxy": clipped})
            x0, y0, x1, y1 = clipped
            values = ((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0)
            lines.append(f"{CLASS_INDEX[label]} " + " ".join(f"{v:.10f}" for v in values))
    return raw_boxes, boxes, "".join(f"{line}\n" for line in lines)


def entries(docs):
    statistics = docs / "Detection_Statistics"
    records = [row for row in read_csv(statistics / "split_assignments.csv") if row["split"] == "train"]
    checksums = {row["relative_path"]: row["sha256"] for row in read_csv(docs / "SHA256_MANIFEST.csv")}
    if len(records) != 2112 or len({row["image_id"] for row in records}) != len(records):
        raise ValueError("Unexpected DFV16 v1.0 training split")
    return records, checksums


def verified_read(archive, path, checksums):
    payload = archive.read(path)
    digest = sha256(payload).hexdigest()
    if digest != checksums[path]:
        raise ValueError(f"Published checksum mismatch: {path}")
    return payload, digest


def part_of_capture(image_id):
    serial = int(image_id.split("_")[2])
    return f"dfv16-train-capture-{serial // 25:03d}"


def build(archive_path, docs, base, extra_holdout, output, negative_quota):
    records, checksums = entries(docs)
    prior = load_json(base / "manifest.json") + load_json(AUDIT / "manifest.json")
    if extra_holdout:
        prior += load_json(extra_holdout / "manifest.json")
    known = [int(row["phash"], 16) for row in prior]
    seen = {row["sha256"] for row in prior}
    rng = random.Random(971)
    rng.shuffle(records)
    # Process positives first so a near-duplicate negative cannot displace one.
    records.sort(key=lambda row: not bool(SOURCE_LABELS.keys() & set(row["class_names_present"].split(";"))))
    images = output / "images/train"
    labels = output / "labels/train"
    added, rejected, captures = [], Counter(), Counter()
    negatives = 0
    with ZipFile(archive_path) as archive:
        config, _ = verified_read(archive, f"{PREFIX}/data.yaml", checksums)
        names = yaml.safe_load(config)["names"]
        if isinstance(names, dict):
            names = [names[i] for i in range(len(names))]
        if len(names) != 16 or not SOURCE_LABELS.keys() <= set(names):
            raise ValueError(f"Unexpected DFV16 classes: {names}")
        output.mkdir(parents=True, exist_ok=False)
        manifest = inherit_training(base, output)
        for record in records:
            source_id = record["image_id"]
            original_label = f"{PREFIX}/train/labels/{source_id}.txt"
            payload, label_sha = verified_read(archive, original_label, checksums)
            raw_boxes, boxes, lines = decode_labels(payload, names)
            if (len(raw_boxes) != int(record["n_objects"])
                    or {box["label"] for box in raw_boxes} != set(record["class_names_present"].split(";"))):
                raise ValueError(f"{source_id}: inconsistent source annotation manifest")
            if not boxes and negatives >= negative_quota:
                rejected["negative quota"] += 1
                continue
            capture = part_of_capture(source_id)
            if captures[capture] >= CAPTURE_CAP:
                rejected["capture batch quota"] += 1
                continue
            original_image = f"{PREFIX}/train/images/{record['filename']}"
            photo, digest = verified_read(archive, original_image, checksums)
            image = load_image(BytesIO(photo))
            visual = str(imagehash.phash(image))
            visual_bits = int(visual, 16)
            if digest in seen or any((visual_bits ^ h).bit_count() <= 5 for h in known):
                rejected["exact or perceptual duplicate"] += 1
                continue
            seen.add(digest)
            known.append(visual_bits)
            image_id = f"dfv16-{source_id}"
            width, height = image.size
            image.thumbnail((1280, 1280))
            image.save(images / f"{image_id}.jpg", quality=94)
            (labels / f"{image_id}.txt").write_text(lines, encoding="utf-8")
            added.append({
                "id": image_id, "source_split": "train", "split": "train",
                "scene": capture, "tags": [],
                "photo": {"landing_url": DOI, "archive_path": original_image, "author": PHOTO_AUTHOR,
                          "license": LICENSE},
                "annotations": {"source": "DFV16 v1.0 manual boxes, Roboflow v4_raw_NoSplit",
                                "landing_url": DOI, "archive_path": original_label,
                                "sha256": label_sha, "boxes": raw_boxes},
                "sha256": digest, "phash": visual, "width": image.width, "height": image.height,
                "source_width": width, "source_height": height,
                "review_reason": "Mapped both apple colour subclasses to apple; kept target labels only",
                "boxes": boxes,
            })
            negatives += not boxes
            captures[capture] += 1
            if len(added) % 200 == 0:
                print("Verified and imported", len(added), flush=True)
    if not added or not set(CLASSES) <= {box["label"] for row in added for box in row["boxes"]}:
        raise ValueError("The imported DFV16 subset is missing a target class")
    write_json(output / "manifest.json", manifest + added)
    write_json(output / "summary.json", {
        "merged": summarize(manifest + added),
        "dfv16": summarize(added)["train"],
        "dfv16_excluded": rejected,
    })
    (output / "data.yaml").write_text(yaml.safe_dump({
        "path": str(output.resolve()), "train": "images/train", "val": "images/val", "names": list(CLASSES),
    }), encoding="utf-8")
    print(load_json(output / "summary.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("archive", "docs", "base", "out"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--extra-holdout", type=Path)
    parser.add_argument("--negatives", type=int, default=224)
    args = parser.parse_args()
    build(args.archive, args.docs, args.base, args.extra_holdout, args.out, args.negatives)


if __name__ == "__main__":
    main()
