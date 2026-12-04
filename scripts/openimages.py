"""Select, download and review Open Images V7 candidates."""
import argparse
import csv
import hashlib
import json
import random
import re
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import zip_longest
from pathlib import Path

TARGETS = {"Apple": "apple", "Banana": "banana", "Pear": "pear", "Orange (fruit)": "orange"}
NEGATIVE_CANDIDATES = ("Bowl", "Plate", "Carrot", "Cucumber", "Peach", "Potato", "Tomato", "Toy")
FLAGS = ("IsGroupOf", "IsDepiction", "IsInside", "IsOccluded", "IsTruncated")
SPLITS = {"train": (180, 36, 50), "validation": (60, 12, 20)}
DEFAULT_ROOT = Path("data/openimages")


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        yield from csv.DictReader(file)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def interleave(queues):
    return list(dict.fromkeys(item for row in zip_longest(*queues) for item in row if item))


def select(root, split_filter=None, extend=False):
    raw = root / "raw"
    classes = {row["DisplayName"]: row["LabelName"] for row in read_csv(raw / "classes.csv")}
    targets = {classes[name]: label for name, label in TARGETS.items()}
    negatives = {classes[name]: name for name in NEGATIVE_CANDIDATES}
    path = root / "candidates.json"
    prior = load_json(path) if path.exists() else []
    seen = {row["id"] for row in prior} if extend else set()
    candidates = []
    for split in (split_filter,) if split_filter else SPLITS:
        rng = random.Random(42)
        boxes = defaultdict(list)
        backgrounds = defaultdict(set)
        for row in read_csv(raw / f"{split}-boxes.csv"):
            image_id, category = row["ImageID"], row["LabelName"]
            if category in targets:
                boxes[image_id].append({
                    "label": targets[category],
                    "xyxy": [float(row[key]) for key in ("XMin", "YMin", "XMax", "YMax")],
                    "flags": [key for key in FLAGS if row[key] == "1"],
                    "source": row["Source"],
                })
            elif category in negatives:
                backgrounds[image_id].add(negatives[category])

        eligible = (set(boxes) | set(backgrounds)) - seen
        metadata = {}
        for row in read_csv(raw / f"{split}-images.csv"):
            image_id = row["ImageID"]
            if image_id in eligible and row["Author"] and row["License"] and row["OriginalLandingURL"]:
                metadata[image_id] = row
        positive_queues = []
        for label in TARGETS.values():
            ids = [
                image_id for image_id in sorted(boxes.keys() & metadata.keys())
                if any(box["label"] == label for box in boxes[image_id])
            ]
            rng.shuffle(ids)
            # Prefer countable groups before singletons and ambiguous large scenes.
            ids.sort(key=lambda i: (
                any(set(b["flags"]) & {"IsGroupOf", "IsDepiction", "IsInside"} for b in boxes[i]),
                not 2 <= sum(b["label"] == label for b in boxes[i]) <= 6,
                len(boxes[i]) > 12,
            ))
            if extend:
                # Extra candidates favor clear, larger instances and descriptive titles.
                title = re.compile(rf"\b{label}s?\b", re.IGNORECASE)
                ids = [i for i in ids if not any(
                    set(b["flags"]) & {"IsGroupOf", "IsDepiction", "IsInside"}
                    for b in boxes[i]
                )]
                ids.sort(key=lambda i: (
                    not bool(title.search(metadata[i]["Title"])),
                    any(b["flags"] for b in boxes[i]),
                    len(boxes[i]) > 4,
                    -max((b["xyxy"][2] - b["xyxy"][0]) * (b["xyxy"][3] - b["xyxy"][1]) for b in boxes[i]),
                ))
            positive_queues.append(ids[: (55 if extend else 90 if split == "train" else 45)])
        negative_queues = []
        for label in () if extend else NEGATIVE_CANDIDATES:
            ids = [
                i for i in sorted((backgrounds.keys() & metadata.keys()) - boxes.keys())
                if label in backgrounds[i]
            ]
            rng.shuffle(ids)
            negative_queues.append(ids[: (10 if split == "train" else 5)])
        for image_id in interleave(positive_queues) + interleave(negative_queues):
            row = metadata[image_id]
            candidates.append({
                "id": image_id,
                "source_split": split,
                "photo": {
                    "url": f"https://open-images-dataset.s3.amazonaws.com/{split}/{image_id}.jpg",
                    "landing_url": row["OriginalLandingURL"],
                    "author": row["Author"],
                    "license": row["License"],
                    "title": row["Title"],
                    "rotation": row["Rotation"],
                },
                "annotations": {
                    "source": "Open Images V7 download catalog",
                    "file": f"{split}-boxes.csv",
                    "boxes": boxes.get(image_id, []),
                },
                "background_labels": sorted(backgrounds.get(image_id, ())),
            })
        print(split, Counter({k: sum(any(b["label"] == k for b in v) for v in boxes.values()) for k in targets.values()}))
    if extend:
        candidates = prior + candidates
    elif split_filter:
        candidates.extend(row for row in prior if row["source_split"] != split_filter)
    write_json(path, candidates)
    print(f"{len(candidates)} candidates")


def download(root, limit, split_filter=None):
    photos = root / "photos"
    photos.mkdir(exist_ok=True)
    records = load_json(root / "candidates.json")
    if split_filter:
        records = [row for row in records if row["source_split"] == split_filter]
    if limit is not None:
        batches = defaultdict(list)
        for row in records:
            batches[row["source_split"], not row["annotations"]["boxes"]].append(row)
        records = [row for batch in batches.values() for row in batch[:limit]]

    def fetch(row):
        path = photos / f"{row['id']}.jpg"
        if path.is_file():
            return None
        try:
            with urllib.request.urlopen(row["photo"]["url"], timeout=25) as response:
                payload = response.read()
            temporary = path.with_suffix(".part")
            temporary.write_bytes(payload)
            temporary.replace(path)
        except (OSError, ValueError) as error:
            return f"{row['id']}: {error}"
        return None

    with ThreadPoolExecutor(max_workers=12) as pool:
        failures = [error for error in pool.map(fetch, records) if error]
    print(f"{len(records) - len(failures)}/{len(records)} available")
    if failures:
        print("\n".join(failures))
        return 1
    return 0


def sheets(root, per_page):
    from PIL import Image, ImageDraw, ImageOps

    output = root / "review"
    output.mkdir(exist_ok=True)
    colors = dict(zip(TARGETS.values(), ["#ff5252", "#ffff00", "#0aff5e", "#ffa500"]))
    for split in SPLITS:
        for negative in (False, True):
            rows = [
                r for r in load_json(root / "candidates.json")
                if r["source_split"] == split and (not r["annotations"]["boxes"]) == negative
                and (root / "photos" / f"{r['id']}.jpg").is_file()
            ]
            for offset in range(0, len(rows), per_page):
                page = rows[offset:offset + per_page]
                canvas = Image.new("RGB", (4 * 280, ((len(page) + 3) // 4) * 224), "white")
                draw = ImageDraw.Draw(canvas)
                for index, row in enumerate(page):
                    left, top = (index % 4) * 280, (index // 4) * 224
                    with Image.open(root / "photos" / f"{row['id']}.jpg") as source:
                        image = ImageOps.exif_transpose(source).convert("RGB")
                        image.thumbnail((274, 185))
                    canvas.paste(image, (left, top))
                    width, height = image.size
                    for box in row["annotations"]["boxes"]:
                        x0, y0, x1, y1 = box["xyxy"]
                        draw.rectangle((left + x0 * width, top + y0 * height,
                                        left + x1 * width, top + y1 * height), outline=colors[box["label"]], width=2)
                    draw.text((left, top + 187), f"{offset + index:03} {row['id']}", fill="black")
                    summary = Counter(b["label"] for b in row["annotations"]["boxes"])
                    flags = {flag for b in row["annotations"]["boxes"] for flag in b["flags"]}
                    draw.text((left, top + 201), str(dict(summary)) + (" !" if flags else ""), fill="black")
                kind = "neg" if negative else "pos"
                canvas.save(output / f"{split}-{kind}-{offset // per_page:02}.jpg", quality=89)
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    commands = parser.add_subparsers(dest="command", required=True)
    choose = commands.add_parser("select")
    choose.add_argument("--split", choices=SPLITS)
    choose.add_argument("--extend", action="store_true")
    get = commands.add_parser("download")
    get.add_argument("--limit", type=int)
    get.add_argument("--split", choices=SPLITS)
    review = commands.add_parser("sheets")
    review.add_argument("--per-page", type=int, default=16)
    args = parser.parse_args()
    if args.command == "select":
        select(args.root, args.split, args.extend)
    elif args.command == "download":
        return download(args.root, args.limit, args.split)
    else:
        sheets(args.root, args.per_page)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
