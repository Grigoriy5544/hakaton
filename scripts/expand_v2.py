"""Extend the fruit training set with explicitly reviewed Open Images V7 scenes."""
import argparse
import csv
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

import imagehash

from fruit_cv.images import load_image
from scripts.build_v2 import author_key, photo_key
from scripts.curate_v2 import SCENE_TITLE, TITLE_EXCLUDE, area, sheets
from scripts.openimages import DEFAULT_ROOT, FLAGS, NEGATIVE_CANDIDATES, TARGETS, download, load_json, read_csv, write_json
from scripts.prepare_data import build_dataset, reviewed_rows

BASE = Path("data/dataset-v2")
AUDIT = Path("data/quality-audit-final")
ROOT = Path("data/openimages-expansion")
DIFFICULT = {"IsGroupOf", "IsDepiction", "IsInside"}


def existing():
    return load_json(BASE / "manifest.json") + load_json(AUDIT / "manifest.json")


def scan(split, skip):
    raw = DEFAULT_ROOT / "raw" if split == "train" else Path("data/openimages-v2/raw")
    classes = {row["DisplayName"]: row["LabelName"] for row in read_csv(DEFAULT_ROOT / "raw/classes.csv")}
    targets = {classes[name]: label for name, label in TARGETS.items()}
    negatives = {classes[name]: name for name in NEGATIVE_CANDIDATES}
    boxes, backgrounds = defaultdict(list), defaultdict(set)
    with (raw / f"{split}-boxes.csv").open(newline="", encoding="utf-8-sig") as file:
        reader = csv.reader(file)
        columns = {h: i for i, h in enumerate(next(reader))}
        image_column, category_column = columns["ImageID"], columns["LabelName"]
        coords = [columns[k] for k in ("XMin", "YMin", "XMax", "YMax")]
        flags = [(flag, columns[flag]) for flag in FLAGS]
        source = columns["Source"]
        for row in reader:
            category, image_id = row[category_column], row[image_column]
            if image_id in skip:
                continue
            if category in targets:
                boxes[image_id].append({
                    "label": targets[category], "xyxy": [float(row[j]) for j in coords],
                    "flags": [key for key, j in flags if row[j] == "1"], "source": row[source],
                })
            elif category in negatives:
                backgrounds[image_id].add(negatives[category])
    return raw, boxes, backgrounds


def select(root, split, limit, supplement=False):
    prior = existing()
    existing_candidates = load_json(root / "candidates.json") if supplement else []
    if split == "test":
        prior += load_json(ROOT / "train" / "candidates.json")
    blocked_authors = {author_key(r) for r in prior if split == "test" or r["split"] != "train"}
    if supplement:
        blocked_authors.update(author_key(r) for r in load_json(ROOT / "test" / "candidates.json"))
    seen = prior + existing_candidates
    blocked_urls = {photo_key(r["photo"]["landing_url"]) for r in seen}
    raw, boxes, backgrounds = scan(split, {r["id"] for r in seen})
    eligible = boxes.keys() | backgrounds.keys()
    metadata = {}
    for row in read_csv(raw / f"{split}-images.csv"):
        if (row["ImageID"] in eligible and row["Author"] and row["License"] and row["OriginalLandingURL"]
                and row["Author"].casefold().strip() not in blocked_authors
                and photo_key(row["OriginalLandingURL"]) not in blocked_urls):
            metadata[row["ImageID"]] = row
    clean = {i for i in boxes.keys() & metadata.keys() if 1 <= len(boxes[i]) <= 10
             and all(not DIFFICULT.intersection(b["flags"]) and area(b) > .0005 for b in boxes[i])
             and not TITLE_EXCLUDE.search(metadata[i]["Title"])}
    rng = random.Random(971)
    records, taken, author_counts = [], set(), Counter()

    def add(ids, group, quota):
        chosen = 0
        for image_id in ids:
            meta = metadata[image_id]
            author = meta["Author"].casefold().strip()
            url = photo_key(meta["OriginalLandingURL"])
            if image_id in taken or url in blocked_urls or author_counts[author] >= (4 if split == "train" else 2):
                continue
            records.append({
                "id": image_id, "source_split": split, "group": group,
                "photo": {"url": f"https://open-images-dataset.s3.amazonaws.com/{split}/{image_id}.jpg",
                          "landing_url": meta["OriginalLandingURL"], "author": meta["Author"],
                          "license": meta["License"], "title": meta["Title"], "rotation": meta["Rotation"]},
                "annotations": {"source": "Open Images V7 download catalog", "file": f"{split}-boxes.csv",
                                "boxes": boxes.get(image_id, [])},
                "background_labels": sorted(backgrounds.get(image_id, ())),
            })
            taken.add(image_id)
            blocked_urls.add(url)
            author_counts[author] += 1
            chosen += 1
            if chosen == quota:
                break

    for label in ("pear", "banana", "orange", "apple"):
        ids = sorted(i for i in clean if any(b["label"] == label for b in boxes[i]))
        rng.shuffle(ids)
        if supplement:
            ids.sort(key=lambda i: (not 1 <= len(boxes[i]) <= 3,
                                    not .03 < max(area(b) for b in boxes[i]) < .80,
                                    label not in metadata[i]["Title"].casefold()))
        else:
            ids.sort(key=lambda i: (not 2 <= len(boxes[i]) <= 7,
                                    not (len({b["label"] for b in boxes[i]}) > 1
                                         or SCENE_TITLE.search(metadata[i]["Title"])),
                                    max(area(b) for b in boxes[i]) < .02))
        add(ids, f"{label}-clear" if supplement else label, limit)
    for label in () if supplement else NEGATIVE_CANDIDATES:
        ids = sorted(i for i in (backgrounds.keys() & metadata.keys()) - boxes.keys() if label in backgrounds[i])
        rng.shuffle(ids)
        add(ids, label, max(2, limit // 8))
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / "candidates.json", existing_candidates + records)
    print(Counter(r["group"] for r in records))


def dedup(root, training=None):
    prior = existing()
    if training:
        prior += load_json(training / "manifest.json")
    hashes = [imagehash.hex_to_hash(row["phash"]) for row in prior]
    keep, rejected = [], []
    for row in load_json(root / "candidates.json"):
        path = root / "photos" / f"{row['id']}.jpg"
        try:
            visual = imagehash.phash(load_image(path))
        except (OSError, ValueError):
            rejected.append({"id": row["id"], "reason": "unreadable"})
            continue
        if any(visual - h <= 4 for h in hashes):
            rejected.append({"id": row["id"], "reason": "perceptual duplicate"})
        else:
            keep.append(row)
            hashes.append(visual)
    write_json(root / "review-candidates.json", keep)
    write_json(root / "rejected.json", rejected)
    print(Counter(r["group"] for r in keep), f"removed {len(rejected)}")


def inherit_training(base, output):
    """Keep the original validation/test files and add training files by hard link."""
    for kind, partitions in (("images", ("train", "val", "test")), ("labels", ("train", "val", "test"))):
        for partition in partitions:
            dest = output / kind / partition
            dest.mkdir(parents=True, exist_ok=True)
            for src in (base / kind / partition).iterdir():
                if src.suffix in {".png", ".jpg", ".txt"}:
                    os.link(src, dest / src.name)
    for name in ("val-coco.json", "test-coco.json"):
        os.link(base / name, output / name)
    return load_json(base / "manifest.json")


def summarize(manifest):
    result = {}
    for part in dict.fromkeys(r["split"] for r in manifest):
        subset = [r for r in manifest if r["split"] == part]
        result[part] = {"images": len(subset), "negative": sum(not r["boxes"] for r in subset),
                        "instances": Counter(b["label"] for r in subset for b in r["boxes"]),
                        "authors": len({author_key(row) for row in subset})}
    return result


def build(root, split, review, output):
    if output.exists():
        raise FileExistsError(output)
    rows = load_json(root / "review-candidates.json")
    selection = load_json(review)
    indices = selection["accept"]
    if len(set(indices)) != len(indices) or any(not 0 <= i < len(rows) for i in indices):
        raise ValueError(f"{review}: invalid reviewed indices")
    chosen = []
    for index in indices:
        row = rows[index]
        edit = selection.get("edits", {}).get(str(index), {})
        boxes = edit.get("boxes", row["annotations"]["boxes"])
        tags = []
        if sum(b["label"] == "banana" for b in boxes) >= 2:
            tags.append("banana_multi")
        # Only visually confirmed bunches enter the bunch diagnostic.
        if index in selection.get("bunch", []):
            tags.append("banana_bunch")
        chosen.append({"id": row["id"], "split": split, "scene": author_key(row), "tags": tags, **edit})
    checked = root / "checked"
    checked.mkdir(exist_ok=True)
    link = checked / "photos"
    if not link.exists():
        link.symlink_to((root / "photos").resolve(), target_is_directory=True)
    write_json(checked / "candidates.json", rows)
    write_json(checked / "review.json", chosen)
    extra = reviewed_rows(checked, checked / "review.json", {split})
    build_dataset(checked, output, extra)
    manifest = extra
    if split == "train":
        manifest = inherit_training(BASE, output) + extra
        write_json(output / "manifest.json", manifest)
    summary = summarize(manifest)
    write_json(output / "summary.json", summary)
    write_json(output / "review.json", chosen)
    print(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("select", "download", "dedup", "sheets", "build"))
    parser.add_argument("split", choices=("train", "test"))
    parser.add_argument("--limit", type=int, default=112)
    parser.add_argument("--review", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--training", type=Path)
    parser.add_argument("--supplement", action="store_true")
    args = parser.parse_args()
    root = ROOT / args.split
    if args.action == "select":
        if args.supplement and args.split != "train":
            parser.error("--supplement is only available for train")
        select(root, args.split, args.limit, args.supplement)
    elif args.action == "download":
        return download(root, None)
    elif args.action == "dedup":
        dedup(root, args.training)
    elif args.action == "sheets":
        sheets(args.split, root, root / "review-candidates.json", combine_backgrounds=True)
    else:
        if args.review is None or args.output is None:
            parser.error("build requires --review and --output")
        build(root, args.split, args.review, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
