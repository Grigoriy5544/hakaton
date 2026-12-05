"""Build the reviewed v2 dataset with a separate source-test split."""
import argparse
import hashlib
import os
import random
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlsplit

import imagehash

from fruit_cv.images import load_image
from scripts.curate_v2 import ROOT
from scripts.openimages import DEFAULT_ROOT, load_json, write_json
from scripts.prepare_data import build_dataset, reviewed_rows


def selection(source_split):
    catalog = load_json(ROOT / f"{source_split}-candidates.json")
    decisions = load_json(ROOT / "decisions" / f"{source_split}.json")
    for idx in dict.fromkeys([*decisions["accept"], *map(int, decisions["edits"])]):
        row = catalog[idx]
        edit = decisions["edits"].get(str(idx), {})
        tags = decisions["tags"].get(str(idx), [])
        if not edit and any(set(b["flags"]) & {"IsGroupOf", "IsDepiction", "IsInside"}
                            for b in row["annotations"]["boxes"]):
            raise ValueError(f"{source_split} #{idx} must have reviewed instance boxes")
        yield row, {"id": row["id"], "tags": tags, **edit}


def photo_key(url):
    parsed = urlsplit(url)
    return (parsed.hostname or "").removeprefix("www."), parsed.path.rstrip("/")


def author_key(row):
    return row["photo"]["author"].casefold().strip()


def build(output):
    stage = ROOT / "selected"
    stage.mkdir(exist_ok=True)
    (stage / "photos").mkdir(exist_ok=True)
    v1 = load_json(Path("data/dataset-v1/manifest.json"))
    v1_records = {r["id"]: r for r in load_json(DEFAULT_ROOT / "candidates.json")}
    development_sources = defaultdict(set)
    catalog, reviews, removed = [], [], []
    urls, digests, hashes = set(), set(), []
    test_candidates = list(selection("test"))
    test_authors = {author_key(r) for r, _ in test_candidates}
    if test_authors & {author_key(r) for r in v1}:
        raise ValueError("A test photographer is already in v1")

    def add(row, review, source, check_duplicates=True):
        photo = source / f"{row['id']}.jpg"
        key = photo_key(row["photo"]["landing_url"])
        digest = hashlib.sha256(photo.read_bytes()).hexdigest()
        img = load_image(photo)
        visual = imagehash.phash(img)
        if check_duplicates and (key in urls or digest in digests or any(visual - h <= 4 for h in hashes)):
            removed.append({"id": row["id"], "reason": "exact or perceptually similar photo"})
            return
        urls.add(key)
        digests.add(digest)
        hashes.append(visual)
        destination = stage / "photos" / photo.name
        if not destination.exists():
            os.link(photo, destination)
        catalog.append(row)
        reviews.append(review)

    for row in v1:
        review = {"id": row["id"], "split": row["split"], "scene": row["scene"], "tags": row["tags"]}
        if row["review_reason"]:
            review.update(boxes=row["boxes"], reason=row["review_reason"])
        add(v1_records[row["id"]], review, DEFAULT_ROOT / "photos", check_duplicates=False)
        development_sources[author_key(row)].add(row["split"])
    # Reserve test photos before adding new development candidates.
    for row, review in test_candidates:
        add(row, {**review, "split": "test"}, ROOT / "photos")

    new = list(selection("train"))
    groups = sorted({author_key(row) for row, _ in new
                     if author_key(row) not in development_sources and author_key(row) not in test_authors})
    random.Random(217).shuffle(groups)
    validation_authors = set(groups[:round(len(groups) * .19)])
    for row, review in new:
        author = author_key(row)
        prior = development_sources[author]
        if author in test_authors or len(prior) > 1:
            removed.append({"id": row["id"], "reason": "photographer shared across splits"})
            continue
        split = next(iter(prior)) if prior else ("validation" if author in validation_authors else "train")
        add(row, {**review, "split": split}, ROOT / "photos")
    write_json(stage / "candidates.json", catalog)
    review_path = stage / "review.json"
    write_json(review_path, reviews)
    manifest = reviewed_rows(stage, review_path, {"train", "validation", "test"})
    summary = {}
    for split in ("train", "validation", "test"):
        rows = [r for r in manifest if r["split"] == split]
        counts = Counter(b["label"] for r in rows for b in r["boxes"])
        if set(counts) != {"apple","banana","pear","orange"}:
            raise ValueError(f"{split} missing one or more classes")
        summary[split] = {
            "images": len(rows), "negative": sum(not r["boxes"] for r in rows),
            "instances": counts, "banana_bunch": sum("banana_bunch" in r["tags"] for r in rows),
        }
    build_dataset(stage, output, manifest)
    write_json(output / "summary.json", summary)
    write_json(output / "excluded.json", removed)
    write_json(output / "review.json", reviews)
    print(summary)
    print(f"Excluded {len(removed)} by duplicate or split checks.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/dataset-v2"))
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh output directory")
    build(args.out)


if __name__=="__main__":
    main()
