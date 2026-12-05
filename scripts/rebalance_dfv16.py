"""Reweight a DFV16 training split towards diverse backgrounds and mixed scenes."""
import argparse
from collections import Counter
import os
from pathlib import Path
import random

import yaml

from fruit_cv.detector import CLASSES
from scripts.expand_v2 import inherit_training, summarize
from scripts.openimages import load_json, write_json


def build(mixed, base, out):
    rows = [r for r in load_json(mixed / "manifest.json") if r["id"].startswith("dfv16-")]
    if any(r["split"] != "train" for r in rows):
        raise ValueError("Only DFV16 training data may be sampled")
    rng = random.Random(487)
    rng.shuffle(rows)
    framed = [(r, Counter(b["label"] for b in r["boxes"])) for r in rows]
    chosen, counts, quotas = {}, Counter(), Counter()
    rules = [
        ("banana_multi", 65, lambda c: c["banana"] >= 2),
        ("mixed", 105, lambda c: len(c) >= 2),
        ("pear", 45, lambda c: bool(c["pear"])),
        ("orange", 35, lambda c: bool(c["orange"])),
        ("apple", 30, lambda c: bool(c["apple"])),
        ("negative", 35, lambda c: not c),
    ]
    for label, budget, match in rules:
        for row, labels in framed:
            if row["id"] in chosen or counts[row["scene"]] >= 5 or not match(labels):
                continue
            chosen[row["id"]] = row
            counts[row["scene"]] += 1
            quotas[label] += 1
            if quotas[label] == budget:
                break
    out.mkdir(parents=True, exist_ok=False)
    manifest = inherit_training(base, out)
    for image_id in chosen:
        for name in (f"images/train/{image_id}.jpg", f"labels/train/{image_id}.txt"):
            os.link(mixed / name, out / name)
    manifest.extend(chosen.values())
    write_json(out / "manifest.json", manifest)
    write_json(out / "summary.json", {**summarize(manifest), "dfv16_replay": quotas})
    (out / "data.yaml").write_text(yaml.safe_dump({
        "path": str(out.resolve()), "train": "images/train", "val": "images/val", "names": list(CLASSES),
    }), encoding="utf-8")
    print(load_json(out / "summary.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("mixed", "base", "out"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    build(args.mixed, args.base, args.out)


if __name__ == "__main__":
    main()
