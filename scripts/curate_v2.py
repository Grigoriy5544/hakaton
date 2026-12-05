"""Plan and review an Open Images expansion, keeping source-test photos separate."""
import argparse
import csv
import random
import re
from collections import defaultdict, Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from scripts.openimages import (
    DEFAULT_ROOT, FLAGS, NEGATIVE_CANDIDATES, TARGETS, download, load_json, read_csv, write_json,
)

ROOT = Path("data/openimages-v2")
V1_MANIFEST = Path("data/dataset-v1/manifest.json")
TITLE_EXCLUDE = re.compile(
    r"\b(slic(?:e|ed|es|ing)|juice|salad|peel|peeled|cake|smoothie|drawing|painting|"
    r"grapefruit|tangerine|mandarin|mikan|lemon|nectarine|lemonade|marmalade)\b", re.I
)
SCENE_TITLE = re.compile(r"\b(bowl|table|basket|bunch|plate|market|tray|fruit)\b", re.I)
COLORS = dict(zip(TARGETS.values(), ("#ff3656", "#ffdb12", "#19ed79", "#ff833b")))


def area(b):
    x, y, x1, y1 = b["xyxy"]
    return (x1 - x) * (y1 - y)


def select(split):
    raw = ROOT / "raw" if split == "test" else DEFAULT_ROOT / "raw"
    labels = {row["DisplayName"]: row["LabelName"] for row in read_csv(DEFAULT_ROOT / "raw/classes.csv")}
    targets = {labels[name]: label for name, label in TARGETS.items()}
    negatives = {labels[name]: name for name in NEGATIVE_CANDIDATES}
    v1 = load_json(V1_MANIFEST)
    skip = {r["id"] for r in v1}
    used_authors = {r["photo"]["author"].casefold().strip() for r in v1}
    boxes, backgrounds = defaultdict(list), defaultdict(set)
    with (raw / f"{split}-boxes.csv").open(newline="", encoding="utf-8-sig") as file:
        reader = csv.reader(file)
        columns = {h: i for i,h in enumerate(next(reader))}
        ii, ic = columns["ImageID"], columns["LabelName"]
        coords = [columns[k] for k in ("XMin", "YMin", "XMax", "YMax")]
        flags = [(flag,columns[flag]) for flag in FLAGS]
        source = columns["Source"]
        for row in reader:
            category = row[ic]
            if category in targets:
                image_id = row[ii]
                if image_id not in skip:
                    boxes[image_id].append({
                        "label": targets[category], "xyxy": [float(row[j]) for j in coords],
                        "flags": [key for key, j in flags if row[j] == "1"], "source": row[source],
                    })
            elif category in negatives and row[ii] not in skip:
                backgrounds[row[ii]].add(negatives[category])

    eligible = boxes.keys() | backgrounds.keys()
    metadata = {}
    for row in read_csv(raw / f"{split}-images.csv"):
        key = row["ImageID"]
        if key in eligible and row["Author"] and row["License"] and row["OriginalLandingURL"]:
            if split == "test" and row["Author"].casefold().strip() in used_authors:
                continue
            metadata[key] = row

    rows = []
    rng = random.Random(217)
    taken = set()
    clean = {k for k in boxes.keys() & metadata.keys() if all(
        not set(b["flags"]) & {"IsGroupOf", "IsDepiction", "IsInside"} and area(b) > 0
        for b in boxes[k]
    )}
    for label in ("banana","orange","pear","apple"):
        ids = sorted(k for k in clean - taken if
                     any(b["label"] == label for b in boxes[k]) and
                     not TITLE_EXCLUDE.search(metadata[k]["Title"]))
        rng.shuffle(ids)
        if split == "train":
            name = re.compile(rf"\b{label}s?\b",re.I)
            ids.sort(key=lambda i: (
                not (label == "banana" and 2 <= sum(b["label"] == label for b in boxes[i]) <= 8),
                not (bool(SCENE_TITLE.search(metadata[i]["Title"])) or len({b["label"] for b in boxes[i]}) > 1),
                not bool(name.search(metadata[i]["Title"])),
                len(boxes[i]) > 12,
                max(area(b) for b in boxes[i]) < .02,
            ))
        else:
            ids.sort(key=lambda i: (
                not (label == "banana" and 2 <= sum(b["label"] == label for b in boxes[i]) <= 10),
                len(boxes[i]) > 12,
                max(area(b) for b in boxes[i]) < .02,
            ))
        ids=ids[:(112 if label=="banana" else 85) if split=="train" else 52]
        rows.extend((i,label) for i in ids)
        taken.update(ids)
    if split == "train":
        bunch = sorted(k for k in (boxes.keys() & metadata.keys()) - taken if
                       any(b["label"] == "banana" and "IsGroupOf" in b["flags"] for b in boxes[k]) and
                       not TITLE_EXCLUDE.search(metadata[k]["Title"]))
        rng.shuffle(bunch)
        bunch.sort(key=lambda k: not bool(re.search(r"\b(bunch|banana|bananas)\b",metadata[k]["Title"],re.I)))
        rows.extend((i,"bunch") for i in bunch[:40])
        taken.update(bunch[:40])
    for name in NEGATIVE_CANDIDATES:
        ids = sorted(k for k in (backgrounds.keys() & metadata.keys()) - boxes.keys() - taken if name in backgrounds[k])
        rng.shuffle(ids)
        ids=ids[:14 if split=="train" else 9]
        rows.extend((i,"negative") for i in ids)
        taken.update(ids)
    if split == "test":
        bunch = sorted(k for k in (boxes.keys() & metadata.keys()) - taken if
                       any(b["label"] == "banana" and "IsGroupOf" in b["flags"] for b in boxes[k]) and
                       not TITLE_EXCLUDE.search(metadata[k]["Title"]))
        rng.shuffle(bunch)
        rows.extend((i, "bunch") for i in bunch[:35])
    catalog = []
    for image_id, group in rows:
        photo=metadata[image_id]
        catalog.append({
            "id": image_id, "source_split": split, "group": group,
            "photo": {"url":f"https://open-images-dataset.s3.amazonaws.com/{split}/{image_id}.jpg",
                      "landing_url":photo["OriginalLandingURL"],"author":photo["Author"],
                      "license":photo["License"],"title":photo["Title"],"rotation":photo["Rotation"]},
            "annotations":{"source":"Open Images V7 download catalog","file":f"{split}-boxes.csv",
                           "boxes":boxes.get(image_id,[])},
            "background_labels":sorted(backgrounds.get(image_id,[])),
        })
    # One catalog per source partition so downloads can run concurrently.
    write_json(ROOT/f"{split}-candidates.json",catalog)
    print(split, Counter(r["group"] for r in catalog))


def sheets(split, root=ROOT, catalog=None, combine_backgrounds=False):
    out=root/"review"
    out.mkdir(exist_ok=True)
    records=load_json(catalog or root/f"{split}-candidates.json")
    if combine_backgrounds:
        records = [row if row["annotations"]["boxes"] else {**row, "group": "background"}
                   for row in records]
    font=ImageFont.load_default(size=13)
    for group in dict.fromkeys(r["group"] for r in records):
        group_rows=[(i,r) for i,r in enumerate(records) if r["group"]==group]
        for offset in range(0,len(group_rows),30):
            page=group_rows[offset:offset+30]
            cnv=Image.new("RGB",(5*237,((len(page)+4)//5)*174),"#f3f5f7")
            draw=ImageDraw.Draw(cnv)
            for j,(idx,row) in enumerate(page):
                left,top=(j%5)*237,(j//5)*174
                path=root/"photos"/f"{row['id']}.jpg"
                if not path.exists():
                    draw.text((left+3,top+150),f"{idx}  missing",fill="black",font=font)
                    continue
                try:
                    with Image.open(path) as src:
                        im=ImageOps.exif_transpose(src).convert("RGB")
                except OSError:
                    draw.text((left+3,top+150),f"{idx}  corrupt",fill="black",font=font)
                    continue
                im.thumbnail((232,144))
                cnv.paste(im,(left,top))
                for box in row["annotations"]["boxes"]:
                    x0,y0,x1,y1=box["xyxy"]
                    draw.rectangle((left+x0*im.width, top+y0*im.height,
                                    left+x1*im.width,top+y1*im.height),
                                   outline=COLORS[box["label"]],width=2)
                draw.text((left+2,top+146),f"{idx} | {row['photo']['title'][:29]}",fill="black",font=font)
            cnv.save(out/f"{split}-{group}-{offset//30:02}.jpg",quality=86)
    print(out)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=["select","download","sheets"])
    parser.add_argument("split",choices=["train","test"])
    args=parser.parse_args()
    if args.command=="select":
        select(args.split)
    elif args.command=="sheets":
        sheets(args.split)
    else:
        selection = ROOT / f"download-{args.split}"
        selection.mkdir(exist_ok=True)
        link = selection / "photos"
        if not link.exists():
            link.symlink_to((ROOT/"photos").resolve(),target_is_directory=True)
        write_json(selection/"candidates.json",load_json(ROOT/f"{args.split}-candidates.json"))
        return download(selection,None,args.split)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
