"""Build the fresh audit set from manually reviewed Open Images entries."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path
import random

import imagehash

from fruit_cv.images import load_image
from scripts.build_v2 import photo_key, author_key
from scripts.openimages import load_json, write_json
from scripts.prepare_data import build_dataset, reviewed_rows


def build(root, out, prior_manifest):
    if out.exists():
        raise FileExistsError(out)
    prior = load_json(prior_manifest)
    known_authors = {author_key(r) for r in prior}
    known_urls = {photo_key(r["photo"]["landing_url"]) for r in prior}
    known_hashes = [imagehash.hex_to_hash(r["phash"]) for r in prior]
    known_sha = {r["sha256"] for r in prior}
    catalog = {r["id"]:r for r in load_json(root/"candidates.json")}
    keep, negatives = [], []
    for review in load_json(root/"review.json"):
        row = catalog[review["id"]]
        path = root/"photos"/f"{row['id']}.jpg"
        if author_key(row) in known_authors:
            continue
        key = photo_key(row["photo"]["landing_url"])
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        visual = imagehash.phash(load_image(path))
        if key in known_urls or digest in known_sha or any(visual - h <= 4 for h in known_hashes):
            continue
        known_urls.add(key)
        known_sha.add(digest)
        known_hashes.append(visual)
        boxes = review.get("boxes",row["annotations"]["boxes"])
        (keep if boxes else negatives).append(review)
    # Keep all reviewed fruit depictions plus a deterministic sample of other negatives.
    challenging = [r for r in negatives if r.get("tags")]
    generic = [r for r in negatives if not r.get("tags")]
    random.Random(582).shuffle(generic)
    keep.extend(challenging + generic[:32-len(challenging)])
    review_file = root/"frozen-review.json"
    write_json(review_file,keep)
    manifest = reviewed_rows(root,review_file,{"test"})
    build_dataset(root,out,manifest)
    summary = {"images":len(manifest),"negative":sum(not r["boxes"] for r in manifest),
               "instances":Counter(b["label"] for r in manifest for b in r["boxes"]),
               "bunch":sum("banana_bunch" in r["tags"] for r in manifest),
               "authors":len({author_key(r) for r in manifest})}
    write_json(out/"summary.json",summary)
    write_json(out/"review.json",keep)
    print(summary)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("data/openimages-audit"))
    parser.add_argument("--out",type=Path,default=Path("data/quality-audit"))
    parser.add_argument("--prior-manifest",type=Path,default=Path("data/dataset-v2/manifest.json"))
    args=parser.parse_args()
    build(args.root,args.out,args.prior_manifest)
