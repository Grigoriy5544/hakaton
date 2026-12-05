"""Select a counting candidate on grouped validation folds and audit frozen settings."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import random

import yaml

from fruit_cv.detector import CLASSES, keep_candidates, load_checkpoint, read_config, sha256
from scripts.benchmark_v2 import collect, compare_uncertainty, frame_counts
from scripts.evaluate import coco_ap, diagnostics, match, truths_by_frame, working_metrics
from scripts.openimages import load_json, write_json

SCORE_GRID = (.13, .20, .27, .34, .41, .48, .55, .62, .69, .77, .85)
OVERLAP_CHOICES = (None, .70, .83)
BASELINE = Path("configs/detector.yaml")


def filter_frames(predictions, profile):
    return {i: keep_candidates(detections, profile["confidence"], profile.get("class_confidence"),
                               profile.get("cross_class_iou")) for i, detections in predictions.items()}


def count_score(predictions, expected, profile, ids):
    exact = positives = false_negatives = negatives = l1 = 0
    conf, classes, overlap = profile["confidence"], profile.get("class_confidence"), profile.get("cross_class_iou")
    for image_id in ids:
        predicted = Counter(row["label"] for row in keep_candidates(predictions[image_id], conf, classes, overlap))
        actual = expected[image_id]
        if actual:
            positives += 1
            exact += actual == predicted
        else:
            negatives += 1
            false_negatives += bool(predicted)
        l1 += sum(abs(predicted[c] - actual[c]) for c in CLASSES)
    exact_rate = exact / max(positives, 1)
    negative_fp = false_negatives / max(negatives, 1)
    mae = l1 / (len(ids) * len(CLASSES))
    return exact_rate - .4 * negative_fp - .15 * mae


def calibrate(predictions, expected, ids, kind):
    """Fixed small grid and two coordinate sweeps, with validation labels only."""
    profs = [{"confidence": c, "cross_class_iou": overlap}
             for c in SCORE_GRID for overlap in OVERLAP_CHOICES]
    if kind == "shared":
        profs = [row for row in profs if row["cross_class_iou"] is None]
    score = lambda row: count_score(predictions, expected, row, ids)
    best = max(profs, key=score)
    if kind != "per_class":
        return best
    for initial in (best, {"confidence": .41, "cross_class_iou": None}):
        profile = {**initial, "class_confidence":dict.fromkeys(CLASSES, initial["confidence"])}
        for _ in range(2):
            for label in CLASSES:
                variants = [{**profile, "class_confidence":{**profile["class_confidence"], label: c}}
                            for c in SCORE_GRID]
                profile = max([profile, *variants], key=score)
        best = max([best, profile], key=score)
    return best


def folds_by_author(coco, manifest):
    author_by_stem = {r["id"]:r["photo"]["author"].casefold().strip() for r in manifest}
    groups = defaultdict(list)
    for row in coco["images"]:
        groups[author_by_stem[Path(row["file_name"]).stem]].append(row["id"])
    keys = sorted(groups)
    random.Random(582).shuffle(keys)
    folds = [[], [], []]
    for author in keys:
        min(folds, key=len).extend(groups[author])
    return folds


def infer_options(config, size=None):
    return {"imgsz": size or config.imgsz, "nms_iou": config.nms_iou,
            "max_det": config.max_det, "device": config.device}


def tune(dataset, nano, small, output):
    output.mkdir(parents=True, exist_ok=False)
    base = read_config(BASELINE)
    coco = load_json(dataset/"val-coco.json")
    truth = truths_by_frame(coco)
    expected = {i: Counter({label:len(items[j]) for j,label in enumerate(CLASSES,1) if items[j]})
                for i,items in truth.items()}
    manifest = load_json(dataset/"manifest.json")
    folds = folds_by_author(coco, manifest)
    ids = list(expected)
    ranks = []
    for name, weights in (("released_nano",base.weights),("new_nano",nano),("new_small",small)):
        model = load_checkpoint(weights)
        if tuple(model.names.values()) != CLASSES:
            raise ValueError(f"{name} has unexpected classes")
        for size in (640,800):
            options = infer_options(base,size)
            pred, _ = collect(model,dataset,"val",coco,options)
            write_json(output/f"{name}-{size}-validation-detections.json",pred)
            if name=="released_nano" and size==640:
                profile = {"confidence":base.confidence}
                ranks.append({"name":name,"size":size,"weights":str(weights),"kind":"released",
                              "profile":profile,
                              "held_validation_score":count_score(pred,expected,profile,ids)})
            for kind in ("shared","cross_class","per_class"):
                held = {}
                local_profiles = []
                for fold in folds:
                    fold_set = set(fold)
                    local = calibrate(pred,expected,[i for i in ids if i not in fold_set],kind)
                    held.update(filter_frames({i:pred[i] for i in fold},local))
                    local_profiles.append(local)
                final = calibrate(pred,expected,ids,kind)
                ranks.append({"name":name,"size":size,"weights":str(weights),"kind":kind,
                              "profile":final, "fold_profiles":local_profiles,
                              "held_validation_score":count_score(held,expected,{"confidence":0},ids)})
        print("Calibrated",name,flush=True)
    order = {"released":0,"shared":1,"cross_class":2,"per_class":3}
    ranks.sort(key=lambda r:(-r["held_validation_score"],r["size"],order[r["kind"]]))
    chosen = ranks[0]
    write_json(output/"selection.json",{
        "validation_sha256":sha256(dataset/"val-coco.json"),"candidate":chosen,
        "candidate_sha256":sha256(Path(chosen["weights"])),"baseline_sha256":sha256(base.weights),
        "ranked_variants":ranks,
    })
    print("Selected",chosen,flush=True)


def audit(dataset, selection, output):
    output.mkdir(parents=True, exist_ok=False)
    base = read_config(BASELINE)
    chosen = selection["candidate"]
    candidate = Path(chosen["weights"])
    assert sha256(candidate)==selection["candidate_sha256"]
    assert sha256(base.weights)==selection["baseline_sha256"]==base.weights_sha256
    coco_path = dataset/"test-coco.json"
    coco = load_json(coco_path)
    truth = truths_by_frame(coco)
    authors = {r["id"]:r["photo"]["author"].casefold().strip() for r in load_json(dataset/"manifest.json")}
    runs = [
        ("v1",base.weights,base.imgsz,{"confidence":base.confidence}),
        ("v2_candidate",candidate,chosen["size"],chosen["profile"]),
    ]
    report = {"frames":len(coco["images"]),"test_sha256":sha256(coco_path),"runs":{}}
    counts = {}
    for label, weights, size, profile in runs:
        opts = infer_options(base,size)
        raw, timings = collect(load_checkpoint(Path(weights)),dataset,"test",coco,opts)
        filtered = filter_frames(raw,profile)
        work = working_metrics(match(filtered,truth),truth,0)
        work["confidence"] = profile["confidence"]
        ap, per_class_ap = coco_ap(coco_path,raw)
        for k in CLASSES:
            work["per_class"][k].update(per_class_ap[k])
        rows = frame_counts(coco,filtered,truth,0,authors)
        positive = [r for r in rows if any(r["actual"].values())]
        report["runs"][label] = {
            **work, **ap,"weights_sha256":sha256(Path(weights)),"inference":opts,"profile":profile,
            "positive_frames":len(positive),"positive_exact":sum(r["all_correct"] for r in positive),
            "macro_count_mae":sum(work["per_class"][k]["mae_count"] for k in CLASSES)/len(CLASSES),
            "slices":diagnostics(coco,filtered,truth,0),
            "seconds_prediction":sum(timings[1:]) / len(timings[1:]),
        }
        counts[label] = rows
        write_json(output/f"{label}-counts.json",rows)
        write_json(output/f"{label}-detections.json",filtered)
    report["paired_95pct_intervals"] = compare_uncertainty(counts["v1"],counts["v2_candidate"])
    write_json(output/"metrics.json",report)
    config={"weights":"../weights/fruit-counter-v2-candidate.pt","model_version":"fruit-counter-v2-candidate",
            "weights_sha256":selection["candidate_sha256"],**infer_options(base,chosen["size"]),
            **{k:v for k,v in chosen["profile"].items() if v is not None}}
    (output/"detector-candidate.yaml").write_text(yaml.safe_dump(config,sort_keys=False),encoding="utf-8")
    print(output/"metrics.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd=parser.add_subparsers(dest="action",required=True)
    t=cmd.add_parser("tune")
    t.add_argument("--dataset",type=Path,required=True)
    t.add_argument("--nano",type=Path,required=True)
    t.add_argument("--small",type=Path,required=True)
    t.add_argument("--output",type=Path,required=True)
    a=cmd.add_parser("audit")
    a.add_argument("--dataset",type=Path,required=True)
    a.add_argument("--selection",type=Path,required=True)
    a.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.action=="tune":
        tune(args.dataset,args.nano,args.small,args.output)
    else:
        audit(args.dataset,load_json(args.selection),args.output)


if __name__=="__main__":
    main()
