"""COCO AP, threshold selection and diagnostics on one fixed validation set."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from fruit_cv.detector import CLASSES, COLLECTION_CONFIDENCE, build_result, predict, sha256
from fruit_cv.images import load_image
from scripts.openimages import load_json, write_json

IDS = dict(enumerate(CLASSES, start=1))


def iou(box, truth):
    x0, y0, x1, y1 = box
    tx, ty, tw, th = truth
    overlap = max(0, min(x1, tx + tw) - max(x0, tx)) * max(0, min(y1, ty + th) - max(y0, ty))
    return overlap / ((x1 - x0) * (y1 - y0) + tw * th - overlap)


def truths_by_frame(coco):
    grouped = {img["id"]: defaultdict(list) for img in coco["images"]}
    for row in coco["annotations"]:
        grouped[row["image_id"]][row["category_id"]].append(row["bbox"])
    return grouped


def match(predictions, truth):
    """Match highest confidence first, once per ground-truth instance."""
    matches = []
    for image_id, detections in predictions.items():
        taken = defaultdict(set)
        for detection in sorted(detections, key=lambda row: -row["confidence"]):
            cid = detection["class_id"]
            overlap, index = max(
                ((iou(detection["bbox_xyxy"], box), -i)
                 for i, box in enumerate(truth[image_id][cid]) if i not in taken[cid]),
                default=(0.0, 0),
            )
            hit = overlap >= 0.50
            if hit:
                taken[cid].add(-index)
            matches.append((detection["confidence"], image_id, cid, hit))
    return sorted(matches, key=lambda row: -row[0])


def working_metrics(matches, truth, threshold):
    true_counts = {i: Counter({cid: len(boxes) for cid, boxes in row.items()}) for i, row in truth.items()}
    tp = Counter()
    fp = Counter()
    pred_counts = defaultdict(Counter)
    for score, image_id, cid, hit in matches:
        if score < threshold:
            break
        (tp if hit else fp)[cid] += 1
        pred_counts[image_id][cid] += 1

    def ratio(top, bottom):
        return top / bottom if bottom else 0.0

    classes = {}
    for cid, label in IDS.items():
        actual = sum(row[cid] for row in true_counts.values())
        fn = actual - tp[cid]
        classes[label] = {
            "precision": ratio(tp[cid], tp[cid] + fp[cid]),
            "recall": ratio(tp[cid], actual),
            "f1": ratio(2 * tp[cid], 2 * tp[cid] + fp[cid] + fn),
            "mae_count": ratio(sum(abs(pred_counts[i][cid] - row[cid]) for i, row in true_counts.items()), len(truth)),
            "tp": tp[cid], "fp": fp[cid], "fn": fn,
        }
    errors = [abs(sum(pred_counts[i].values()) - sum(row.values())) for i, row in true_counts.items()]
    return {
        "confidence": threshold, "per_class": classes,
        "macro_f1": sum(row["f1"] for row in classes.values()) / len(IDS),
        "mae_count": ratio(sum(errors), len(truth)),
        "all_counts_correct": ratio(sum(pred_counts[i] == row for i, row in true_counts.items()), len(truth)),
    }


def select_threshold(matches, truth):
    scores = sorted({score for score, *_ in matches} | {COLLECTION_CONFIDENCE, 1.0})
    curve = [working_metrics(matches, truth, score) for score in scores]
    best = max(curve, key=lambda r: (r["macro_f1"], -r["mae_count"], r["confidence"]))
    return best, [{k: row[k] for k in ("confidence", "macro_f1", "mae_count")} for row in curve]


def coco_ap(path, predictions):
    ground_truth = COCO(str(path))
    records = []
    for image_id, detections in predictions.items():
        for d in detections:
            x0, y0, x1, y1 = d["bbox_xyxy"]
            records.append({
                "image_id": image_id, "category_id": d["class_id"],
                "bbox": [x0, y0, x1 - x0, y1 - y0], "score": d["confidence"],
            })
    if records:
        predicted = ground_truth.loadRes(records)
    else:
        predicted = COCO()
        predicted.dataset = {**ground_truth.dataset, "annotations": []}
        predicted.createIndex()
    evaluator = COCOeval(ground_truth, predicted, "bbox")
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    precision = evaluator.eval["precision"][:, :, :, 0, -1]

    def mean(values):
        valid = values[values >= 0]
        return float(np.mean(valid)) if valid.size else None

    return ({
        "map50": mean(precision[0]), "map50_95": mean(precision),
        "map50_common": mean(precision[0, :, [0, 1, 3]]),
        "map50_95_common": mean(precision[:, :, [0, 1, 3]]),
    }, {
        label: {"ap50": mean(precision[0, :, cid - 1]), "ap50_95": mean(precision[:, :, cid - 1])}
        for cid, label in IDS.items()
    })


def diagnostics(coco, predictions, truth, threshold):
    slices = defaultdict(list, {key: [] for key in ("negative", "pear", "banana_bunch", "artificial")})
    for row in coco["images"]:
        image_id = row["id"]
        for tag in row["tags"]:
            slices[tag].append(image_id)
        if truth[image_id].get(3) and image_id not in slices["pear"]:
            slices["pear"].append(image_id)
        if not any(truth[image_id].values()) and image_id not in slices["negative"]:
            slices["negative"].append(image_id)
    summary = {}
    for key, ids in slices.items():
        m = match({i: predictions[i] for i in ids}, truth)
        fps = [(i, cid) for score, i, cid, hit in m if score >= threshold and not hit]
        summary[key] = {"frames": len(ids), "fp": len(fps), "frames_with_fp": len({i for i, _ in fps})}
        if ids:
            summary[key].update(working_metrics(m, {i: truth[i] for i in ids}, threshold))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--trained", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/detector.yaml"))
    args = parser.parse_args()
    from ultralytics import YOLO

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    options = {key: config[key] for key in ("imgsz", "nms_iou", "max_det", "device")}
    path = args.dataset / "val-coco.json"
    coco = load_json(path)
    truth = truths_by_frame(coco)
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"validation_sha256": sha256(path), "collection_confidence": COLLECTION_CONFIDENCE,
              "matching_iou": 0.50, "inference": options}
    for name, weights in (("baseline", args.baseline), ("trained", args.trained)):
        if not weights.is_file():
            raise FileNotFoundError(weights)
        model = YOLO(str(weights.resolve()))
        predictions = {}
        for row in coco["images"]:
            image = load_image(args.dataset / "images" / "val" / row["file_name"])
            predictions[row["id"]] = predict(model, image, **options)
        write_json(args.output / f"{name}-candidates.json", predictions)
        matched = match(predictions, truth)
        working, curve = select_threshold(matched, truth)
        mean_ap, by_class = coco_ap(path, predictions)
        for label in CLASSES:
            working["per_class"][label].update(by_class[label])
        common_f1 = sum(working["per_class"][label]["f1"] for label in ("apple", "banana", "orange")) / 3
        report[name] = {
            "weights_sha256": sha256(weights), "class_names": model.names,
            **mean_ap, **working, "macro_f1_common": common_f1,
            "slices": diagnostics(coco, predictions, truth, working["confidence"]),
        }
        write_json(args.output / f"{name}-thresholds.json", curve)
        final = []
        for row in coco["images"]:
            image = load_image(args.dataset / "images" / "val" / row["file_name"])
            result = build_result(image, predictions[row["id"]], working["confidence"], name)
            final.append({"file": row["file_name"], "result": result})
        write_json(args.output / f"{name}-results.json", final)
    write_json(args.output / "metrics.json", report)
    print(args.output / "metrics.json")


if __name__ == "__main__":
    main()
