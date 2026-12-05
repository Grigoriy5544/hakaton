"""Calibrate YOLO11s on validation, compare frozen models on Open Images test."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import random
import time

from fruit_cv.detector import CLASSES, COLLECTION_CONFIDENCE, load_checkpoint, predict, read_config, sha256
from fruit_cv.images import load_image
from scripts.evaluate import coco_ap, diagnostics, match, truths_by_frame, working_metrics
from scripts.openimages import load_json, write_json


def collect(checkpoint, dataset, split, coco, options):
    predictions = {}
    timings = []
    for row in coco["images"]:
        image = load_image(dataset / "images" / split / row["file_name"])
        started = time.perf_counter()
        predictions[row["id"]] = predict(checkpoint, image, **options)
        timings.append(time.perf_counter() - started)
    return predictions, timings


def class_mae(report):
    """Average of the class-wise count MAE values."""
    return sum(report["per_class"][label]["mae_count"] for label in CLASSES) / len(CLASSES)


def choose_threshold(predictions, truth):
    matched = match(predictions, truth)
    scores = sorted({score for score, *_ in matched} | {COLLECTION_CONFIDENCE, 1.0})
    reports = [working_metrics(matched, truth, score) for score in scores]
    for row in reports:
        row["macro_count_mae"] = class_mae(row)
    best = max(reports, key=lambda row: (
        row["all_counts_correct"], -row["macro_count_mae"], row["macro_f1"], row["confidence"],
    ))
    return best, [{k: row[k] for k in ("confidence", "all_counts_correct", "macro_count_mae", "macro_f1")}
                  for row in reports]


def frame_counts(coco, predictions, truth, threshold, authors):
    frames = []
    for row in coco["images"]:
        image_id = row["id"]
        predicted = Counter(p["class_id"] for p in predictions[image_id] if p["confidence"] >= threshold)
        actual = {i: len(truth[image_id][i]) for i in range(1, len(CLASSES) + 1)}
        errors = [abs(predicted[i] - actual[i]) for i in actual]
        frames.append({
            "file": row["file_name"], "tags": row["tags"], "author_group": authors[Path(row["file_name"]).stem],
            "actual": {label: actual[i] for i, label in enumerate(CLASSES, 1)},
            "predicted": {label: predicted[i] for i, label in enumerate(CLASSES, 1)},
            "all_correct": not any(errors),
            "total_count_error": abs(sum(predicted.values()) - sum(actual.values())),
            "class_count_error_sum": sum(errors),
        })
    return frames


def compare_uncertainty(baseline, candidate, samples=4000):
    """Paired bootstrap of exact count rate and errors, resampled by photographer."""
    groups = defaultdict(list)
    for old, new in zip(baseline, candidate, strict=True):
        if old["file"] != new["file"]:
            raise ValueError("Predictions refer to different test photos")
        groups[old["author_group"]].append((
            int(new["all_correct"]) - int(old["all_correct"]),
            new["total_count_error"] - old["total_count_error"],
            new["class_count_error_sum"] - old["class_count_error_sum"],
        ))
    rng = random.Random(217)
    options = list(groups.values())
    distributions = [[], [], []]
    for _ in range(samples):
        rows = [r for g in rng.choices(options, k=len(options)) for r in g]
        for j, dist in enumerate(distributions):
            dist.append(sum(row[j] for row in rows) / len(rows))
    return {name: [sorted(values)[int(.025 * samples)], sorted(values)[int(.975 * samples) - 1]]
            for name, values in zip(("exact_rate_delta", "total_mae_delta", "sum_class_mae_delta"), distributions)}


def assess(checkpoint, checkpoint_path, dataset, coco, options, threshold, author_groups):
    predictions, timings = collect(checkpoint, dataset, "test", coco, options)
    truth = truths_by_frame(coco)
    scores = working_metrics(match(predictions, truth), truth, threshold)
    metrics, per_class_ap = coco_ap(dataset / "test-coco.json", predictions)
    for label, ap in per_class_ap.items():
        scores["per_class"][label].update(ap)
    slices = diagnostics(coco, predictions, truth, threshold)
    frames = frame_counts(coco, predictions, truth, threshold, author_groups)
    positives = [row for row in frames if any(row["actual"].values())]
    return ({
        **scores, **metrics, "macro_count_mae": class_mae(scores),
        "weights_sha256": sha256(checkpoint_path), "slices": slices,
        "positive_frames": len(positives),
        "positive_exact_rate": sum(row["all_correct"] for row in positives) / len(positives),
        "seconds_per_prediction_after_first": sum(timings[1:]) / (len(timings) - 1),
    }, predictions, frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/dataset-v2"))
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    frozen = read_config()
    if frozen.weights_sha256 != sha256(frozen.weights):
        raise ValueError("v1 weights mismatch")
    options = {name: getattr(frozen, name) for name in ("imgsz", "nms_iou", "max_det", "device")}
    candidate = load_checkpoint(args.candidate)
    v1 = load_checkpoint(frozen.weights)
    for model in (candidate, v1):
        if tuple(model.names.values()) != CLASSES:
            raise ValueError(f"Wrong classes {model.names}")

    dev = load_json(args.dataset / "val-coco.json")
    dev_predictions, _ = collect(candidate, args.dataset, "val", dev, options)
    calibration, curve = choose_threshold(dev_predictions, truths_by_frame(dev))
    write_json(args.output / "calibration.json", {
        "dataset_sha256": sha256(args.dataset / "val-coco.json"),
        "weights_sha256": sha256(args.candidate), "chosen": calibration, "curve": curve,
    })
    test_file = args.dataset / "test-coco.json"
    coco = load_json(test_file)
    manifest = load_json(args.dataset / "manifest.json")
    author_groups = {}
    for row in manifest:
        if row["split"] == "test":
            author = row["photo"]["author"].casefold().strip()
            author_groups[row["id"]] = author
    report = {
        "test_frames": len(coco["images"]), "test_sha256": sha256(test_file),
        "dataset_sha256": sha256(args.dataset / "manifest.json"), "inference": options,
        "collection_confidence": COLLECTION_CONFIDENCE, "matching_iou": 0.50,
    }
    frames = {}
    variants = [
        ("v1", v1, frozen.weights, frozen.confidence),
        ("v2", candidate, args.candidate, calibration["confidence"]),
    ]
    for name, model, weights, threshold in variants:
        report[name], predictions, frames[name] = assess(
            model, weights, args.dataset, coco, options, threshold, author_groups,
        )
        write_json(args.output / f"{name}-test-detections.json", predictions)
        write_json(args.output / f"{name}-test-counts.json", frames[name])
    report["paired_95pct_intervals"] = compare_uncertainty(frames["v1"], frames["v2"])
    write_json(args.output / "metrics.json", report)
    print(args.output / "metrics.json")


if __name__ == "__main__":
    main()
