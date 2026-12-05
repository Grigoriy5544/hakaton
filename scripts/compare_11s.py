"""Freeze YOLO11s inference profiles on validation and compare on held-out photos."""
import argparse
from collections import Counter
from pathlib import Path

from fruit_cv.detector import CLASSES, load_checkpoint, read_config, sha256
from scripts.benchmark_v2 import collect, compare_uncertainty, frame_counts
from scripts.evaluate import coco_ap, diagnostics, match, truths_by_frame, working_metrics
from scripts.openimages import load_json, write_json
from scripts.quality_iteration import calibrate, count_score, filter_frames, folds_by_author, infer_options


def models(baseline, previous, variants):
    prior = previous["candidate"]
    if prior["name"] != "new_nano":
        raise ValueError("The previous validated YOLO11n profile is required")
    if sha256(baseline.weights) != baseline.weights_sha256:
        raise ValueError("v1 checksum does not match the released config")
    if sha256(Path(prior["weights"])) != previous["candidate_sha256"]:
        raise ValueError("The YOLO11n candidate checksum does not match")
    return {
        "v1": {"weights": str(baseline.weights), "size": baseline.imgsz,
               "profile": {"confidence": baseline.confidence}},
        "v2_nano": {key: prior[key] for key in ("weights", "size", "profile")},
        **{name: {"weights": str(weights)} for name, weights in variants},
    }


def trial_profiles(checkpoint, dataset, coco, expected, folds, baseline):
    for size, nms in ((640, baseline.nms_iou), (800, baseline.nms_iou), (640, .72), (800, .72)):
        options = {**infer_options(baseline, size), "nms_iou": nms}
        predictions, _ = collect(checkpoint, dataset, "val", coco, options)
        for kind in ("shared", "cross_class", "per_class"):
            held = {}
            for fold in folds:
                omitted = set(fold)
                profile = calibrate(predictions, expected, [i for i in expected if i not in omitted], kind)
                held.update(filter_frames({i: predictions[i] for i in fold}, profile))
            yield {
                "size": size, "kind": kind, "nms_iou": nms,
                "profile": calibrate(predictions, expected, list(expected), kind),
                "validation_score": count_score(held, expected, {"confidence": 0}, list(expected)),
            }


def freeze(dataset, previous, variants, output):
    output.mkdir(parents=True, exist_ok=False)
    baseline = read_config()
    coco_path = dataset / "val-coco.json"
    coco = load_json(coco_path)
    expected = {i: Counter({label: len(items[j]) for j, label in enumerate(CLASSES, 1) if items[j]})
                for i, items in truths_by_frame(coco).items()}
    folds = folds_by_author(coco, load_json(dataset / "manifest.json"))
    selected = models(baseline, previous, variants)
    for name, row in selected.items():
        checkpoint = load_checkpoint(Path(row["weights"]))
        if tuple(checkpoint.names.values()) != CLASSES:
            raise ValueError(f"{name} has unexpected classes")
        row["weights_sha256"] = sha256(Path(row["weights"]))
        if "profile" in row:
            predictions, _ = collect(checkpoint, dataset, "val", coco, infer_options(baseline, row["size"]))
            row["validation_score"] = count_score(predictions, expected, row["profile"], list(expected))
        else:
            options = list(trial_profiles(checkpoint, dataset, coco, expected, folds, baseline))
            row.update(max(options, key=lambda variant: variant["validation_score"]))
            row["validation_options"] = options
        print(name, row["size"], row["profile"], row["validation_score"], flush=True)
    write_json(output / "profiles.json", {
        "validation_sha256": sha256(coco_path), "models": selected,
    })


def audit(dataset, profiles, output):
    output.mkdir(parents=True, exist_ok=False)
    baseline = read_config()
    coco_path = dataset / "test-coco.json"
    coco = load_json(coco_path)
    truth = truths_by_frame(coco)
    authors = {r["id"]: r["photo"]["author"].casefold().strip() for r in load_json(dataset / "manifest.json")}
    scores, counts = {}, {}
    for name, row in profiles["models"].items():
        weights = Path(row["weights"])
        if sha256(weights) != row["weights_sha256"]:
            raise ValueError(f"{name} checksum does not match the frozen profile")
        profile = row["profile"]
        options = infer_options(baseline, row["size"])
        options["nms_iou"] = row.get("nms_iou", options["nms_iou"])
        raw, timings = collect(load_checkpoint(weights), dataset, "test", coco, options)
        filtered = filter_frames(raw, profile)
        work = working_metrics(match(filtered, truth), truth, 0)
        ap, per_class_ap = coco_ap(coco_path, raw)
        for label in CLASSES:
            work["per_class"][label].update(per_class_ap[label])
        rows = frame_counts(coco, filtered, truth, 0, authors)
        positive = [record for record in rows if any(record["actual"].values())]
        scores[name] = {
            **work, **ap, "profile": profile, "inference": options,
            "confidence": profile["confidence"], "weights_sha256": row["weights_sha256"],
            "positive_frames": len(positive), "positive_exact": sum(r["all_correct"] for r in positive),
            "macro_count_mae": sum(work["per_class"][k]["mae_count"] for k in CLASSES) / len(CLASSES),
            "slices": diagnostics(coco, filtered, truth, 0),
            "seconds_prediction": sum(timings[1:]) / len(timings[1:]),
        }
        counts[name] = rows
        write_json(output / f"{name}-counts.json", rows)
        write_json(output / f"{name}-detections.json", filtered)
        print(name, scores[name]["all_counts_correct"], scores[name]["macro_f1"], flush=True)
    write_json(output / "metrics.json", {
        "frames": len(coco["images"]), "test_sha256": sha256(coco_path),
        "validation_sha256": profiles["validation_sha256"], "runs": scores,
        "paired_95pct_intervals": {name: compare_uncertainty(counts["v1"], rows)
                                  for name, rows in counts.items() if name != "v1"},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("freeze", "audit"):
        command = commands.add_parser(action)
        command.add_argument("--dataset", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        if action == "freeze":
            command.add_argument("--previous", type=Path, required=True)
            command.add_argument("--small", nargs=2, action="append", metavar=("NAME", "WEIGHTS"), required=True)
        else:
            command.add_argument("--profiles", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "freeze":
        names = [name for name, _ in args.small]
        if len(set(names)) != len(names) or set(names) & {"v1", "v2_nano"}:
            parser.error("Use a unique name for every YOLO11s checkpoint")
        freeze(args.dataset, load_json(args.previous), args.small, args.output)
    else:
        audit(args.dataset, load_json(args.profiles), args.output)


if __name__ == "__main__":
    main()
