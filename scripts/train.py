"""Measure a short run or fine-tune YOLO11n on a prepared dataset."""
import argparse
import importlib.metadata
import platform
import subprocess
import time
from pathlib import Path

import yaml

from fruit_cv.detector import CLASSES, load_checkpoint, sha256
from scripts.openimages import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=Path("weights/yolo11n.pt"))
    parser.add_argument("--config", type=Path, default=Path("configs/train.yaml"))
    parser.add_argument("--device", choices=["mps", "cpu"], required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--batch", type=int)
    args = parser.parse_args()
    manifest = args.data.parent / "manifest.json"
    if not all(path.is_file() for path in (args.data, args.weights, manifest)):
        parser.error("Нужны локальные исходные веса, data.yaml и подготовленный manifest.json")
    if args.run.exists():
        parser.error("Укажи новый каталог прогона")
    import torch

    if args.device == "mps":
        if not torch.backends.mps.is_available():
            parser.error("PyTorch MPS недоступен. Используй --device cpu")
        tensor = torch.ones(8, device="mps", requires_grad=True)
        tensor.square().sum().backward()
        torch.mps.synchronize()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    options = {**config["common"], **config[args.device], "device": args.device}
    if args.smoke:
        options.update(epochs=3, patience=0, close_mosaic=0)
    if args.batch is not None:
        options["batch"] = args.batch
    args.run.mkdir(parents=True)
    record = {
        "smoke": args.smoke, "status": "running", "options": options,
        "base_sha256": sha256(args.weights), "dataset_sha256": sha256(manifest),
        "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "git_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()),
        "python": platform.python_version(), "system": platform.platform(),
        "packages": {name: importlib.metadata.version(name) for name in ("ultralytics", "torch", "torchvision")},
    }
    write_json(args.run / "run_manifest.json", record)
    started = time.monotonic()
    epoch_started = None
    epochs = []
    model = load_checkpoint(args.weights)

    def on_train_epoch_start(_trainer):
        nonlocal epoch_started
        epoch_started = time.monotonic()

    def on_fit_epoch_end(trainer):
        nonlocal epoch_started
        if epoch_started is None:
            return
        duration = time.monotonic() - epoch_started
        epoch_started = None
        epochs.append(duration)
        print(f"epoch={trainer.epoch + 1} seconds={duration:.2f}", flush=True)

    model.add_callback("on_train_epoch_start", on_train_epoch_start)
    model.add_callback("on_fit_epoch_end", on_fit_epoch_end)
    try:
        model.train(data=str(args.data.resolve()), project=str(args.run.resolve()), name="fit", **options)
        weights_dir = args.run / "fit" / "weights"
        best = load_checkpoint(weights_dir / "best.pt")
        if tuple(best.names.values()) != CLASSES:
            raise RuntimeError(f"Веса имеют другой набор классов: {best.names}")
        record["weights_sha256"] = {name: sha256(weights_dir / name) for name in ("best.pt", "last.pt")}
        record["status"] = "complete"
    finally:
        record.update(elapsed_seconds=time.monotonic() - started, epoch_seconds=epochs)
        if record["status"] == "running":
            record["status"] = "failed"
        write_json(args.run / "run_manifest.json", record)


if __name__ == "__main__":
    main()
