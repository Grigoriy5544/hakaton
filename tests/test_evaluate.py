import pytest

from scripts.evaluate import coco_ap, match, select_threshold, truths_by_frame, working_metrics
from scripts.openimages import write_json


@pytest.fixture
def ground_truth():
    return {
        "images": [{"id": 1}, {"id": 2}],
        "categories": [{"id": i, "name": label} for i, label in
                       enumerate(("apple", "banana", "pear", "orange"), 1)],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [1, 1, 10, 10], "area": 100, "iscrowd": 0},
            {"id": 2, "image_id": 1, "category_id": 3, "bbox": [20, 20, 10, 10], "area": 100, "iscrowd": 0},
        ],
    }


def test_one_match_per_instance_and_mae(ground_truth):
    pred = {1: [
        {"class_id": 1, "confidence": 0.9, "bbox_xyxy": [1, 1, 11, 11]},
        {"class_id": 1, "confidence": 0.7, "bbox_xyxy": [1, 1, 11, 11]},
    ], 2: [{"class_id": 1, "confidence": 0.1, "bbox_xyxy": [1, 1, 11, 11]}]}
    truth = truths_by_frame(ground_truth)
    matches = match(pred, truth)
    report = working_metrics(matches, truth, 0.1)
    assert report["per_class"]["apple"]["tp"] == 1
    assert report["per_class"]["apple"]["fp"] == 2
    assert report["per_class"]["pear"]["fn"] == 1
    assert report["mae_count"] == 0.5
    assert report["per_class"]["apple"]["precision"] == pytest.approx(1 / 3)
    best, _ = select_threshold(matches, truth)
    assert best["confidence"] == 0.9
    assert best["macro_f1"] == 0.25


def test_coco_ap_includes_target_class_missing_from_baseline(tmp_path, ground_truth):
    path = tmp_path / "val.json"
    write_json(path, ground_truth)
    overall, per_class = coco_ap(path, {
        1: [{"class_id": 1, "confidence": 0.9, "bbox_xyxy": [1, 1, 11, 11]}], 2: [],
    })
    assert per_class["apple"]["ap50"] == pytest.approx(1.0)
    assert per_class["pear"]["ap50"] == 0.0
    assert overall["map50"] == pytest.approx(0.5)
