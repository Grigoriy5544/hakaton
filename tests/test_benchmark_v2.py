from scripts.benchmark_v2 import choose_threshold, compare_uncertainty
from scripts.evaluate import truths_by_frame


def test_calibration_prefers_exact_counts_with_all_classes():
    truth = truths_by_frame({
        "images": [{"id": 1}, {"id": 2}],
        "annotations": [{"image_id": 1, "category_id": 2, "bbox": [1, 1, 10, 10]}],
    })
    frames = {1: [{"class_id": 2, "confidence": .8, "bbox_xyxy": [1, 1, 11, 11]}],
              2: [{"class_id": 1, "confidence": .3, "bbox_xyxy": [1, 1, 11, 11]}]}
    best, _ = choose_threshold(frames, truth)
    assert best["confidence"] == .8
    assert best["all_counts_correct"] == 1
    assert best["macro_count_mae"] == 0


def test_paired_bootstrap_preserves_paired_errors():
    fields = {"file": "a", "author_group": "one",
              "total_count_error": 1, "class_count_error_sum": 1, "all_correct": False}
    new = {**fields, "total_count_error": 0, "class_count_error_sum": 0, "all_correct": True}
    got = compare_uncertainty([fields], [new], samples=40)
    assert got["exact_rate_delta"] == [1, 1]
    assert got["total_mae_delta"] == [-1, -1]
