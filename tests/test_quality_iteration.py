from fruit_cv.detector import keep_candidates


def detection(label, confidence, bbox):
    return {"label": label, "confidence": confidence, "bbox_xyxy": bbox}


def test_cross_class_suppression_keeps_adjacent_and_same_class_fruit():
    apple = detection("apple", .9, [0, 0, 10, 10])
    pear_duplicate = detection("pear", .8, [0, 0, 10, 10])
    real_pear = detection("pear", .7, [6, 0, 16, 10])
    second_apple = detection("apple", .5, [0, 0, 10, 10])
    rows = [apple, pear_duplicate, real_pear, second_apple]
    assert keep_candidates(rows, .4) == rows
    assert keep_candidates(rows, .4, cross_class_iou=.7) == [apple, real_pear, second_apple]


def test_class_threshold_is_applied_before_cross_class_suppression():
    apple = detection("apple", .8, [0, 0, 10, 10])
    pear = detection("pear", .9, [0, 0, 10, 10])
    settings = {"apple": .5, "banana": .5, "pear": .95, "orange": .5}
    assert keep_candidates([pear, apple], .5, settings, .7) == [apple]
