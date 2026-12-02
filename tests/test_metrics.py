import math

from calib.metrics import accuracy_at_coverage, auroc, brier, ece, reliability_bins


def test_perfectly_calibrated_answers_have_zero_ece():
    # 10 answers at 80% confidence, 8 of them right: confidence matches accuracy.
    assert ece([0.8] * 10, [1] * 8 + [0] * 2) == 0.0


def test_overconfidence_shows_as_the_gap():
    # 90% confident, but only half right: a gap of 0.4.
    assert math.isclose(ece([0.9] * 4, [1, 1, 0, 0]), 0.4)


def test_ece_weights_each_group_by_its_size():
    conf = [0.95] * 3 + [0.25]          # top group: 3 answers, bottom group: 1
    corr = [1, 1, 0] + [1]
    expected = 3 / 4 * abs(2 / 3 - 0.95) + 1 / 4 * abs(1 - 0.25)
    assert math.isclose(ece(conf, corr), expected)


def test_full_confidence_joins_the_top_group():
    assert reliability_bins([1.0], [1])[0]["low"] == 0.9


def test_brier_score():
    assert math.isclose(brier([1.0, 0.0], [1, 0]), 0.0)
    assert math.isclose(brier([0.5, 0.5], [1, 0]), 0.25)


def test_auroc_from_perfect_to_useless():
    assert auroc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]) == 1.0
    assert auroc([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0]) == 0.0
    assert auroc([0.5, 0.5], [1, 0]) == 0.5


def test_deferring_the_least_confident_answers_raises_accuracy():
    conf = [0.9, 0.8, 0.7, 0.6, 0.2]
    corr = [1, 1, 1, 1, 0]
    assert accuracy_at_coverage(conf, corr, 1.0) == 0.8
    assert accuracy_at_coverage(conf, corr, 0.8) == 1.0
