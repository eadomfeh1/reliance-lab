import numpy as np

from calib.calibrate import cross_fit, platt_apply, platt_fit
from calib.metrics import ece


def overconfident(n=600, seed=1):
    """A model that always says 90% but is right only 60% of the time."""
    rng = np.random.default_rng(seed)
    return np.full(n, 0.9), (rng.random(n) < 0.6).astype(float)


def test_platt_pulls_overconfidence_down_to_the_real_rate():
    conf, corr = overconfident()
    a, b = platt_fit(conf, corr)
    assert abs(platt_apply(np.array([0.9]), a, b)[0] - corr.mean()) < 0.01


def test_cross_fitting_reduces_calibration_error():
    conf, corr = overconfident()
    assert ece(cross_fit(conf, corr), corr) < ece(conf, corr) / 4


def test_well_calibrated_scores_are_left_roughly_alone():
    rng = np.random.default_rng(2)
    conf = rng.uniform(0.3, 0.95, 2000)
    corr = (rng.random(2000) < conf).astype(float)
    a, b = platt_fit(conf, corr)
    assert abs(a - 1) < 0.25 and abs(b) < 0.25


def test_fit_does_not_blow_up_when_confidence_carries_no_signal():
    # Plain Newton steps overshoot on data like this; the step-halving keeps the fit stable.
    rng = np.random.default_rng(0)
    conf = rng.integers(30, 101, 60) / 100
    corr = (rng.random(60) < 0.17).astype(float)
    a, b = platt_fit(conf, corr)
    assert np.isfinite([a, b]).all()
    assert abs(platt_apply(conf, a, b).mean() - corr.mean()) < 0.05
