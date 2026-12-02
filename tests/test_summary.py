import numpy as np

from calib.summary import table


def test_recalibration_keeps_the_ranking_measures_of_the_original_scores():
    rng = np.random.default_rng(0)
    conf = rng.choice([0.8, 0.9, 1.0], 60)
    corr = (rng.random(60) < 0.8).astype(float)
    shuffled = rng.permutation(conf)  # stands in for cross-fitted scores in a different order
    df = table({"verbalised": (conf, corr), "recalibrated": (shuffled, corr)}).set_index("Method")
    assert df.loc["recalibrated", "AUROC (higher is better)"] == df.loc["verbalised", "AUROC (higher is better)"]
    assert df.loc["recalibrated", "Accuracy if 20% deferred"] == df.loc["verbalised", "Accuracy if 20% deferred"]
