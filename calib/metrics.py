"""How trustworthy is a confidence score? Four measures.

confidence: the model's stated or measured probability of being right (0 to 1).
correct:    1 if it was right, 0 if wrong.
"""
import numpy as np


def _arrays(confidence, correct):
    return np.asarray(confidence, dtype=float), np.asarray(correct, dtype=float)


def reliability_bins(confidence, correct, n_bins: int = 10) -> list[dict]:
    """Group answers by confidence (0-10%, 10-20%, ...) and compare confidence with accuracy in each group."""
    conf, corr = _arrays(confidence, correct)
    which = np.minimum((conf * n_bins).astype(int), n_bins - 1)  # a confidence of exactly 1.0 joins the top bin
    bins = []
    for b in range(n_bins):
        inside = which == b
        if inside.any():
            bins.append({"low": b / n_bins, "high": (b + 1) / n_bins, "count": int(inside.sum()),
                         "mean_confidence": float(conf[inside].mean()),
                         "accuracy": float(corr[inside].mean())})
    return bins


def ece(confidence, correct, n_bins: int = 10) -> float:
    """Expected Calibration Error: the average gap between confidence and accuracy, weighted by group size. 0 is perfect."""
    n = len(confidence)
    return float(sum(b["count"] / n * abs(b["accuracy"] - b["mean_confidence"])
                     for b in reliability_bins(confidence, correct, n_bins)))


def brier(confidence, correct) -> float:
    """Mean squared distance between confidence and the truth (1 or 0). 0 is perfect."""
    conf, corr = _arrays(confidence, correct)
    return float(np.mean((conf - corr) ** 2))


def auroc(confidence, correct) -> float:
    """Chance that a random right answer has higher confidence than a random wrong one.

    0.5 means confidence cannot tell right from wrong; 1.0 means it separates them perfectly.
    """
    conf, corr = _arrays(confidence, correct)
    right, wrong = conf[corr == 1], conf[corr == 0]
    if len(right) == 0 or len(wrong) == 0:
        return float("nan")
    higher = (right[:, None] > wrong[None, :]).sum()
    ties = (right[:, None] == wrong[None, :]).sum()
    return float((higher + 0.5 * ties) / (len(right) * len(wrong)))


def selective_curve(confidence, correct, steps: int = 20) -> list[tuple[float, float]]:
    """Keep only the most confident answers and pass the rest to a human.

    Returns (coverage, accuracy) pairs: coverage 0.8 means the model answers
    its most confident 80% and defers the other 20%.
    """
    conf, corr = _arrays(confidence, correct)
    order = np.argsort(-conf, kind="stable")
    ranked = corr[order]
    points = []
    for i in range(1, steps + 1):
        coverage = i / steps
        kept = max(1, round(coverage * len(ranked)))
        points.append((coverage, float(ranked[:kept].mean())))
    return points


def accuracy_at_coverage(confidence, correct, coverage: float) -> float:
    conf, corr = _arrays(confidence, correct)
    kept = max(1, round(coverage * len(conf)))
    return float(corr[np.argsort(-conf, kind="stable")][:kept].mean())
