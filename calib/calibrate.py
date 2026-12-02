"""Repair overconfident scores with Platt scaling.

Idea: learn a simple S-shaped mapping from "what the model said" to "how
often it was actually right". If the model says 90% but is right 60% of
the time at that level, the mapping learns to turn 0.9 into about 0.6.

    calibrated = sigmoid(a * logit(confidence) + b)

Only two numbers, a and b, are learned. They must be learned on different
questions from the ones they are used on, or the result flatters itself.
cross_fit does that: it splits the data into folds, learns on four and
applies to the fifth, in turn.
"""
import numpy as np


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-3, 1 - 1e-3)
    return np.log(p / (1 - p))


def _sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -35, 35)))


def _log_loss(w, x, y, ridge):
    p = np.clip(_sigmoid(x @ w), 1e-12, 1 - 1e-12)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)) + ridge * (w @ w) / (2 * len(y))


def platt_fit(confidence, correct, ridge: float = 1e-3, steps: int = 100) -> tuple[float, float]:
    """Learn a and b by minimising log loss with Newton's method.

    Each Newton step jumps towards the bottom of the loss curve. A full jump can
    overshoot, so if it makes the loss worse we halve it until it helps.
    """
    x = np.column_stack([_logit(confidence), np.ones(len(confidence))])
    y = np.asarray(correct, dtype=float)
    w = np.array([1.0, 0.0])  # start from "leave the confidence unchanged"
    loss = _log_loss(w, x, y, ridge)
    for _ in range(steps):
        p = _sigmoid(x @ w)
        gradient = x.T @ (p - y) + ridge * w
        hessian = (x.T * (p * (1 - p))) @ x + ridge * np.eye(2)
        step = np.linalg.solve(hessian, gradient)
        size = 1.0
        while size > 1e-6:
            candidate = w - size * step
            new_loss = _log_loss(candidate, x, y, ridge)
            if new_loss <= loss:
                break
            size /= 2
        if size <= 1e-6 or loss - new_loss < 1e-12:
            break
        w, loss = candidate, new_loss
    return float(w[0]), float(w[1])


def platt_apply(confidence, a: float, b: float) -> np.ndarray:
    return _sigmoid(a * _logit(confidence) + b)


def cross_fit(confidence, correct, folds: int = 5, seed: int = 0) -> np.ndarray:
    """Calibrated confidence for every answer, each one from a mapping that never saw that answer."""
    conf, corr = np.asarray(confidence, dtype=float), np.asarray(correct, dtype=float)
    order = np.random.default_rng(seed).permutation(len(conf))
    out = np.empty(len(conf))
    for fold in np.array_split(order, folds):
        train = np.setdiff1d(order, fold)
        a, b = platt_fit(conf[train], corr[train])
        out[fold] = platt_apply(conf[fold], a, b)
    return out
