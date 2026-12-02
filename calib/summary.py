"""One table that compares every way of producing confidence."""
import numpy as np
import pandas as pd

from calib import metrics
from calib.calibrate import cross_fit


def confidence_sets(rows: list[dict]) -> dict:
    """{method: (confidence, correct)} for verbalised, sampled, and verbalised after Platt scaling."""
    sets = {}
    for method in ("verbalised", "sampled"):
        usable = [r for r in rows if r["method"] == method and r["confidence"] is not None]
        if usable:
            sets[method] = (np.array([r["confidence"] for r in usable]),
                            np.array([r["correct"] for r in usable]))
    if "verbalised" in sets and len(sets["verbalised"][0]) >= 20:
        conf, corr = sets["verbalised"]
        sets["recalibrated"] = (cross_fit(conf, corr), corr)
    return sets


def table(sets: dict) -> pd.DataFrame:
    rows = []
    for method, (conf, corr) in sets.items():
        # Platt scaling never changes which answers rank above which (its slope is positive), so
        # ranking measures for the recalibrated row come from the original verbalised order.
        # Using the cross-fitted scores would mix five slightly different mappings and scramble
        # the order between folds, which says nothing about the model.
        rank_conf = sets["verbalised"][0] if method == "recalibrated" else conf
        rows.append({
            "Method": method,
            "Answers": len(corr),
            "Accuracy": corr.mean(),
            "Mean confidence": conf.mean(),
            "Over-confidence": conf.mean() - corr.mean(),
            "ECE (lower is better)": metrics.ece(conf, corr),
            "Brier (lower is better)": metrics.brier(conf, corr),
            "AUROC (higher is better)": metrics.auroc(rank_conf, corr),
            "Accuracy if 20% deferred": metrics.accuracy_at_coverage(rank_conf, corr, 0.8),
        })
    return pd.DataFrame(rows)


def markdown(df: pd.DataFrame, model: str) -> str:
    pct = {"Accuracy", "Mean confidence", "Accuracy if 20% deferred"}
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    body = ""
    for _, r in df.iterrows():
        cells = []
        for c in df.columns:
            v = r[c]
            if c in pct:
                cells.append(f"{v:.1%}")
            elif c == "Over-confidence":
                cells.append(f"{v:+.1%}")
            elif isinstance(v, float):
                cells.append(f"{v:.3f}")
            else:
                cells.append(str(v))
        body += "| " + " | ".join(cells) + " |\n"
    return (f"Model: `{model}`. Dataset: ARC-Challenge test set. "
            "Recalibrated = verbalised confidence after 5-fold cross-fitted Platt scaling.\n\n" + head + body)
