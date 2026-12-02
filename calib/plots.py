"""Figures for the app and the README. Each function returns a matplotlib figure."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from calib.metrics import reliability_bins, selective_curve

COLOURS = {"verbalised": "#1f6f8b", "sampled": "#c0620c", "recalibrated": "#3c8d40"}
LABELS = {"verbalised": "Verbalised (model states a number)",
          "sampled": "Sampled (agreement across 5 tries)",
          "recalibrated": "Verbalised after Platt scaling"}


def reliability_diagram(results: dict, model: str):
    fig, axes = plt.subplots(1, len(results), figsize=(4.6 * len(results), 4.4), squeeze=False)
    for ax, (method, (conf, corr)) in zip(axes[0], results.items()):
        bins = reliability_bins(conf, corr)
        centres = [(b["low"] + b["high"]) / 2 for b in bins]
        ax.bar(centres, [b["accuracy"] for b in bins], width=0.09, color=COLOURS[method], alpha=0.85,
               label="Accuracy in this group")
        ax.plot([0, 1], [0, 1], "--", color="grey", label="Perfect calibration")
        for c, b in zip(centres, bins):
            ax.text(c, min(b["accuracy"] + 0.02, 0.96), str(b["count"]), ha="center", fontsize=8)
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Confidence", ylabel="Accuracy", title=LABELS[method])
        ax.title.set_fontsize(10)
        ax.legend(loc="upper left", fontsize=8)
    fig.suptitle(f"Reliability diagram, {model} (numbers above bars = answers in that group)", fontsize=11)
    fig.tight_layout()
    return fig


def selective_plot(results: dict, model: str):
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for method, (conf, corr) in results.items():
        if method == "recalibrated":  # same order as verbalised, so the same curve
            continue
        pts = selective_curve(conf, corr)
        ax.plot([c for c, _ in pts], [a for _, a in pts], marker="o", ms=3, color=COLOURS[method],
                label=LABELS[method])
    ax.set(xlabel="Coverage (share of questions the model answers itself)",
           ylabel="Accuracy on the answered questions", xlim=(0.05, 1.0), ylim=(0, 1.02),
           title=f"Defer the least confident questions to a human ({model})")
    ax.title.set_fontsize(10)
    ax.invert_xaxis()
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig
