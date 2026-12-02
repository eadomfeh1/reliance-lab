"""Write the results table and figures for the README.

Usage:
    python analyze.py results/llama3.2-3b.jsonl
"""
import sys
from pathlib import Path

from calib.plots import reliability_diagram, selective_plot
from calib.runner import load_rows
from calib.summary import confidence_sets, markdown, table


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    path = Path(sys.argv[1])
    model = path.stem
    sets = confidence_sets(load_rows(path))
    text = markdown(table(sets), model)
    (path.parent / f"{model}-summary.md").write_text(text)
    reliability_diagram(sets, model).savefig(path.parent / f"{model}-reliability.png", dpi=160)
    selective_plot(sets, model).savefig(path.parent / f"{model}-selective.png", dpi=160)
    print(text)
    print(f"Saved {model}-summary.md, {model}-reliability.png and {model}-selective.png in {path.parent}/")


if __name__ == "__main__":
    main()
