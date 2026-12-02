"""Save each person's quiz answers to results/sessions.csv (kept off GitHub by .gitignore)."""
import csv
from pathlib import Path

PATH = Path("results") / "sessions.csv"
FIELDS = ["participant", "timestamp", "question_id", "condition", "answer", "initial",
          "initial_confidence", "ai", "ai_confidence_shown", "final", "seconds"]


def save(trials: list[dict], path: Path = PATH) -> None:
    path.parent.mkdir(exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            writer.writeheader()
        for t in trials:
            writer.writerow({k: t.get(k) for k in FIELDS})


def load(path: Path = PATH) -> list[dict]:
    if not path.exists():
        return []
    with path.open() as f:
        return list(csv.DictReader(f))
