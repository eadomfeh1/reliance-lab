"""Ask a model each question and save its answers and confidence, one line per answer.

Used by both run_experiment.py (terminal) and the app's Measure tab.
Saving line by line means a stopped run carries on where it stopped.
"""
import json
from pathlib import Path

from calib import elicit


def results_path(model_name: str) -> Path:
    return Path("results") / f"{model_name.replace(':', '-').replace('/', '-')}.jsonl"


def done_keys(path: Path) -> set:
    if not path.exists():
        return set()
    with path.open() as f:
        return {(row["method"], row["id"]) for row in map(json.loads, f)}


def run(client, questions: list[dict], path: Path, k: int = 5, on_progress=None) -> None:
    path.parent.mkdir(exist_ok=True)
    finished = done_keys(path)
    with path.open("a") as f:
        for i, q in enumerate(questions, 1):
            for method in ("verbalised", "sampled"):
                if (method, q["id"]) in finished:
                    continue
                result = elicit.verbalised(client, q) if method == "verbalised" else elicit.sampled(client, q, k=k)
                row = {"id": q["id"], "method": method, "question": q["question"], "options": q["options"],
                       "answer": q["answer"], "correct": int(result["pred"] == q["answer"]), **result}
                f.write(json.dumps(row) + "\n")
                f.flush()
            if on_progress:
                on_progress(i, len(questions))


def load_rows(path: Path) -> list[dict]:
    with Path(path).open() as f:
        return [json.loads(line) for line in f]
