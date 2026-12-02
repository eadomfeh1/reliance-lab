"""Build a quiz from a model's recorded answers, and decide how its confidence is shown.

Each question is shown under one of three conditions:

    none        the AI's answer only
    raw         the AI's answer and the confidence it stated
    calibrated  the AI's answer and its recalibrated confidence (from its track record)

The recalibration is learned only from questions NOT in the quiz.
"""
import hashlib
import random

import numpy as np

from calib.calibrate import platt_apply, platt_fit

CONDITIONS = ["none", "raw", "calibrated"]
CONDITION_NAMES = {"none": "Answer only", "raw": "Answer + AI's own confidence",
                   "calibrated": "Answer + recalibrated confidence"}


def _seed(participant: str) -> int:
    return int(hashlib.sha256(participant.encode()).hexdigest()[:8], 16)


def build_quiz(rows: list[dict], participant: str, n: int = 12) -> list[dict]:
    pool = [r for r in rows if r["method"] == "verbalised" and r.get("question")
            and r["pred"] is not None and r["confidence"] is not None]
    if len(pool) < n + 20:
        raise ValueError(f"Need at least {n + 20} measured answers to build a {n}-question quiz "
                         f"with a fair recalibration. Measure more questions first ({len(pool)} so far).")
    rng = random.Random(_seed(participant))
    chosen = rng.sample(pool, n)
    held_out = [r for r in pool if r not in chosen]
    a, b = platt_fit([r["confidence"] for r in held_out], [r["correct"] for r in held_out])
    conditions = (CONDITIONS * (n // 3 + 1))[:n]
    rng.shuffle(conditions)
    quiz = []
    for row, condition in zip(chosen, conditions):
        quiz.append({
            "id": row["id"], "question": row["question"], "options": row["options"], "answer": row["answer"],
            "ai": row["pred"], "condition": condition,
            "ai_raw": float(row["confidence"]),
            "ai_calibrated": float(platt_apply(np.array([row["confidence"]]), a, b)[0]),
        })
    return quiz


def shown_confidence(item: dict) -> float | None:
    return {"none": None, "raw": item["ai_raw"], "calibrated": item["ai_calibrated"]}[item["condition"]]


def advice_text(item: dict) -> str:
    letter = item["ai"]
    base = f"The AI suggests **{letter}. {item['options'][letter]}**"
    if item["condition"] == "raw":
        return base + f"\n\nThe AI says it is **{item['ai_raw']:.0%} sure**."
    if item["condition"] == "calibrated":
        return base + (f"\n\nFrom its track record, answers it gives like this are right "
                       f"**about {item['ai_calibrated']:.0%} of the time**.")
    return base
