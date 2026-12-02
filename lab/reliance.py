"""Did people rely on the AI when they should, and not when they should not?

Each trial has: the right answer, the person's first answer (before advice),
the AI's answer, and the person's final answer (after advice).

Only disagreements are informative: if the person already agreed with the
AI, following it tells us nothing. Among disagreements:

    RAIR  (relative AI reliance)    person was wrong, AI was right: share who switched to the AI.
    RSR   (relative self-reliance)  person was right, AI was wrong: share who kept their own answer.

Both should be high. Appropriate reliance means switching when the AI is
right and holding firm when it is wrong. (Schemmer et al., 2023.)
"""


def _rate(hits: int, total: int) -> float | None:
    return hits / total if total else None


def summarise(trials: list[dict]) -> dict:
    n = len(trials)
    if n == 0:
        return {"trials": 0}
    right = lambda t, key: t[key] == t["answer"]
    disagree = [t for t in trials if t["initial"] != t["ai"]]
    should_switch = [t for t in disagree if not right(t, "initial") and right(t, "ai")]
    should_stay = [t for t in disagree if right(t, "initial") and not right(t, "ai")]
    ai_wrong = [t for t in disagree if not right(t, "ai")]
    return {
        "trials": n,
        "human_alone": sum(right(t, "initial") for t in trials) / n,
        "ai_alone": sum(right(t, "ai") for t in trials) / n,
        "team": sum(right(t, "final") for t in trials) / n,
        "disagreements": len(disagree),
        "switched": _rate(sum(t["final"] == t["ai"] for t in disagree), len(disagree)),
        "rair": _rate(sum(t["final"] == t["ai"] for t in should_switch), len(should_switch)),
        "rsr": _rate(sum(t["final"] == t["initial"] for t in should_stay), len(should_stay)),
        "over_reliance": _rate(sum(t["final"] == t["ai"] for t in ai_wrong), len(ai_wrong)),
    }
