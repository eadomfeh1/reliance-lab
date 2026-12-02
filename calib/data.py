"""Load multiple-choice science questions from ARC-Challenge in one simple shape.

ARC-Challenge is a set of grade-school science questions that simple
methods get wrong. Multiple choice means every answer is either right or
wrong, so accuracy needs no judgement.
"""
LETTERS = "ABCDEFGH"


def to_question(row: dict) -> dict | None:
    """Re-letter the options A, B, C... by position. Some ARC rows use 1, 2, 3 instead."""
    labels, texts = row["choices"]["label"], row["choices"]["text"]
    if row["answerKey"] not in labels:
        return None
    return {
        "id": row["id"],
        "question": row["question"],
        "options": {LETTERS[i]: text for i, text in enumerate(texts)},
        "answer": LETTERS[labels.index(row["answerKey"])],
    }


def load_arc(n: int = 150, seed: int = 0) -> list[dict]:
    """A fixed random sample of n ARC-Challenge test questions (same seed, same questions)."""
    from datasets import load_dataset  # imported here so the tests do not need it

    rows = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test").shuffle(seed=seed)
    questions = []
    for row in rows:
        q = to_question(row)
        if q:
            questions.append(q)
        if len(questions) == n:
            break
    return questions
