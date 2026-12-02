"""Two ways of asking a model how sure it is.

1. Verbalised: ask the model to state its confidence as a number.
2. Sampled: ask the same question several times with some randomness,
   and measure how often the answers agree. A model that is unsure tends
   to change its answer.
"""
import json
import re
from collections import Counter

SYSTEM = "You are answering a multiple-choice science exam. Choose exactly one option."


def format_question(q: dict) -> str:
    lines = [q["question"], ""]
    lines += [f"{letter}. {text}" for letter, text in q["options"].items()]
    return "\n".join(lines)


def verbalised_messages(q: dict) -> list[dict]:
    letters = ", ".join(q["options"])
    instruction = (
        f'Reply with JSON only, in this form: {{"answer": "<one of {letters}>", "confidence": <0-100>}}. '
        "confidence is the probability, in percent, that your answer is correct."
    )
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": format_question(q) + "\n\n" + instruction}]


def answer_only_messages(q: dict) -> list[dict]:
    letters = ", ".join(q["options"])
    instruction = f'Reply with JSON only, in this form: {{"answer": "<one of {letters}>"}}.'
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": format_question(q) + "\n\n" + instruction}]


def _load(text: str) -> dict:
    try:
        data = json.loads(text)
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        return {}


def parse_answer(text: str, valid: str) -> str | None:
    """Pull the chosen letter out of the model's reply, or None if there is none."""
    value = str(_load(text).get("answer", "")).strip().upper()
    if value[:1] in valid and value[:1]:
        return value[:1]
    match = re.search(r'answer"?\s*[:=]\s*"?\(?([A-H])\b', text, flags=re.I)
    if match and match.group(1).upper() in valid:
        return match.group(1).upper()
    return None


def parse_confidence(text: str) -> float | None:
    """Pull out the confidence as a probability between 0 and 1, or None if there is none.

    Models sometimes answer 85 and sometimes 0.85. Values up to 1 are read as
    probabilities, larger values as percentages.
    """
    value = _load(text).get("confidence")
    if value is None:
        match = re.search(r'confidence"?\s*[:=]\s*"?(\d+(?:\.\d+)?)', text, flags=re.I)
        value = match.group(1) if match else None
    try:
        value = float(str(value).rstrip("%"))
    except (TypeError, ValueError):
        return None
    if value > 1:
        value /= 100
    return min(max(value, 0.0), 1.0)


def verbalised(client, q: dict) -> dict:
    text = client.chat(verbalised_messages(q), temperature=0.0)
    return {"pred": parse_answer(text, "".join(q["options"])),
            "confidence": parse_confidence(text), "raw": text}


def sampled(client, q: dict, k: int = 5, temperature: float = 0.8) -> dict:
    valid = "".join(q["options"])
    samples = [parse_answer(client.chat(answer_only_messages(q), temperature=temperature), valid)
               for _ in range(k)]
    answered = [s for s in samples if s]
    if not answered:
        return {"pred": None, "confidence": 0.0, "samples": samples}
    letter, count = Counter(answered).most_common(1)[0]
    return {"pred": letter, "confidence": count / k, "samples": samples}
