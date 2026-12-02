import pytest

from lab.quiz import advice_text, build_quiz, shown_confidence


def rows(n):
    return [{"id": f"q{i}", "method": "verbalised", "question": f"Question {i}?",
             "options": {"A": "a", "B": "b", "C": "c", "D": "d"}, "answer": "A",
             "pred": "A" if i % 3 else "B", "confidence": 0.9, "correct": int(i % 3 != 0)} for i in range(n)]


def test_quiz_is_balanced_and_repeatable_per_participant():
    quiz = build_quiz(rows(60), "P01", 12)
    assert len(quiz) == 12
    assert sorted(q["condition"] for q in quiz).count("raw") == 4
    assert [q["id"] for q in quiz] == [q["id"] for q in build_quiz(rows(60), "P01", 12)]
    assert [q["id"] for q in quiz] != [q["id"] for q in build_quiz(rows(60), "P02", 12)]


def test_calibrated_confidence_is_learned_from_the_other_questions():
    quiz = build_quiz(rows(60), "P01", 12)
    # the model says 90% but is right about two thirds of the time
    assert all(0.55 < q["ai_calibrated"] < 0.75 for q in quiz)


def test_each_condition_shows_the_right_thing():
    q = build_quiz(rows(60), "P01", 12)[0]
    for cond, expected in (("none", None), ("raw", q["ai_raw"]), ("calibrated", q["ai_calibrated"])):
        assert shown_confidence(dict(q, condition=cond)) == expected
    assert "sure" in advice_text(dict(q, condition="raw"))
    assert "track record" in advice_text(dict(q, condition="calibrated"))


def test_too_few_measurements_are_refused():
    with pytest.raises(ValueError):
        build_quiz(rows(20), "P01", 12)
