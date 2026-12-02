from calib.data import to_question
from calib.elicit import parse_answer, parse_confidence, sampled


def test_clean_json_reply():
    assert parse_answer('{"answer": "B", "confidence": 85}', "ABCD") == "B"
    assert parse_confidence('{"answer": "B", "confidence": 85}') == 0.85


def test_confidence_given_as_a_probability_or_text():
    assert parse_confidence('{"answer": "C", "confidence": 0.6}') == 0.6
    assert parse_confidence('{"answer": "C", "confidence": "70%"}') == 0.7


def test_messy_replies_are_still_read():
    assert parse_answer('Sure! answer: "D", confidence: 40', "ABCD") == "D"
    assert parse_confidence('Sure! answer: "D", confidence: 40') == 0.4


def test_impossible_or_missing_answers_give_none():
    assert parse_answer('{"answer": "E"}', "ABCD") is None
    assert parse_answer("I am not sure.", "ABCD") is None
    assert parse_confidence('{"answer": "A"}') is None


def test_sampled_confidence_is_the_share_that_agrees():
    replies = iter(['{"answer": "A"}', '{"answer": "A"}', '{"answer": "B"}', '{"answer": "A"}', "oops"])

    class Scripted:
        def chat(self, messages, temperature=0.0):
            return next(replies)

    q = {"question": "?", "options": {"A": "x", "B": "y", "C": "z", "D": "w"}, "answer": "A"}
    result = sampled(Scripted(), q, k=5)
    assert result["pred"] == "A"
    assert result["confidence"] == 0.6


def test_numbered_arc_rows_are_relettered():
    row = {"id": "q1", "question": "?", "answerKey": "3",
           "choices": {"label": ["1", "2", "3", "4"], "text": ["a", "b", "c", "d"]}}
    assert to_question(row)["answer"] == "C"
