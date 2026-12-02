from lab.reliance import summarise


def t(answer, initial, ai, final, condition="raw"):
    return {"answer": answer, "initial": initial, "ai": ai, "final": final, "condition": condition}


def test_rair_and_rsr():
    trials = [
        t("A", "B", "A", "A"),  # person wrong, AI right, switched: good
        t("A", "B", "A", "B"),  # person wrong, AI right, stayed: under-reliance
        t("A", "A", "C", "A"),  # person right, AI wrong, stayed: good
        t("A", "A", "C", "C"),  # person right, AI wrong, switched: over-reliance
        t("A", "A", "A", "A"),  # agreement: tells us nothing about reliance
    ]
    s = summarise(trials)
    assert s["disagreements"] == 4
    assert s["rair"] == 0.5 and s["rsr"] == 0.5
    assert s["over_reliance"] == 0.5
    assert s["human_alone"] == 3 / 5 and s["ai_alone"] == 3 / 5 and s["team"] == 3 / 5


def test_missing_cases_give_none_not_zero():
    s = summarise([t("A", "A", "A", "A")])
    assert s["rair"] is None and s["rsr"] is None


def test_empty():
    assert summarise([]) == {"trials": 0}
