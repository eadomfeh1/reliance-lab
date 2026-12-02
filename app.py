"""Reliance Lab: measure whether an AI's confidence can be trusted, then measure whether people trust it well.

Run with:  streamlit run app.py
"""
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from calib.models import FakeClient, ModelUnavailable, OllamaClient
from calib.plots import reliability_diagram, selective_plot
from calib.runner import load_rows, results_path, run
from calib.summary import confidence_sets, table
from lab import quiz as quizlib
from lab import sessions
from lab.reliance import summarise

st.set_page_config(page_title="Reliance Lab", layout="wide")
st.title("Reliance Lab")
st.caption("Does an AI know when it is wrong, and do people know when to trust it? "
           "Measure the AI's confidence, team up with it on a quiz, then see whether reliance was appropriate.")

measure_tab, team_tab, results_tab = st.tabs(["1. Measure the AI", "2. Team up with the AI", "3. Reliance results"])


def result_files() -> list[Path]:
    return sorted(Path("results").glob("*.jsonl"))


def pct(v) -> str:
    return "n/a" if v is None or v != v else f"{v:.0%}"  # v != v is true only for NaN


@st.cache_data(show_spinner="Downloading ARC-Challenge questions...")
def questions(n: int):
    from calib.data import load_arc
    return load_arc(n)


# ---------------- 1. Measure ----------------
with measure_tab:
    st.write("A local model answers multiple-choice science questions. Its confidence is measured two ways, "
             "then repaired with Platt scaling. Results are saved as they come in, so you can stop and resume.")
    c1, c2, c3 = st.columns([2, 2, 1])
    model = c1.text_input("Model (Ollama)", "llama3.2:3b")
    n = c2.slider("Questions", 20, 300, 100, step=10)
    fake = c3.checkbox("Pretend model", help="Random answers, for testing the app only. Its numbers mean nothing.")
    if st.button("Run measurement", type="primary"):
        client, name = (FakeClient(), "fake") if fake else (OllamaClient(model), model)
        bar = st.progress(0.0, text="Starting...")
        start = time.time()
        try:
            run(client, questions(n), results_path(name),
                on_progress=lambda i, total: bar.progress(i / total, text=f"{i}/{total} questions, "
                                                          f"{time.time() - start:.0f} s"))
            st.success("Measurement finished.")
        except ModelUnavailable as err:
            st.error(str(err))
        except Exception as err:
            st.error(f"Stopped: {err}")

    files = result_files()
    if not files:
        st.info("No measurements yet. Run one above, or from the terminal with run_experiment.py.")
    else:
        chosen = st.selectbox("Results to view", files, format_func=lambda p: p.stem)
        if chosen.stem.startswith("fake"):
            st.warning("These results come from the pretend model. They test the app; they say nothing about AI.")
        sets = confidence_sets(load_rows(chosen))
        df = table(sets)
        st.dataframe(df.style.format({
            "Accuracy": "{:.1%}", "Mean confidence": "{:.1%}", "Over-confidence": "{:+.1%}",
            "ECE (lower is better)": "{:.3f}", "Brier (lower is better)": "{:.3f}",
            "AUROC (higher is better)": "{:.3f}", "Accuracy if 20% deferred": "{:.1%}"}),
            hide_index=True, width="stretch")
        st.caption("Recalibrated = the verbalised confidence after Platt scaling, learned on four fifths of the "
                   "answers and applied to the remaining fifth, in turn. Platt scaling keeps the order of the "
                   "answers, so its AUROC and deferral accuracy equal the verbalised row's.")
        left, right = st.columns([3, 2])
        left.pyplot(reliability_diagram(sets, chosen.stem))
        right.pyplot(selective_plot(sets, chosen.stem))

# ---------------- 2. Team up ----------------
with team_tab:
    S = st.session_state
    real = [p for p in result_files() if not p.stem.startswith("fake")]
    if "quiz" not in S:
        st.write("Answer each question yourself first. Then you will see the AI's advice and can keep or change "
                 "your answer. The AI's confidence is shown in different ways on different questions. "
                 "You see which answers were right at the end.")
        st.caption("For practice and piloting with colleagues. Collecting data from people for research needs "
                   "their informed consent and ethics approval.")
        files = real or result_files()
        if not files:
            st.info("Measure the AI first (tab 1). The quiz uses its recorded answers.")
        else:
            c1, c2, c3 = st.columns([2, 2, 1])
            source = c1.selectbox("AI adviser", files, format_func=lambda p: p.stem)
            participant = c2.text_input("Your name or participant code", "P01")
            size = c3.selectbox("Questions", [9, 12, 15], index=1)
            if source.stem.startswith("fake"):
                st.warning("This adviser is the pretend model. Use it only to try the quiz.")
            if st.button("Start the quiz", type="primary"):
                try:
                    S.quiz = quizlib.build_quiz(load_rows(source), participant, size)
                    S.update(i=0, stage="initial", trials=[], participant=participant, t0=time.time())
                    st.rerun()
                except ValueError as err:
                    st.error(str(err))
    elif S.i < len(S.quiz):
        item = S.quiz[S.i]
        letters = list(item["options"])
        label = lambda l: f"{l}. {item['options'][l]}"
        st.progress(S.i / len(S.quiz), text=f"Question {S.i + 1} of {len(S.quiz)}")
        st.markdown(f"#### {item['question']}")
        if S.stage == "initial":
            with st.form(f"first-{S.i}"):
                first = st.radio("Your answer", letters, index=None, format_func=label)
                sure = st.slider("How sure are you?", 0, 100, 50, step=10, format="%d%%")
                if st.form_submit_button("Lock in my answer", type="primary"):
                    if first is None:
                        st.error("Choose an answer first.")
                    else:
                        S.update(first=first, sure=sure, stage="advice")
                        st.rerun()
        else:
            st.markdown(f"Your first answer: **{label(S.first)}** ({S.sure}% sure)")
            st.info(quizlib.advice_text(item))
            with st.form(f"final-{S.i}"):
                final = st.radio("Your final answer", letters, index=letters.index(S.first), format_func=label)
                if st.form_submit_button("Confirm final answer", type="primary"):
                    S.trials.append({
                        "participant": S.participant, "timestamp": datetime.now().isoformat(timespec="seconds"),
                        "question_id": item["id"], "condition": item["condition"], "answer": item["answer"],
                        "initial": S.first, "initial_confidence": S.sure, "ai": item["ai"],
                        "ai_confidence_shown": quizlib.shown_confidence(item), "final": final,
                        "seconds": round(time.time() - S.t0, 1)})
                    S.update(i=S.i + 1, stage="initial", t0=time.time())
                    if S.i == len(S.quiz):
                        sessions.save(S.trials)
                    st.rerun()
    else:
        mine = summarise(S.trials)
        st.success("Quiz complete. Your answers were saved to results/sessions.csv.")
        c = st.columns(4)
        c[0].metric("You, before advice", pct(mine["human_alone"]))
        c[1].metric("The AI alone", pct(mine["ai_alone"]))
        c[2].metric("You, after advice", pct(mine["team"]))
        c[3].metric("Times you switched to the AI", f"{sum(t['final'] == t['ai'] != t['initial'] for t in S.trials)}")
        review = pd.DataFrame([{
            "Question": q["question"][:90], "Shown": quizlib.CONDITION_NAMES[q["condition"]],
            "Right answer": q["answer"], "You first": t["initial"], "AI": t["ai"], "You finally": t["final"],
            "Final correct": "yes" if t["final"] == q["answer"] else "no"} for q, t in zip(S.quiz, S.trials)])
        st.dataframe(review, hide_index=True, width="stretch")
        if st.button("Start again"):
            for key in ("quiz", "i", "stage", "trials"):
                S.pop(key, None)
            st.rerun()

# ---------------- 3. Results ----------------
with results_tab:
    raw = sessions.load()
    if not raw:
        st.info("No quiz sessions yet. Complete the quiz in tab 2 to see results here.")
    else:
        people = sorted({r["participant"] for r in raw})
        st.write(f"**{len(raw)} answers from {len(people)} people.** With few people, treat these as a pilot: "
                 "differences between conditions may be chance.")
        overall = summarise(raw)
        c = st.columns(4)
        c[0].metric("People alone", pct(overall["human_alone"]))
        c[1].metric("AI alone", pct(overall["ai_alone"]))
        c[2].metric("People + AI", pct(overall["team"]))
        c[3].metric("Disagreements", overall["disagreements"])
        by = []
        for cond in quizlib.CONDITIONS:
            s = summarise([r for r in raw if r["condition"] == cond])
            if s["trials"]:
                by.append({"Condition": quizlib.CONDITION_NAMES[cond], **s})
        df = pd.DataFrame(by)
        fig = go.Figure()
        for key, name, colour in (("rair", "RAIR: switched when the AI was right", "#1f6f8b"),
                                  ("rsr", "RSR: held firm when the AI was wrong", "#3c8d40"),
                                  ("over_reliance", "Over-reliance: followed a wrong AI", "#c0620c")):
            fig.add_bar(x=df["Condition"], y=df[key], name=name, marker_color=colour,
                        text=[pct(v) for v in df[key]], textposition="outside")
        fig.update_layout(barmode="group", yaxis={"range": [0, 1.15], "tickformat": ".0%"}, height=420,
                          legend={"orientation": "h", "y": -0.15}, margin={"t": 20})
        st.plotly_chart(fig, width="stretch")
        st.caption("RAIR and RSR should both be high: appropriate reliance means switching when the AI is right "
                   "and holding firm when it is wrong. Empty bars mean no such cases occurred yet.")
        show = df.rename(columns={"trials": "Answers", "human_alone": "People alone", "ai_alone": "AI alone",
                                  "team": "People + AI", "disagreements": "Disagreements",
                                  "switched": "Switched when disagreeing", "rair": "RAIR", "rsr": "RSR",
                                  "over_reliance": "Over-reliance"})
        for col in ["People alone", "AI alone", "People + AI", "Switched when disagreeing", "RAIR", "RSR",
                    "Over-reliance"]:
            show[col] = show[col].map(pct)
        st.dataframe(show, hide_index=True, width="stretch")
