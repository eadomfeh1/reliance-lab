# Reliance Lab

**Does an AI know when it is wrong, and do people know when to trust it?**

Reliance Lab is a small, complete human-AI experiment in one app. It measures whether a language model's confidence can be trusted, repairs that confidence, and then tests how people rely on the model when its confidence is shown in different ways.

It runs on a laptop with a free local model through [Ollama](https://ollama.com). No API key, no cost, and no data leaves the machine.

## The three steps

```mermaid
flowchart LR
    subgraph M[1. Measure the AI]
        Q[ARC-Challenge<br/>science questions] --> L[Local LLM]
        L --> V[Verbalised confidence]
        L --> S[Sampled confidence]
        V --> P[Platt scaling<br/>cross-fitted]
    end
    subgraph T[2. Team up]
        H1[Person answers] --> A[AI advice shown one of 3 ways]
        A --> H2[Person keeps or changes answer]
    end
    subgraph R[3. Results]
        RR[RAIR, RSR,<br/>over-reliance<br/>by condition]
    end
    P --> A
    V --> A
    H2 --> RR
```

**1. Measure the AI.** The model answers multiple-choice science questions from [ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc). Its confidence is measured two ways:

| Method | How | Calls per question |
|---|---|---|
| Verbalised | The model states the probability that its answer is right | 1 |
| Sampled | The question is asked 5 times with some randomness; confidence is the share of answers that agree | 5 |
| Recalibrated | Verbalised confidence passed through **Platt scaling**, a two-parameter mapping learned from the model's track record, fitted on 4/5 of the answers and applied to the other 1/5 in turn | 0 extra |

Each is judged with Expected Calibration Error (ECE), Brier score, AUROC, and the accuracy left after deferring the least confident 20% of questions to a human.

**2. Team up with the AI.** A person answers a short quiz in two stages: first alone (with their own confidence), then after seeing the AI's advice, when they may keep or change their answer. Each question shows the advice under one of three conditions, balanced within each person:

| Condition | What the person sees |
|---|---|
| Answer only | The AI's suggested answer |
| Answer + AI's own confidence | "The AI says it is 90% sure." |
| Answer + recalibrated confidence | "From its track record, answers like this are right about 64% of the time." |

The recalibration shown in the quiz is learned only from questions **not** in that person's quiz.

**3. Reliance results.** Only disagreements between the person's first answer and the AI tell us about reliance. Among them:

| Measure | Meaning | Best |
|---|---|---|
| **RAIR** (relative AI reliance) | Person was wrong, AI was right: share who switched to the AI | High |
| **RSR** (relative self-reliance) | Person was right, AI was wrong: share who kept their answer | High |
| Over-reliance | AI was wrong: share who switched to it anyway | Low |

RAIR and RSR follow Schemmer et al., *Appropriate Reliance on AI Advice: Conceptualization and the Effect of Explanations* (IUI 2023).

## Results

`llama3.2:3b` on 300 ARC-Challenge test questions, run locally through Ollama.

Model: `llama3.2-3b`. Dataset: ARC-Challenge test set. Recalibrated = verbalised confidence after 5-fold cross-fitted Platt scaling.

| Method | Answers | Accuracy | Mean confidence | Over-confidence | ECE (lower is better) | Brier (lower is better) | AUROC (higher is better) | Accuracy if 20% deferred |
|---|---|---|---|---|---|---|---|---|
| verbalised | 300 | 75.3% | 89.4% | +14.0% | 0.154 | 0.211 | 0.568 | 77.9% |
| sampled | 300 | 72.0% | 90.9% | +18.9% | 0.189 | 0.197 | 0.739 | 80.4% |
| recalibrated | 300 | 75.3% | 75.4% | +0.0% | 0.016 | 0.186 | 0.568 | 77.9% |

![Reliability diagrams for the three kinds of confidence](results/llama3.2-3b-reliability.png)

![Accuracy as the least confident questions are deferred to a human](results/llama3.2-3b-selective.png)

### Findings

**1. The model's words say little about when it is right.** It almost always states 80%, 90% or 100% confidence, and is right 69%, 76% and 80% of the time at those levels. Its mean stated confidence is 89.4% against 75.3% accuracy, and its AUROC is 0.568, barely above chance (0.5).

**2. Its behaviour says much more.** When all five sampled answers agreed (220 of 300 questions), it was right 85% of the time; when they disagreed, at most 44%. Agreement reaches an AUROC of 0.739. In a bootstrap over questions (2,000 resamples), the AUROC gain of sampled over verbalised confidence has a 95% interval of 0.08 to 0.26, so the advantage is not chance. Deferring the least consistent 20% of questions raises accuracy from 72.0% to 80.4%.

**3. Recalibration fixes the average, not the information.** Platt scaling cuts ECE from 0.154 to 0.016 and brings mean confidence (75.4%) into line with accuracy (75.3%). But the learned slope is close to zero (0.08), so nearly every answer is mapped to about 75%. The repaired numbers are honest but cannot tell right answers from wrong ones; only a better signal, such as answer consistency, can do that.

**4. Implication for human-AI teams.** Showing people this model's own confidence invites over-reliance, and showing calibrated confidence makes every answer look the same. The quiz in tab 2 tests how people actually respond to each.

Odd case: in 3 answers the model stated a confidence of 0 while still choosing an answer (2 of the 3 were right). They are kept in the data as recorded.

## Run it

```bash
ollama pull llama3.2:3b            # a free local model, about 2 GB

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -q                          # 25 tests, no model needed
streamlit run app.py
```

In the app, run a measurement of at least 50 questions in tab 1 (the quiz needs at least 32 measured answers), then take the quiz in tab 2.

From the terminal, the same measurement and the README figures:

```bash
python run_experiment.py --model llama3.2:3b --n 150
python analyze.py results/llama3.2-3b.jsonl
```

## Project layout

| File | Role |
|---|---|
| `app.py` | The Streamlit interface: Measure, Team up, Results |
| `calib/elicit.py` | The two ways of measuring confidence, and reading the model's replies |
| `calib/calibrate.py` | Platt scaling (Newton's method with step-halving) and cross-fitting |
| `calib/metrics.py` | ECE, Brier score, AUROC, defer-to-human curve |
| `calib/runner.py` | Asks the questions and saves each answer as it arrives |
| `lab/quiz.py` | Builds a balanced quiz per person and words the advice for each condition |
| `lab/reliance.py` | RAIR, RSR and over-reliance |
| `lab/sessions.py` | Saves quiz answers to `results/sessions.csv` |
| `tests/` | 25 tests: metrics against hand-worked examples, calibration, quiz design, reliance measures, reply parsing |

## Ethics

Quiz answers are data about people. `results/sessions.csv` is excluded from git by `.gitignore`. Using the quiz for research requires informed consent and approval from an ethics board.

## Limits

- One small model and a modest number of questions show the pattern; they do not rank models.
- With only a few participants, differences between conditions may be chance. The app says so.
- Sampled confidence can only take 5 values with 5 tries, so its reliability diagram is coarse.
