Model: `llama3.2-3b`. Dataset: ARC-Challenge test set. Recalibrated = verbalised confidence after 5-fold cross-fitted Platt scaling.

| Method | Answers | Accuracy | Mean confidence | Over-confidence | ECE (lower is better) | Brier (lower is better) | AUROC (higher is better) | Accuracy if 20% deferred |
|---|---|---|---|---|---|---|---|---|
| verbalised | 300 | 75.3% | 89.4% | +14.0% | 0.154 | 0.211 | 0.568 | 77.9% |
| sampled | 300 | 72.0% | 90.9% | +18.9% | 0.189 | 0.197 | 0.739 | 80.4% |
| recalibrated | 300 | 75.3% | 75.4% | +0.0% | 0.016 | 0.186 | 0.568 | 77.9% |
