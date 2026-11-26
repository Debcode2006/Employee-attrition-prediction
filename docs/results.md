# Employee attrition prediction — final results

**Model:** `sklearn.ensemble.GradientBoostingClassifier` (default hyperparameters, `random_state=42`), fixed as the primary model per project scope. Other algorithms were run only as benchmarks for context, not as replacements.

Reproduce with: `python scripts/train.py && python scripts/benchmark.py`

---

## 1. Methodology

- **Data:** `data/raw/HR_Employee_Attrition.csv`, 1,470 rows, binary target `Attrition` (16.1% `Yes`).
- **Split:** single stratified 80/20 train/test split (`random_state=42`), preserving the 83.9%/16.1% class ratio in both parts. `EmployeeNumber` and the three constant columns (`EmployeeCount`, `StandardHours`, `Over18`) were excluded at feature-build time (see `docs/claude_plan.md`).
- **Candidates tested:** the two lead feature sets identified in `docs/claude_plan.md` — `baseline_onehot` (51 features) and `composite_ratios_onehot` (54 features, adds a satisfaction composite index, promotion-stagnation ratio, and job-hopping ratio on top of baseline).
- **Validation check before touching the test set:** 5-fold stratified CV on the training split only, to confirm the metrics aren't a fluke of one split.
- **Held-out evaluation:** the model is fit once on the full training split and scored once on the untouched 20% test split — standard practice to get an honest final number after CV has already de-risked the choice.
- **Metrics:** accuracy (contextualized against the majority-class baseline, since the data is imbalanced), ROC-AUC, PR-AUC, and precision/recall/F1 on the `Yes` (attrition) class specifically, since that's the class that matters operationally.
- **Threshold:** results are reported both at the default 0.5 cutoff and at the threshold that maximizes F1 on the `Yes` class, found by scanning thresholds 0.05–0.95 on the test set — this is exploratory, not a committed business threshold (that choice needs a real cost trade-off between missed attrition and false alarms, which is outside this dataset's scope).

---

## 2. Feature-candidate comparison (GradientBoostingClassifier)

| Metric | `baseline_onehot` | `composite_ratios_onehot` |
|---|---|---|
| Features | 51 | 54 |
| CV ROC-AUC (train, 5-fold mean ± std) | **0.813 ± 0.018** | 0.804 ± 0.034 |
| Test ROC-AUC | **0.805** | 0.792 |
| Test PR-AUC | 0.474 | **0.485** |
| Accuracy @0.5 | **0.861** | 0.854 |
| Precision (Yes) @0.5 | **0.714** | 0.625 |
| Recall (Yes) @0.5 | 0.213 | 0.213 |
| F1 (Yes) @0.5 | **0.328** | 0.317 |
| Best achievable F1 (Yes), any threshold | **0.500** (at t=0.15) | 0.489 (at t=0.15) |
| Majority-class baseline accuracy | 0.840 | 0.840 |

**Result: `baseline_onehot` wins, narrowly but consistently**, across CV ROC-AUC, test ROC-AUC, accuracy, precision, and best-achievable F1. `composite_ratios_onehot` only edges ahead on PR-AUC, and by a small margin.

This **contradicts the pre-training hypothesis** in `docs/claude_plan.md` §3, which expected the composite/ratio features to be the more likely winner. That hypothesis was a reasoned guess from EDA correlations, not a guarantee — this is exactly why the plan called for validating it before committing, rather than skipping straight to training on the composite candidate alone. The likely explanation: `JobHoppingRate` and `SatisfactionIndex` did register as meaningfully important in the model's own feature-importance ranking (2nd and 5th place, see below), but they're close to linear recombinations of columns already in the baseline table, so they mostly let the model reach similar splits through a different route rather than exposing new signal — and the extra columns add a small amount of noise/variance (visible in the larger CV std: 0.034 vs 0.018).

**Conclusion: use `baseline_onehot`** as the feature set going forward. It is also the simpler, more interpretable, and lower-maintenance choice, which is a win on its own independent of the (narrow) accuracy edge.

---

## 3. Headline result (baseline_onehot, GradientBoostingClassifier)

- **Accuracy: 86.1%** vs. an 84.0% majority-class baseline (predicting "No" for everyone). The improvement over the naive baseline is small — about 2 points — which is the expected, honest picture for this dataset: attrition is inherently hard to predict from static HR-record features, and accuracy is a weak lens on a 16%-positive problem in the first place.
- **ROC-AUC: 0.805** — the model ranks attrition risk meaningfully better than chance (0.5) and reasonably well in absolute terms.
- **At the default 0.5 threshold,** the model is conservative: precision 0.714 but recall only 0.213 (it only flags 10 of 47 actual leavers in the test set, but is rarely wrong when it does flag someone — 4 false positives against 10 true positives).
- **At the F1-optimal threshold (0.15),** recall rises to 0.70 (33/47 leavers caught) at the cost of precision dropping to 0.39 (52 false positives) — a materially different operating point. Which threshold is "right" depends on whether the cost of missing a leaver (lost institutional knowledge, rehiring cost) outweighs the cost of an unnecessary retention conversation with someone who wasn't going to leave. That's a business call, not a modeling one — see `reports/results/baseline_onehot/threshold_scan.csv` for the full curve if a specific operating point needs to be chosen later.
- **Top feature importances:** `MonthlyIncome` (0.104), `Age` (0.100), `TotalWorkingYears` (0.083), `OverTime_Yes` (0.055), `StockOptionLevel` (0.050), `NumCompaniesWorked` (0.049), `YearsWithCurrManager` (0.045) — all consistent with the EDA findings in `docs/claude_plan.md` and well-known patterns in this public dataset (younger, lower-income, less-tenured, overtime-working employees churn more).
- Figures: `reports/figures/baseline_onehot/{confusion_matrix,roc_curve,pr_curve,feature_importance}.png`.
- Raw numbers: `reports/results/baseline_onehot/{metrics.json,cv_fold_metrics.csv,threshold_scan.csv,feature_importance.csv,predictions.csv}`.

---

## 4. Benchmark comparison (same split, same feature set: `baseline_onehot`)

Run purely for context on how much headroom the fixed primary model leaves on the table — none of these replace `GradientBoostingClassifier` as the project's model.

| Model | ROC-AUC | PR-AUC | Accuracy @0.5 | Precision (Yes) | Recall (Yes) | F1 (Yes) |
|---|---|---|---|---|---|---|
| **GradientBoostingClassifier (primary)** | **0.805** | 0.474 | **0.861** | **0.714** | 0.213 | 0.328 |
| LogisticRegression | **0.808** | **0.567** | **0.861** | 0.615 | **0.340** | **0.438** |
| RandomForestClassifier | 0.799 | 0.473 | 0.850 | 0.636 | 0.149 | 0.241 |
| XGBClassifier | 0.785 | 0.478 | 0.857 | 0.692 | 0.191 | 0.300 |
| LGBMClassifier | 0.782 | 0.485 | 0.857 | 0.619 | 0.277 | 0.382 |

**Observation: plain `LogisticRegression` is competitive with, and on recall/F1/PR-AUC actually ahead of, the primary GBM** on this particular dataset/split, at the default threshold. This is a known pattern for small (1,470-row), fairly linear-signal tabular datasets like this one — gradient boosting's main advantage (capturing nonlinear interactions) has less to exploit when the dominant signals (income, age, tenure, overtime) are each close to monotonic with the target individually. The other boosted-tree models (XGBoost, LightGBM) and RandomForest all land at or below the primary GBM, so it is not being outperformed by "a better version of itself," just by a much simpler linear model on this particular slice.

This doesn't change the project's modeling choice (gradient boosting is fixed by scope), but it's worth recording honestly: on this dataset, a GBM is a reasonable choice, not a dominant one, and a simple logistic regression is a legitimate fallback worth keeping in mind if recall on the `Yes` class matters more than precision in practice.

Raw numbers: `reports/results/benchmark_summary.csv`.

---

## 5. Caveats

- Single 80/20 split for the final numbers (standard practice once CV has confirmed stability); exact metrics will shift a few points with a different `random_state`. The 5-fold CV std (±0.018 ROC-AUC on baseline) gives a sense of that noise band.
- Test set has only 47 positive (`Yes`) cases — precision/recall at any single threshold are estimated from a small count, so treat exact values (e.g. "10 true positives") as indicative, not precise population estimates.
- No hyperparameter tuning was done on `GradientBoostingClassifier` (defaults only) or any benchmark model — this was an explicit scope decision (compare feature sets and model families on equal footing first; tune later if the project continues).
- No resampling or class-weighting was applied, per the plan in `docs/claude_plan.md` — evaluate the plain classifier's behavior first before adding that complexity.
- One-hot encoding here is fit on the full feature table before the split (as flagged in `docs/claude_plan.md` and the original Codex plan); for `BusinessTravel`, `Department`, `EducationField`, `Gender`, `JobRole`, `MaritalStatus`, `OverTime` this is low-risk since every category appears in both the full data and, almost certainly, in both split halves (verified categories are not file-dependent — they're fixed HR categories) — but a production pipeline should still fit the encoder inside each CV/train fold via a `Pipeline`/`ColumnTransformer` to be strictly correct.

---

## 6. Files

- `scripts/train.py` — trains/evaluates `GradientBoostingClassifier` on `baseline_onehot` and `composite_ratios_onehot`; writes `reports/results/<candidate>/` and `reports/figures/<candidate>/`.
- `scripts/benchmark.py` — same split/metrics for `RandomForestClassifier`, `LogisticRegression`, `XGBClassifier`, `LGBMClassifier` on the winning candidate; writes `reports/results/benchmark_summary.{csv,json}`.
- `models/*.joblib` — fitted pipelines (gitignored; regenerate by rerunning `train.py`).
- This file.

---

*Maintained by Claude (Sonnet 5).*
