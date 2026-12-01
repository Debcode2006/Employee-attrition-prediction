# Employee attrition prediction — final results

**Model:** `sklearn.ensemble.GradientBoostingClassifier`, hyperparameter-tuned, fixed as the primary model per project scope. Other algorithms were run only as untuned benchmarks for context, not as replacements.

Reproduce with: `python scripts/train.py && python scripts/benchmark.py`

> This supersedes an earlier pass (visible in git history) that had a preprocessing leakage bug — one-hot encoding was fit on the full dataset before splitting — and used a single 80/20 split with the test set also used to pick between two feature-engineering candidates. Both are fixed here: see §1 and §5.

---

## 1. Methodology

- **Data:** `data/raw/HR_Employee_Attrition.csv`, 1,470 rows, binary target `Attrition` (16.1% `Yes`). `EmployeeNumber` and the three constant columns (`EmployeeCount`, `StandardHours`, `Over18`) excluded.
- **Feature set:** baseline — raw numeric columns plus one-hot encoded nominal columns (`BusinessTravel`, `Department`, `EducationField`, `Gender`, `JobRole`, `MaritalStatus`, `OverTime`). An earlier pass also tried a composite-ratio candidate (satisfaction index, promotion-stagnation and job-hopping ratios); choosing between feature sets by comparing their test-set scores would use the held-out test set for a modeling decision, which defeats the point of holding it out — so that comparison was dropped mid-project and the feature set is fixed to baseline, a pre-training call from EDA alone.
- **No leakage:** one-hot encoding is fit inside an `sklearn.pipeline.Pipeline` (`scripts/features.py`'s `ColumnTransformer`), which is only ever fit on a training fold or the training split — never on validation or test data.
- **Split: stratified 70/15/15 train/validation/test** (`random_state=42`), preserving the ~84/16 class ratio in all three parts (1,028 / 221 / 221 rows).
  - **Train** — hyperparameter search and the class-weighting experiment (5-fold CV, train only).
  - **Validation** — decision-threshold selection only.
  - **Test** — touched exactly once, for the final reported metrics below. Never used for tuning or thresholding.
- **Hyperparameter tuning:** `RandomizedSearchCV` (40 iterations, 5-fold stratified CV on the training split, scoring = ROC-AUC) over `n_estimators`, `learning_rate`, `max_depth`, `subsample`, `min_samples_leaf`, `max_features`.
- **Class weighting:** tested, not assumed. See §3.
- **Metrics:** ROC-AUC and PR-AUC (threshold-independent), plus accuracy/precision/recall/F1 on the `Yes` class at a chosen threshold. Accuracy is always read against the majority-class baseline (~84%), since the data is imbalanced.
- **Interpretability:** the model's built-in impurity-based `feature_importances_`, plus permutation importance (`sklearn.inspection.permutation_importance`, 30 repeats, scored on the validation set) — reported per original column rather than per one-hot level, since permutation importance operates on the pipeline's raw input.

---

## 2. Hyperparameter tuning

Best configuration found (5-fold CV on train, scoring = ROC-AUC):

| Hyperparameter | Value |
|---|---|
| `n_estimators` | 300 |
| `learning_rate` | 0.05 |
| `max_depth` | 2 |
| `subsample` | 0.7 |
| `min_samples_leaf` | 1 |
| `max_features` | `sqrt` |

**CV ROC-AUC (train, tuned): 0.841**, versus 0.813 for the untuned default `GradientBoostingClassifier` in the earlier pass — tuning bought a genuine ~3-point gain, not noise. The shallow `max_depth=2` and partial `subsample`/`max_features` are notable: this dataset rewards a more regularized, less overfit-prone GBM over a deeper, more expressive one, consistent with there being 1,028 training rows and fairly simple (close to monotonic) individual-feature signal.

---

## 3. Class-weighting experiment

`GradientBoostingClassifier` has no `class_weight` parameter, so "weighting" here means passing a `balanced` `sample_weight` to `.fit()`. The reasoning for testing it at all, and for the specific comparison used:

- Imbalance here is moderate (84/16), not extreme, and the model's own decision threshold is *already* being tuned separately (§4) — threshold-moving already recovers most of the precision/recall trade-off that people often reach for class weighting to fix. So weighting is only worth adding if it changes what the model learns (its probability **ranking**), not merely where you choose to cut that ranking.
- **Decision rule:** adopt balanced sample weighting only if it improves mean CV PR-AUC by ≥ 0.01 without mean CV ROC-AUC dropping by more than 0.005 (5-fold CV on the training split, same tuned hyperparameters both ways).

| | Unweighted | Balanced `sample_weight` |
|---|---|---|
| CV ROC-AUC | **0.841** | 0.831 |
| CV PR-AUC | **0.633** | 0.616 |

**Result: weighting was rejected.** It made both ranking metrics worse here, not better — so it is not used in the final model. This is the reasoned outcome the task asked for: tested on its merits rather than switched on by default because the classes are imbalanced.

---

## 4. Threshold selection (validation set only)

Thresholds 0.05–0.95 were scanned on the **validation** set's predictions (never test), picking the threshold that maximizes F1 on the `Yes` class: **t = 0.35** (validation F1 = 0.615). Full scan: `reports/results/baseline/validation_threshold_scan.csv`.

---

## 5. Final test-set results (touched once)

- **Test ROC-AUC: 0.832** (up from 0.805 in the untuned, leaky-encoding first pass).
- **Test PR-AUC: 0.577** (up from 0.474).
- **Majority-class baseline accuracy (test): 83.7%.**

| | At default t=0.5 | At validation-chosen t=0.35 |
|---|---|---|
| Accuracy | 0.864 | 0.851 |
| Precision (Yes) | 0.800 | 0.556 |
| Recall (Yes) | 0.222 (8/36) | 0.417 (15/36) |
| F1 (Yes) | 0.348 | **0.476** |
| Confusion matrix | tn=183, fp=2, fn=28, tp=8 | tn=173, fp=12, fn=21, tp=15 |

The validation-chosen threshold trades some precision for materially better recall and F1 on the class that actually matters operationally (catching 15 of 36 leavers in the test set instead of 8, at the cost of 10 more false positives). Which operating point is actually "right" is a business call about the relative cost of a missed leaver versus an unnecessary retention conversation — not a modeling decision, so both are reported rather than picking one as definitive.

Figures: `reports/figures/baseline/{confusion_matrix,roc_curve,pr_curve,feature_importance,permutation_importance}.png`.
Raw numbers: `reports/results/baseline/{metrics.json,validation_threshold_scan.csv,feature_importance.csv,permutation_importance.csv,test_predictions.csv}`.

---

## 6. Interpretability: built-in vs. permutation importance

The two methods tell a usefully different story, which is itself worth keeping for the presentation:

**Built-in (impurity-based, training data, per one-hot level):** `Age` (0.083), `OverTime_No` (0.075), `StockOptionLevel` (0.062), `MonthlyIncome` (0.061), `TotalWorkingYears` (0.060), `WorkLifeBalance` (0.050), `YearsWithCurrManager` (0.047), `OverTime_Yes` (0.046) — `OverTime`'s signal is split across its two one-hot columns (≈0.121 combined), which understates it at a glance.

**Permutation importance (validation set, per original column):** `OverTime` (0.051 mean ROC-AUC drop when shuffled) stands alone at the top, well ahead of `EnvironmentSatisfaction` (0.023), `JobInvolvement` (0.018), `BusinessTravel` (0.016), and `NumCompaniesWorked` (0.014).

**Takeaway:** `OverTime` is the single strongest driver once its signal isn't artificially split by one-hot encoding, and it's measured on data the model never trained on — a more trustworthy readout for "what the model actually depends on" than impurity-based importance, which can be inflated by high-cardinality numeric columns that offer many split points. Both are kept because they answer slightly different questions (what the model *could* use to fit the training data vs. what it *actually* relies on to generalize), and both are consistent with the EDA finding that `OverTime=Yes` employees attrite at 3x the rate of `OverTime=No` (`reports/figures/eda/attrition_rate_by_OverTime.png`).

---

## 7. Benchmark comparison (same split, same preprocessing, untuned)

Run purely for context on how much headroom the fixed primary model leaves on the table — none of these replace `GradientBoostingClassifier` as the project's model, and none of them were tuned (a fair "out of the box" comparison, not a competing model search). Trained on train+validation combined, evaluated once on the same held-out test split, default 0.5 threshold:

| Model | ROC-AUC | PR-AUC | Accuracy @0.5 | Precision (Yes) | Recall (Yes) | F1 (Yes) |
|---|---|---|---|---|---|---|
| **GradientBoostingClassifier (primary, untuned)** | 0.783 | 0.521 | 0.860 | 0.727 | 0.222 | 0.340 |
| LogisticRegression | **0.838** | **0.629** | **0.869** | 0.684 | **0.361** | **0.473** |
| LGBMClassifier | 0.791 | 0.521 | 0.846 | 0.583 | 0.194 | 0.292 |
| RandomForestClassifier | 0.774 | 0.474 | 0.842 | 0.571 | 0.111 | 0.186 |
| XGBClassifier | 0.781 | 0.493 | 0.855 | 0.667 | 0.222 | 0.333 |

See `reports/figures/benchmark_roc_auc.png`.

**Observation, unchanged from the earlier pass: plain `LogisticRegression` beats every tree-based model here**, including the primary GBM, on ROC-AUC, PR-AUC, recall, and F1. This is a known pattern for a small (1,470-row), fairly linear-signal tabular dataset — gradient boosting's advantage (capturing nonlinear interactions) has less to exploit when the dominant signals (`OverTime`, income, age, tenure) are each close to monotonic with the target individually. Worth noting: the **tuned** primary GBM (§5, test ROC-AUC 0.832) closes most of the gap to Logistic Regression's untuned 0.838 — so a meaningful share of "GBM underperforms a linear model" turns out to be "an untuned GBM underperforms," not an intrinsic limitation of the algorithm on this data. This doesn't change the project's fixed modeling choice, but it's recorded honestly: on this dataset, a tuned GBM is competitive, not dominant, and logistic regression remains a legitimate fallback if recall on the `Yes` class matters more than precision in practice.

---

## 8. Caveats

- Single train/validation/test split (`random_state=42`); exact metrics would shift a few points with a different seed. The CV standard deviation during tuning gives a sense of that noise band (not reported per-fold here since the final model is a single refit, not a CV ensemble).
- Test set has only 36 positive (`Yes`) cases — precision/recall at any one threshold are estimated from a small count; treat exact values (e.g. "15 true positives") as indicative, not precise population estimates.
- Benchmark models are untuned by design (context, not a competing search) — a tuned Logistic Regression or LightGBM might move further in either direction.
- No resampling (SMOTE, undersampling, etc.) was tried — class weighting was the one imbalance technique tested, and it was rejected on its own evidence (§3); resampling was judged unlikely to behave differently from weighting for a tree ensemble at this imbalance ratio, and out of scope without evidence weighting's failure mode would be solved by it.

---

## 9. Files

- `scripts/features.py` — raw data loading and the leak-free `ColumnTransformer` preprocessor.
- `scripts/train.py` — 70/15/15 split, hyperparameter search, class-weighting experiment, validation-set threshold selection, test-set evaluation, both importance methods, figures. Writes `reports/results/baseline/` and `reports/figures/baseline/`.
- `scripts/benchmark.py` — same split/preprocessing for `RandomForestClassifier`, `LogisticRegression`, `XGBClassifier`, `LGBMClassifier`; writes `reports/results/benchmark_summary.{csv,json}` and `reports/figures/benchmark_roc_auc.png`.
- `scripts/eda_plots.py`, `scripts/viz_style.py` — presentation-ready EDA charts and the shared chart style (`reports/figures/eda/`).
- `models/*.joblib` — fitted pipelines (gitignored; regenerate by rerunning `train.py`).
- This file.

---

*Maintained by Claude (Sonnet 5).*
