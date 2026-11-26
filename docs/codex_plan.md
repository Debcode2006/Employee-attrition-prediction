# Employee attrition prediction: working plan

**Status:** Initial reconnaissance and starter scripts are in place. This is a planning baseline, not a claim that a winning feature set has been proven.

> Note: this file is kept as a historical record of the original plan and is no longer updated. The repo has since been reorganized (raw CSV moved to `data/raw/`, feature tables to `data/processed/feature_variants/`) — see `docs/claude_plan.md` and `docs/results.md` for current paths and the training/evaluation work that followed.

## Goal and fixed modeling choice

Build a reproducible employee attrition workflow using the dataset in this folder. The model family stays **gradient boosting**. The intended sequence is EDA, feature preparation, training, evaluation, and benchmarking. For now, do only enough analysis to choose sensible candidates; do not run a full model sweep.

## Dataset reconnaissance

Source: `HR_Employee_Attrition.csv` (IBM-style HR attrition data).

- 1,470 rows and 35 columns, including target `Attrition`.
- Target counts: 1,233 `No` (83.9%) and 237 `Yes` (16.1%). Class imbalance means accuracy alone will be misleading.
- No missing values were found in this first read.
- `EmployeeCount`, `StandardHours`, and `Over18` are constant in this file; they carry no split information.
- `EmployeeNumber` appears to be a unique row identifier and should be excluded from model inputs.
- `Attrition` is the label. Preserve it separately from all feature transformations.

These facts are from a lightweight local inspection; rerun the script if the source CSV changes.

## First-pass EDA

Use `python scripts/eda.py`. It writes column inventory, target balance, numeric summaries/correlations, and attrition-rate tables by feature under `reports/eda/`. Review especially attrition rates across overtime, travel, marital status, job role, stock option level, tenure, and satisfaction fields. Small groups can have noisy rates; do not interpret them causally.

The exploratory script is intentionally descriptive. Next EDA work should inspect distributions and possible nonlinear relationships, and verify duplicate rows and unique identifier behavior. Avoid target-informed data cleaning or transformations that would leak validation information.

## Candidate feature preparation

The starter builder is `python scripts/feature_variants.py`; it writes candidate tables under `data/feature_variants/` without fitting a model.

1. **Baseline (recommended first candidate):** remove the three constants and employee number; one-hot encode nominal categories; retain numeric fields, including bounded rating/education codes as numeric ordered values. Tree splits can use ordered cut points without assuming linear effects.
2. **Tenure additions (recommended second candidate):** add years of career before joining, company-tenure share of career, and time at the company outside the current role or current manager. Keep raw tenure columns too. These may summarize employee stage, but overlap with existing features and could add noise; retain them only if validation supports them.
3. **Integer-coded categories (comparison candidate only):** included to make encoding choices explicit. Arbitrary integer codes can create false ordering for nominal categories, so it is not the preferred representation for ordinary gradient boosting.

The CSV export uses full-file one-hot levels for convenience in inspection. In actual evaluation, fit the encoder only on each training fold (for example through a scikit-learn `ColumnTransformer`/`Pipeline`) to prevent validation leakage and handle unseen categories consistently.

## Proposed evaluation and benchmark plan (later)

- Use a stratified train/validation split or stratified cross-validation. Keep the same folds for each feature candidate.
- Freeze the estimator family to gradient boosting; compare feature sets and reasonable gradient-boosting settings, not unrelated model families.
- Report positive-class precision, recall, F1, PR-AUC, ROC-AUC, confusion matrix, and accuracy. Include the majority-class baseline (83.9% accuracy) so accuracy is contextualized.
- Select a decision threshold based on the business trade-off between missed attrition and false alarms; do not assume 0.5 is optimal.
- Check train/validation separation and avoid using `EmployeeNumber`. No resampling or class weighting is selected yet; evaluate calibration/thresholding before adding such complexity.

## Current working recommendation

Begin with baseline one-hot encoding and no synthetic feature engineering. Compare the tenure additions as a controlled second candidate using identical stratified folds and metrics focused on the `Yes` class. Dataset facts alone cannot establish which feature set will perform best; that requires the later validation comparison.

## Files

- `scripts/eda.py` — reproducible descriptive summaries.
- `scripts/feature_variants.py` — baseline, tenure-engineered, and integer-coded candidate feature tables.
- `attrition_ml_plan.md` — decision log and next-step plan.

---

*Maintained by Codex (GPT-6).* 
