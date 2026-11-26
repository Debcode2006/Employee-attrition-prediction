# Employee Attrition Prediction

Predicting employee attrition on the IBM HR Analytics dataset, using a **gradient boosting classifier** (`sklearn.ensemble.GradientBoostingClassifier`) as the fixed primary model, benchmarked against other algorithms for context.

## Project structure

```
data/
  raw/                     original CSV (do not edit)
  processed/feature_variants/   candidate feature tables (no fitted model, no leakage)
scripts/
  eda.py                   column overview, target balance, per-feature attrition rates
  eda_supplement.py        numeric-target correlation + multicollinearity pairs
  feature_variants.py      baseline / tenure-engineered / integer-coded candidates
  feature_variants_v2.py   composite-ratio / multicollinearity-reduced candidates
  train.py                 train + evaluate GradientBoostingClassifier on chosen candidates
  benchmark.py             same split/metrics for comparison models (LightGBM, XGBoost, RandomForest, LogisticRegression)
reports/
  eda/                     EDA output CSVs
  figures/                 evaluation plots (confusion matrix, ROC/PR curves, feature importance)
  results/                 metrics tables (JSON/CSV) from train.py and benchmark.py
models/                    saved model artifacts (gitignored)
docs/
  codex_plan.md            original planning doc (historical)
  claude_plan.md           feature-candidate reasoning before training
  results.md               final write-up: methodology, metrics, benchmark comparison, conclusions
```

## Reproducing the pipeline

```bash
pip install -r requirements.txt

python scripts/eda.py
python scripts/eda_supplement.py
python scripts/feature_variants.py
python scripts/feature_variants_v2.py
python scripts/train.py
python scripts/benchmark.py
```

See `docs/results.md` for the final metrics and conclusions.

## Dataset

`data/raw/HR_Employee_Attrition.csv` — the public IBM HR Analytics Employee Attrition dataset. 1,470 rows, 35 columns, binary target `Attrition` (16.1% positive / "Yes").
