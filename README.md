# Employee Attrition Prediction

Predicting employee attrition on the IBM HR Analytics dataset, using a **gradient boosting classifier** (`sklearn.ensemble.GradientBoostingClassifier`, hyperparameter-tuned) as the fixed primary model, benchmarked against other algorithms for context.

See `docs/results.md` for the full write-up: methodology, hyperparameter tuning, the class-weighting experiment, threshold selection, final metrics, interpretability, and benchmark comparison.

## Project structure

```
data/
  raw/                     original CSV (do not edit)
scripts/
  eda.py                   column overview, target balance, per-feature attrition rates (CSV)
  eda_supplement.py        numeric-target correlation + multicollinearity pairs (CSV)
  eda_plots.py             presentation-ready EDA charts (PNG)
  viz_style.py             shared chart style/palette for every figure in the project
  features.py              raw data loading + leak-free sklearn ColumnTransformer preprocessor
  train.py                 70/15/15 split, hyperparameter search, class-weighting experiment,
                            validation-set threshold selection, test-set evaluation,
                            built-in + permutation importance
  benchmark.py             same split/preprocessing for RandomForest, LogisticRegression,
                            XGBoost, LightGBM (context only, not tuned)
reports/
  eda/                     EDA output CSVs
  figures/
    eda/                   EDA charts for the presentation deck
    baseline/              confusion matrix, ROC/PR curves, both importance charts
    benchmark_roc_auc.png  model comparison chart
  results/
    baseline/              metrics.json, threshold scan, importances, test predictions
    benchmark_summary.{csv,json}
models/                    saved model pipeline (gitignored; regenerate via train.py)
docs/
  results.md               final write-up
```

## Reproducing the pipeline

```bash
pip install -r requirements.txt

python scripts/eda.py
python scripts/eda_supplement.py
python scripts/eda_plots.py
python scripts/train.py
python scripts/benchmark.py
```

All feature engineering/encoding happens inside `scripts/features.py`'s `ColumnTransformer`, fit only on the training split inside each `Pipeline` — never on the full dataset. See `docs/results.md` for the final metrics and conclusions.

## Dataset

`data/raw/HR_Employee_Attrition.csv` — the public IBM HR Analytics Employee Attrition dataset. 1,470 rows, 35 columns, binary target `Attrition` (16.1% positive / "Yes").
