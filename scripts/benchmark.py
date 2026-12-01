"""Benchmark the fixed primary model (sklearn GradientBoostingClassifier)
against other algorithms, on the same train/test split and preprocessing
pipeline, purely to contextualize how much headroom it leaves on the table.
These benchmark models do not replace GradientBoostingClassifier as the
project's model, and are not tuned -- reasonable defaults only, since this is
context, not a competing model search.

Uses the same raw features and 70/15/15 split as scripts/train.py (same
random_state, so the splits are identical). Encoding is fit inside each
model's own Pipeline, on the training split only -- no leakage. Evaluated
once on the held-out test split at the default 0.5 threshold, since no
candidate-specific threshold has been tuned for these.

Run from the project root (after scripts/train.py):
    python scripts/benchmark.py

Writes reports/results/benchmark_summary.csv and .json, and a comparison
chart to reports/figures/benchmark_roc_auc.png.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from features import build_preprocessor, load_raw
from train import RANDOM_STATE, make_splits
from viz_style import CATEGORICAL, apply_style, save
import matplotlib.pyplot as plt

RESULTS_DIR = Path("reports/results")
FIGURES_DIR = Path("reports/figures")


def evaluate(name: str, pipeline: Pipeline, X_train, X_test, y_train, y_test) -> dict:
    pipeline.fit(X_train, y_train)
    proba = pipeline.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return {
        "model": name,
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "pr_auc": float(average_precision_score(y_test, proba)),
        "accuracy_at_0.5": float((pred == y_test).mean()),
        "precision_yes_at_0.5": float(precision_score(y_test, pred, zero_division=0)),
        "recall_yes_at_0.5": float(recall_score(y_test, pred, zero_division=0)),
        "f1_yes_at_0.5": float(f1_score(y_test, pred, zero_division=0)),
    }


def main() -> None:
    apply_style()
    X, y = load_raw()
    X_train, X_val, X_test, y_train, y_val, y_test = make_splits(X, y)
    # Train + validation combined: benchmarks aren't tuned, so there's no
    # separate validation use for them -- they get the same total training
    # data as the primary model's train+val, test stays identical and untouched.
    X_fit = pd.concat([X_train, X_val])
    y_fit = pd.concat([y_train, y_val])

    tree_prep = build_preprocessor(X)
    linear_prep = build_preprocessor(X, scale_numeric=True)

    rows = [
        evaluate(
            "GradientBoostingClassifier (primary, untuned)",
            Pipeline([("prep", tree_prep), ("model", GradientBoostingClassifier(random_state=RANDOM_STATE))]),
            X_fit, X_test, y_fit, y_test,
        ),
        evaluate(
            "RandomForestClassifier",
            Pipeline([("prep", tree_prep), ("model", RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE))]),
            X_fit, X_test, y_fit, y_test,
        ),
        evaluate(
            "LogisticRegression",
            Pipeline([("prep", linear_prep), ("model", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE))]),
            X_fit, X_test, y_fit, y_test,
        ),
        evaluate(
            "XGBClassifier",
            Pipeline([("prep", tree_prep), ("model", XGBClassifier(
                n_estimators=200, max_depth=3, learning_rate=0.1,
                eval_metric="logloss", random_state=RANDOM_STATE,
            ))]),
            X_fit, X_test, y_fit, y_test,
        ),
        evaluate(
            "LGBMClassifier",
            Pipeline([("prep", tree_prep), ("model", LGBMClassifier(random_state=RANDOM_STATE, verbosity=-1))]),
            X_fit, X_test, y_fit, y_test,
        ),
    ]

    summary = pd.DataFrame(rows).set_index("model")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(RESULTS_DIR / "benchmark_summary.csv")
    summary.reset_index().to_json(RESULTS_DIR / "benchmark_summary.json", orient="records", indent=2)
    print(summary.round(3))

    ordered = summary["roc_auc"].sort_values()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = [CATEGORICAL[1] if "primary" in m else CATEGORICAL[0] for m in ordered.index]
    bars = ax.barh(ordered.index, ordered.values, color=colors, height=0.55)
    for bar, value in zip(bars, ordered.values):
        ax.text(value + 0.003, bar.get_y() + bar.get_height() / 2, f"{value:.3f}", va="center", fontsize=9)
    ax.set_xlim(0.5, max(ordered.values) * 1.08)
    ax.set_xlabel("Test ROC-AUC")
    ax.set_title("Model benchmark (same split & preprocessing, untuned)")
    ax.grid(axis="y", visible=False)
    save(fig, FIGURES_DIR / "benchmark_roc_auc.png")


if __name__ == "__main__":
    main()
