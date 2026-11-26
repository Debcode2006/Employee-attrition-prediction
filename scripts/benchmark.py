"""Benchmark the fixed primary model (sklearn GradientBoostingClassifier)
against other algorithms on the same train/test split and metrics, purely to
contextualize how much headroom it leaves on the table. These benchmark
models do not replace GradientBoostingClassifier as the project's model.

Run from the project root:
    python scripts/benchmark.py

Uses the winning feature candidate from scripts/train.py (read from
reports/results/gbm_candidate_summary.json) so the comparison is apples to
apples with the chosen GBM result. Writes reports/results/benchmark_summary.csv
and reports/results/benchmark_summary.json.
"""
from __future__ import annotations

import json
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
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

TARGET = "Attrition"
FEATURE_DIR = Path("data/processed/feature_variants")
RESULTS_DIR = Path("reports/results")
RANDOM_STATE = 42


def pick_winning_candidate() -> str:
    summary_path = RESULTS_DIR / "gbm_candidate_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError("Run scripts/train.py first to produce gbm_candidate_summary.json")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    return max(summary, key=lambda name: summary[name]["cv_roc_auc_mean"])


def evaluate(name: str, model, X_train, X_test, y_train, y_test, scale: bool = False) -> dict:
    if scale:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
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
    candidate = pick_winning_candidate()
    print(f"Benchmarking against the winning GBM candidate: {candidate}")

    frame = pd.read_csv(FEATURE_DIR / f"{candidate}.csv")
    y = frame.pop(TARGET)
    X_train, X_test, y_train, y_test = train_test_split(
        frame, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    rows = []
    rows.append(evaluate(
        "GradientBoostingClassifier (primary)",
        GradientBoostingClassifier(random_state=RANDOM_STATE),
        X_train, X_test, y_train, y_test,
    ))
    rows.append(evaluate(
        "RandomForestClassifier",
        RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE),
        X_train, X_test, y_train, y_test,
    ))
    rows.append(evaluate(
        "LogisticRegression",
        LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        X_train, X_test, y_train, y_test,
        scale=True,
    ))
    rows.append(evaluate(
        "XGBClassifier",
        XGBClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.1,
            eval_metric="logloss", random_state=RANDOM_STATE,
        ),
        X_train, X_test, y_train, y_test,
    ))
    rows.append(evaluate(
        "LGBMClassifier",
        LGBMClassifier(random_state=RANDOM_STATE, verbosity=-1),
        X_train, X_test, y_train, y_test,
    ))

    summary = pd.DataFrame(rows).set_index("model")
    summary.insert(0, "feature_candidate", candidate)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(RESULTS_DIR / "benchmark_summary.csv")
    summary.reset_index().to_json(RESULTS_DIR / "benchmark_summary.json", orient="records", indent=2)
    print(summary.round(3))


if __name__ == "__main__":
    main()
