"""Train and evaluate the fixed primary model (sklearn GradientBoostingClassifier)
on the two lead feature candidates from docs/claude_plan.md: baseline_onehot
and composite_ratios_onehot.

Run from the project root:
    python scripts/train.py

Writes, per candidate, under reports/results/<candidate>/:
    metrics.json            accuracy, precision/recall/F1/PR-AUC/ROC-AUC (Yes class),
                             confusion matrix, majority-class baseline
    cv_fold_metrics.csv      per-fold ROC-AUC/PR-AUC/F1 from stratified CV on the
                             training split, used to sanity-check stability
    feature_importance.csv  top model feature importances
    predictions.csv          held-out set: true label, predicted label, predicted probability
Also saves the fitted pipeline to models/<candidate>_gbm.joblib (gitignored).
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    PrecisionRecallDisplay,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
import matplotlib.pyplot as plt

TARGET = "Attrition"
CANDIDATES = ["baseline_onehot", "composite_ratios_onehot"]
FEATURE_DIR = Path("data/processed/feature_variants")
RESULTS_DIR = Path("reports/results")
FIGURES_DIR = Path("reports/figures")
MODELS_DIR = Path("models")
RANDOM_STATE = 42
N_SPLITS = 5


def load_candidate(name: str) -> tuple[pd.DataFrame, pd.Series]:
    frame = pd.read_csv(FEATURE_DIR / f"{name}.csv")
    y = frame.pop(TARGET)
    return frame, y


def evaluate_at_threshold(y_true, y_proba, threshold: float) -> dict:
    y_pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "threshold": threshold,
        "accuracy": float((tp + tn) / (tp + tn + fp + fn)),
        "precision_yes": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall_yes": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_yes": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def run_candidate(name: str) -> dict:
    out_dir = RESULTS_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = FIGURES_DIR / name
    fig_dir.mkdir(parents=True, exist_ok=True)

    X, y = load_candidate(name)
    assert X.isna().sum().sum() == 0, "unexpected missing values in feature candidate"

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    model = GradientBoostingClassifier(random_state=RANDOM_STATE)

    # Stratified CV on the training split only, to check metric stability
    # before touching the held-out test set.
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    fold_rows = []
    for fold, (tr_idx, va_idx) in enumerate(cv.split(X_train, y_train)):
        fold_model = GradientBoostingClassifier(random_state=RANDOM_STATE)
        fold_model.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
        va_proba = fold_model.predict_proba(X_train.iloc[va_idx])[:, 1]
        fold_rows.append({
            "fold": fold,
            "roc_auc": roc_auc_score(y_train.iloc[va_idx], va_proba),
            "pr_auc": average_precision_score(y_train.iloc[va_idx], va_proba),
            "f1_yes_at_0.5": f1_score(y_train.iloc[va_idx], (va_proba >= 0.5).astype(int), zero_division=0),
        })
    cv_df = pd.DataFrame(fold_rows)
    cv_df.to_csv(out_dir / "cv_fold_metrics.csv", index=False)

    # Fit on the full training split, evaluate once on the held-out test split.
    model.fit(X_train, y_train)
    test_proba = model.predict_proba(X_test)[:, 1]

    majority_baseline_acc = float((y_test == y_test.mode()[0]).mean())
    roc_auc = float(roc_auc_score(y_test, test_proba))
    pr_auc = float(average_precision_score(y_test, test_proba))

    metrics = {
        "candidate": name,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "n_features": int(X.shape[1]),
        "majority_class_baseline_accuracy": majority_baseline_acc,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "cv_roc_auc_mean": float(cv_df["roc_auc"].mean()),
        "cv_roc_auc_std": float(cv_df["roc_auc"].std()),
        "cv_pr_auc_mean": float(cv_df["pr_auc"].mean()),
        "cv_pr_auc_std": float(cv_df["pr_auc"].std()),
        "at_threshold_0.5": evaluate_at_threshold(y_test, test_proba, 0.5),
    }

    # Threshold scan: find the threshold maximizing F1 on the Yes class, as a
    # candidate alternative to the default 0.5 (business trade-off still
    # needs a human call, this just shows what's available).
    thresholds = np.linspace(0.05, 0.95, 19)
    scan = [evaluate_at_threshold(y_test, test_proba, t) for t in thresholds]
    best = max(scan, key=lambda r: r["f1_yes"])
    metrics["best_f1_threshold"] = best
    pd.DataFrame(scan).to_csv(out_dir / "threshold_scan.csv", index=False)

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    importances = (
        pd.Series(model.feature_importances_, index=X.columns)
        .sort_values(ascending=False)
        .head(20)
    )
    importances.to_csv(out_dir / "feature_importance.csv", header=["importance"])

    predictions = pd.DataFrame({
        "y_true": y_test.values,
        "y_pred_at_0.5": (test_proba >= 0.5).astype(int),
        "y_proba": test_proba,
    })
    predictions.to_csv(out_dir / "predictions.csv", index=False)

    # Figures.
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(y_test, (test_proba >= 0.5).astype(int), ax=ax, cmap="Blues")
    ax.set_title(f"{name}: confusion matrix @0.5")
    fig.tight_layout()
    fig.savefig(fig_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    RocCurveDisplay.from_predictions(y_test, test_proba, ax=ax)
    ax.set_title(f"{name}: ROC curve (AUC={roc_auc:.3f})")
    fig.tight_layout()
    fig.savefig(fig_dir / "roc_curve.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    PrecisionRecallDisplay.from_predictions(y_test, test_proba, ax=ax)
    ax.set_title(f"{name}: PR curve (AUC={pr_auc:.3f})")
    fig.tight_layout()
    fig.savefig(fig_dir / "pr_curve.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    importances.iloc[::-1].plot.barh(ax=ax)
    ax.set_title(f"{name}: top feature importances")
    fig.tight_layout()
    fig.savefig(fig_dir / "feature_importance.png", dpi=150)
    plt.close(fig)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODELS_DIR / f"{name}_gbm.joblib")

    print(f"[{name}] test ROC-AUC={roc_auc:.3f} PR-AUC={pr_auc:.3f} "
          f"acc@0.5={metrics['at_threshold_0.5']['accuracy']:.3f} "
          f"(majority baseline={majority_baseline_acc:.3f})")
    return metrics


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    all_metrics = {name: run_candidate(name) for name in CANDIDATES}
    (RESULTS_DIR / "gbm_candidate_summary.json").write_text(
        json.dumps(all_metrics, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
