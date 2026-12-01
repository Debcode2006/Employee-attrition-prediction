"""Train and evaluate the fixed primary model (sklearn GradientBoostingClassifier)
on the baseline feature set only. (An earlier pass also compared a
composite-ratio candidate, but picking between feature sets by comparing
test-set scores uses the test set for a modeling decision -- exactly what the
held-out split is meant to prevent. Feature-set choice stays a pre-training
call made from EDA; baseline is what's trained and evaluated here.)

Fixes the preprocessing leakage from the first pass: one-hot encoding now
happens inside an sklearn Pipeline (scripts/features.py), fit only on each
training fold / the final training split -- never on validation or test data.

Split: stratified 70/15/15 train/validation/test.
    - train: hyperparameter search (RandomizedSearchCV, 5-fold CV) and the
      class-weighting experiment.
    - validation: threshold selection only.
    - test: touched exactly once, for the final reported metrics. Never used
      for tuning or threshold selection.

Run from the project root:
    python scripts/train.py

Writes, per candidate, under reports/results/<candidate>/ and
reports/figures/<candidate>/. See docs/results.md for the write-up.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight

from features import build_preprocessor, load_raw
from viz_style import CATEGORICAL, INK_SECONDARY, apply_style, save

RANDOM_STATE = 42
N_SEARCH_ITER = 40
N_CV_SPLITS = 5
RESULTS_DIR = Path("reports/results")
FIGURES_DIR = Path("reports/figures")
MODELS_DIR = Path("models")

PARAM_DIST = {
    "model__n_estimators": [100, 150, 200, 300, 400],
    "model__learning_rate": [0.01, 0.02, 0.05, 0.1, 0.2],
    "model__max_depth": [2, 3, 4, 5],
    "model__subsample": [0.7, 0.85, 1.0],
    "model__min_samples_leaf": [1, 5, 10, 20],
    "model__max_features": [None, "sqrt", "log2"],
}


def make_splits(X: pd.DataFrame, y: pd.Series):
    """Stratified 70/15/15 train/validation/test."""
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.15, stratify=y, random_state=RANDOM_STATE
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.15 / 0.85, stratify=y_temp, random_state=RANDOM_STATE
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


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


def tune_hyperparameters(pipeline: Pipeline, X_train, y_train):
    cv = StratifiedKFold(n_splits=N_CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    search = RandomizedSearchCV(
        pipeline, PARAM_DIST, n_iter=N_SEARCH_ITER, scoring="roc_auc", cv=cv,
        random_state=RANDOM_STATE, n_jobs=-1, refit=True,
    )
    search.fit(X_train, y_train)
    return search.best_estimator_, search.best_params_, float(search.best_score_)


def cv_scores(pipeline: Pipeline, X, y, weighted: bool) -> tuple[float, float]:
    """Manual stratified CV (not cross_validate) so sample_weight is computed
    fresh per training fold -- a global balanced weight on the full X_train
    would itself be a (mild) leak of the fold's held-out class balance."""
    cv = StratifiedKFold(n_splits=N_CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    roc_scores, pr_scores = [], []
    for tr_idx, va_idx in cv.split(X, y):
        X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
        y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]
        fold_pipe = clone(pipeline)
        fit_kwargs = {}
        if weighted:
            fit_kwargs["model__sample_weight"] = compute_sample_weight("balanced", y_tr)
        fold_pipe.fit(X_tr, y_tr, **fit_kwargs)
        proba = fold_pipe.predict_proba(X_va)[:, 1]
        roc_scores.append(roc_auc_score(y_va, proba))
        pr_scores.append(average_precision_score(y_va, proba))
    return float(np.mean(roc_scores)), float(np.mean(pr_scores))


def decide_class_weighting(pipeline: Pipeline, X_train, y_train) -> dict:
    """Class weighting only changes where the model's probability ranking
    puts emphasis, not the decision threshold (that's chosen separately on
    the validation set). So it's only worth adopting if it improves
    threshold-independent ranking quality (ROC-AUC / PR-AUC) under CV --
    not simply because the classes are imbalanced. Decision rule: adopt
    weighting only if mean CV PR-AUC improves by >= 0.01 without mean CV
    ROC-AUC dropping by more than 0.005.
    """
    roc_unweighted, pr_unweighted = cv_scores(pipeline, X_train, y_train, weighted=False)
    roc_weighted, pr_weighted = cv_scores(pipeline, X_train, y_train, weighted=True)
    adopt = (pr_weighted - pr_unweighted >= 0.01) and (roc_unweighted - roc_weighted <= 0.005)
    return {
        "cv_roc_auc_unweighted": roc_unweighted,
        "cv_pr_auc_unweighted": pr_unweighted,
        "cv_roc_auc_weighted": roc_weighted,
        "cv_pr_auc_weighted": pr_weighted,
        "adopt_balanced_sample_weight": adopt,
    }


def run_candidate(name: str, X: pd.DataFrame, y: pd.Series) -> dict:
    out_dir = RESULTS_DIR / name
    fig_dir = FIGURES_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    X_train, X_val, X_test, y_train, y_val, y_test = make_splits(X, y)

    preprocessor = build_preprocessor(X)
    base_pipeline = Pipeline([
        ("prep", preprocessor),
        ("model", GradientBoostingClassifier(random_state=RANDOM_STATE)),
    ])

    best_pipeline, best_params, cv_roc_auc_tuned = tune_hyperparameters(base_pipeline, X_train, y_train)
    print(f"[{name}] best CV ROC-AUC (train, tuned): {cv_roc_auc_tuned:.3f}")

    weighting = decide_class_weighting(best_pipeline, X_train, y_train)
    use_weights = weighting["adopt_balanced_sample_weight"]
    print(f"[{name}] class weighting decision: "
          f"{'ADOPT balanced sample_weight' if use_weights else 'SKIP (no ranking-quality gain)'} "
          f"(CV PR-AUC {weighting['cv_pr_auc_unweighted']:.3f} -> {weighting['cv_pr_auc_weighted']:.3f}, "
          f"CV ROC-AUC {weighting['cv_roc_auc_unweighted']:.3f} -> {weighting['cv_roc_auc_weighted']:.3f})")

    final_pipeline = clone(best_pipeline)
    fit_kwargs = {}
    if use_weights:
        fit_kwargs["model__sample_weight"] = compute_sample_weight("balanced", y_train)
    final_pipeline.fit(X_train, y_train, **fit_kwargs)

    # Threshold selection on the validation set ONLY.
    val_proba = final_pipeline.predict_proba(X_val)[:, 1]
    thresholds = np.linspace(0.05, 0.95, 19)
    val_scan = [evaluate_at_threshold(y_val, val_proba, t) for t in thresholds]
    best_threshold_row = max(val_scan, key=lambda r: r["f1_yes"])
    chosen_threshold = best_threshold_row["threshold"]
    pd.DataFrame(val_scan).to_csv(out_dir / "validation_threshold_scan.csv", index=False)
    print(f"[{name}] threshold chosen on validation set: {chosen_threshold:.2f} "
          f"(val F1_yes={best_threshold_row['f1_yes']:.3f})")

    # Test set: touched exactly once, here.
    test_proba = final_pipeline.predict_proba(X_test)[:, 1]
    roc_auc = float(roc_auc_score(y_test, test_proba))
    pr_auc = float(average_precision_score(y_test, test_proba))
    majority_baseline_acc = float((y_test == y_test.mode()[0]).mean())
    test_at_chosen = evaluate_at_threshold(y_test, test_proba, chosen_threshold)
    test_at_default = evaluate_at_threshold(y_test, test_proba, 0.5)

    metrics = {
        "candidate": name,
        "n_train": int(len(X_train)),
        "n_val": int(len(X_val)),
        "n_test": int(len(X_test)),
        "n_raw_features": int(X.shape[1]),
        "best_hyperparameters": best_params,
        "cv_roc_auc_tuned_train": cv_roc_auc_tuned,
        "class_weighting": weighting,
        "chosen_threshold_from_validation": chosen_threshold,
        "majority_class_baseline_accuracy": majority_baseline_acc,
        "test_roc_auc": roc_auc,
        "test_pr_auc": pr_auc,
        "test_at_chosen_threshold": test_at_chosen,
        "test_at_default_0.5": test_at_default,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Built-in feature importance (post-encoding feature names).
    feature_names = final_pipeline.named_steps["prep"].get_feature_names_out()
    importances = (
        pd.Series(final_pipeline.named_steps["model"].feature_importances_, index=feature_names)
        .sort_values(ascending=False)
        .head(20)
    )
    importances.to_csv(out_dir / "feature_importance.csv", header=["importance"])

    # Permutation importance on the validation set, in terms of the original
    # (pre-encoding) columns -- more presentable, and keeps the test set
    # completely unused outside the final metrics above.
    perm = permutation_importance(
        final_pipeline, X_val, y_val, scoring="roc_auc", n_repeats=30,
        random_state=RANDOM_STATE, n_jobs=-1,
    )
    perm_importance = (
        pd.Series(perm.importances_mean, index=X.columns)
        .sort_values(ascending=False)
    )
    perm_std = pd.Series(perm.importances_std, index=X.columns)
    perm_df = pd.DataFrame({"importance_mean": perm_importance, "importance_std": perm_std.reindex(perm_importance.index)})
    perm_df.to_csv(out_dir / "permutation_importance.csv")

    predictions = pd.DataFrame({
        "y_true": y_test.values,
        "y_proba": test_proba,
        f"y_pred_at_{chosen_threshold:.2f}": (test_proba >= chosen_threshold).astype(int),
    })
    predictions.to_csv(out_dir / "test_predictions.csv", index=False)

    joblib.dump(final_pipeline, MODELS_DIR / f"{name}_gbm_pipeline.joblib")

    _make_figures(name, fig_dir, y_test, test_proba, chosen_threshold, roc_auc, pr_auc,
                  importances.head(15), perm_importance.head(15))

    print(f"[{name}] TEST roc_auc={roc_auc:.3f} pr_auc={pr_auc:.3f} "
          f"acc@chosen={test_at_chosen['accuracy']:.3f} recall@chosen={test_at_chosen['recall_yes']:.3f} "
          f"(majority baseline={majority_baseline_acc:.3f})")
    return metrics


def _make_figures(name, fig_dir, y_test, test_proba, threshold, roc_auc, pr_auc, importances, perm_importances):
    y_pred = (test_proba >= threshold).astype(int)

    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"{name}: confusion matrix @ t={threshold:.2f}")
    save(fig, fig_dir / "confusion_matrix.png")

    fig, ax = plt.subplots(figsize=(5, 4))
    RocCurveDisplay.from_predictions(y_test, test_proba, ax=ax, color=CATEGORICAL[0])
    ax.plot([0, 1], [0, 1], linestyle="--", color=INK_SECONDARY, linewidth=1)
    ax.set_title(f"{name}: ROC curve (AUC={roc_auc:.3f})")
    save(fig, fig_dir / "roc_curve.png")

    fig, ax = plt.subplots(figsize=(5, 4))
    PrecisionRecallDisplay.from_predictions(y_test, test_proba, ax=ax, color=CATEGORICAL[0])
    ax.set_title(f"{name}: PR curve (AUC={pr_auc:.3f})")
    save(fig, fig_dir / "pr_curve.png")

    fig, ax = plt.subplots(figsize=(6.5, 5))
    importances.iloc[::-1].plot.barh(ax=ax, color=CATEGORICAL[0])
    ax.set_title(f"{name}: top built-in feature importances")
    ax.set_xlabel("Importance (impurity-based)")
    save(fig, fig_dir / "feature_importance.png")

    fig, ax = plt.subplots(figsize=(6.5, 5))
    perm_importances.iloc[::-1].plot.barh(ax=ax, color=CATEGORICAL[2])
    ax.set_title(f"{name}: top permutation importances (validation)")
    ax.set_xlabel("Mean ROC-AUC drop when shuffled")
    save(fig, fig_dir / "permutation_importance.png")


def main() -> None:
    apply_style()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    X_raw, y = load_raw()
    metrics = run_candidate("baseline", X_raw, y)
    (RESULTS_DIR / "gbm_candidate_summary.json").write_text(
        json.dumps({"baseline": metrics}, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
