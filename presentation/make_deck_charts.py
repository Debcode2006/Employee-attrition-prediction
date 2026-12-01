"""One-off chart generation for the presentation deck only. Reads the real
results already produced by scripts/train.py (never recomputes or alters
them) and re-renders a few of them for slide use: clean column labels,
and two comparison charts the main pipeline doesn't already produce
(tuned-vs-untuned, weighted-vs-unweighted). Uses the project's own
viz_style module so these match reports/figures/ exactly.

Run from the project root:
    python presentation/make_deck_charts.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path("scripts").resolve()))
from viz_style import CATEGORICAL, INK_SECONDARY, apply_style, save  # noqa: E402

RESULTS = Path("reports/results/baseline")
OUT = Path("presentation/assets")


def clean_feature_importance():
    df = pd.read_csv(RESULTS / "feature_importance.csv", index_col=0)
    s = df["importance"]
    s.index = [i.replace("numeric__", "").replace("nominal__", "") for i in s.index]
    s = s.groupby(s.index).sum().sort_values(ascending=False).head(10)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(s.index[::-1], s.values[::-1], color=CATEGORICAL[0], height=0.6)
    ax.set_xlabel("Importance (impurity-based, training data)")
    ax.set_title("Built-in feature importance: top 10")
    save(fig, OUT / "feature_importance_clean.png")


def tuning_comparison():
    metrics = json.loads((RESULTS / "metrics.json").read_text())
    bench = pd.read_csv("reports/results/benchmark_summary.csv", index_col=0)
    untuned_test_roc = float(bench.loc["GradientBoostingClassifier (primary, untuned)", "roc_auc"])
    tuned_test_roc = float(metrics["test_roc_auc"])
    labels = ["Untuned GBM\n(default settings)", "Tuned GBM\n(RandomizedSearchCV)"]
    values = [untuned_test_roc, tuned_test_roc]
    colors = [CATEGORICAL[0], CATEGORICAL[1]]
    fig, ax = plt.subplots(figsize=(6, 4.2))
    bars = ax.bar(labels, values, color=colors, width=0.5)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", fontsize=12, color=INK_SECONDARY)
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("Test ROC-AUC")
    ax.set_title("Hyperparameter tuning raised test ROC-AUC")
    save(fig, OUT / "tuning_comparison.png")


def weighting_comparison():
    metrics = json.loads((RESULTS / "metrics.json").read_text())
    w = metrics["class_weighting"]
    groups = ["CV ROC-AUC", "CV PR-AUC"]
    unweighted = [w["cv_roc_auc_unweighted"], w["cv_pr_auc_unweighted"]]
    weighted = [w["cv_roc_auc_weighted"], w["cv_pr_auc_weighted"]]
    x = range(len(groups))
    width = 0.32
    fig, ax = plt.subplots(figsize=(6, 4.2))
    bars1 = ax.bar([i - width / 2 for i in x], unweighted, width, color=CATEGORICAL[0], label="Unweighted (kept)")
    bars2 = ax.bar([i + width / 2 for i in x], weighted, width, color="#c2c2c2", label="Balanced weight (tested)")
    for bars in (bars1, bars2):
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", fontsize=10, color=INK_SECONDARY)
    ax.set_xticks(list(x))
    ax.set_xticklabels(groups)
    ax.set_ylim(0, 0.95)
    ax.set_title("Balanced class weighting did not improve ranking quality")
    ax.legend(loc="upper right")
    save(fig, OUT / "weighting_comparison.png")


def clean_permutation_importance():
    df = pd.read_csv(RESULTS / "permutation_importance.csv", index_col=0)
    s = df["importance_mean"].sort_values(ascending=False).head(10)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(s.index[::-1], s.values[::-1], color=CATEGORICAL[2], height=0.6)
    ax.set_xlabel("Mean ROC-AUC drop when shuffled (validation)")
    ax.set_title("Permutation importance: top 10")
    save(fig, OUT / "permutation_importance_clean.png")


def clean_confusion_matrix():
    metrics = json.loads((RESULTS / "metrics.json").read_text())
    cm = metrics["test_at_chosen_threshold"]["confusion_matrix"]
    t = metrics["chosen_threshold_from_validation"]
    mat = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
    fig, ax = plt.subplots(figsize=(4.6, 4.3))
    im = ax.imshow(mat, cmap=plt.cm.Blues, vmin=0)
    for i in range(2):
        for j in range(2):
            color = "white" if mat[i][j] > 90 else INK_SECONDARY
            ax.text(j, i, str(mat[i][j]), ha="center", va="center", fontsize=22, color=color, fontweight="bold")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["No", "Yes"]); ax.set_yticklabels(["No", "Yes"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion matrix — test set (t={t:.2f})")
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    save(fig, OUT / "confusion_matrix_clean.png")


def threshold_tradeoff():
    df = pd.read_csv(RESULTS / "validation_threshold_scan.csv")
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.plot(df["threshold"], df["precision_yes"], color=CATEGORICAL[0], linewidth=2.2, label="Precision (Yes)")
    ax.plot(df["threshold"], df["recall_yes"], color=CATEGORICAL[1], linewidth=2.2, label="Recall (Yes)")
    ax.plot(df["threshold"], df["f1_yes"], color=CATEGORICAL[2], linewidth=2.2, linestyle="--", label="F1 (Yes)")
    chosen = 0.35
    ax.axvline(chosen, color=INK_SECONDARY, linestyle=":", linewidth=1.5)
    ax.text(chosen + 0.01, 0.95, "chosen t = 0.35", fontsize=9.5, color=INK_SECONDARY)
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Score (validation set)")
    ax.set_title("Threshold selection on the validation set")
    ax.legend(loc="center right")
    ax.set_ylim(0, 1.05)
    save(fig, OUT / "threshold_tradeoff.png")


def main():
    apply_style()
    OUT.mkdir(parents=True, exist_ok=True)
    clean_feature_importance()
    clean_permutation_importance()
    tuning_comparison()
    weighting_comparison()
    clean_confusion_matrix()
    threshold_tradeoff()
    print(f"Deck charts written to {OUT.resolve()}")


if __name__ == "__main__":
    main()
