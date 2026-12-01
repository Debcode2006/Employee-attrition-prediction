"""Visual EDA charts for the presentation deck. Exports PNGs to
reports/figures/eda/ using the shared style in scripts/viz_style.py, so every
chart in the deck reads as one consistent set.

Run from the project root:
    python scripts/eda_plots.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from viz_style import CATEGORICAL, TARGET_COLORS, DIVERGING_BLUE_RED, INK_SECONDARY, apply_style, save

SOURCE = Path("data/raw/HR_Employee_Attrition.csv")
OUT = Path("reports/figures/eda")
TARGET = "Attrition"

# Categorical drivers worth a presentation slide, picked from reports/eda/
# attrition-rate tables (clear, non-trivial separation between groups).
CATEGORICAL_DRIVERS = ["OverTime", "JobRole", "MaritalStatus", "StockOptionLevel", "BusinessTravel", "Department"]
NUMERIC_DISTRIBUTIONS = ["Age", "MonthlyIncome", "TotalWorkingYears", "YearsAtCompany"]


def plot_target_balance(data: pd.DataFrame) -> None:
    counts = data[TARGET].value_counts().reindex(["No", "Yes"])
    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(counts.index, counts.values, color=[TARGET_COLORS[c] for c in counts.index], width=0.55)
    for bar, count in zip(bars, counts.values):
        pct = count / counts.sum() * 100
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 15,
                 f"{count}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=10, color=INK_SECONDARY)
    ax.set_title("Target balance: Attrition")
    ax.set_ylabel("Employees")
    ax.set_ylim(0, counts.max() * 1.2)
    save(fig, OUT / "target_balance.png")


def plot_categorical_driver(data: pd.DataFrame, column: str) -> None:
    rates = (
        data.groupby(column)[TARGET]
        .apply(lambda s: (s == "Yes").mean() * 100)
        .sort_values(ascending=True)
    )
    overall = (data[TARGET] == "Yes").mean() * 100
    fig, ax = plt.subplots(figsize=(6, max(3, 0.5 * len(rates) + 1)))
    bars = ax.barh(rates.index.astype(str), rates.values, color=CATEGORICAL[0], height=0.6)
    for bar, value in zip(bars, rates.values):
        ax.text(value + 0.8, bar.get_y() + bar.get_height() / 2, f"{value:.1f}%",
                 va="center", fontsize=9, color=INK_SECONDARY)
    ax.axvline(overall, color=CATEGORICAL[1], linestyle="--", linewidth=1.5)
    ax.text(overall, -0.9, f"overall {overall:.1f}%", color=CATEGORICAL[1], fontsize=8.5,
             ha="center", va="top")
    ax.set_xlabel("Attrition rate (%)")
    ax.set_title(f"Attrition rate by {column}")
    ax.set_ylim(-1.6, len(rates) - 0.4)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    save(fig, OUT / f"attrition_rate_by_{column}.png")


def plot_numeric_distribution(data: pd.DataFrame, column: str) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for label in ["No", "Yes"]:
        subset = data.loc[data[TARGET] == label, column]
        ax.hist(subset, bins=20, density=True, alpha=0.55, color=TARGET_COLORS[label], label=label)
    ax.set_title(f"{column} distribution by Attrition")
    ax.set_xlabel(column)
    ax.set_ylabel("Density")
    ax.legend(title="Attrition")
    save(fig, OUT / f"distribution_{column}.png")


def plot_target_correlation(data: pd.DataFrame) -> None:
    y = data[TARGET].map({"No": 0, "Yes": 1})
    numeric = data.select_dtypes(include="number").drop(columns=["EmployeeCount", "StandardHours"], errors="ignore")
    corr = numeric.assign(_y=y).corr()["_y"].drop("_y").drop("EmployeeNumber", errors="ignore")
    corr = corr.reindex(corr.abs().sort_values(ascending=True).index)
    colors = [DIVERGING_BLUE_RED(0.15) if v < 0 else DIVERGING_BLUE_RED(0.85) for v in corr.values]
    fig, ax = plt.subplots(figsize=(6, 7))
    ax.barh(corr.index, corr.values, color=colors, height=0.65)
    ax.axvline(0, color="#c2c2c2", linewidth=1)
    ax.set_title("Numeric feature correlation with Attrition")
    ax.set_xlabel("Correlation (point-biserial)")
    ax.grid(axis="y", visible=False)
    save(fig, OUT / "numeric_target_correlation.png")


def plot_correlation_heatmap(data: pd.DataFrame) -> None:
    numeric = data.select_dtypes(include="number").drop(
        columns=["EmployeeCount", "StandardHours", "EmployeeNumber"], errors="ignore"
    )
    corr = numeric.corr()
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(corr.values, cmap=DIVERGING_BLUE_RED, vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(corr.columns)))
    ax.set_yticklabels(corr.columns, fontsize=7)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Correlation")
    ax.set_title("Numeric feature correlation matrix")
    save(fig, OUT / "numeric_correlation_heatmap.png")


def main() -> None:
    apply_style()
    data = pd.read_csv(SOURCE)
    OUT.mkdir(parents=True, exist_ok=True)

    plot_target_balance(data)
    for column in CATEGORICAL_DRIVERS:
        plot_categorical_driver(data, column)
    for column in NUMERIC_DISTRIBUTIONS:
        plot_numeric_distribution(data, column)
    plot_target_correlation(data)
    plot_correlation_heatmap(data)

    print(f"EDA charts written to {OUT.resolve()}")


if __name__ == "__main__":
    main()
