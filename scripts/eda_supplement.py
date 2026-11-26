"""Supplementary EDA on top of scripts/eda.py: target-correlation ranking and
multicollinearity pairs, to inform feature selection for a classic sklearn
GradientBoostingClassifier (which has no native categorical/feature-selection
handling of its own).

Run from the project root:
    python scripts/eda_supplement.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SOURCE = Path("data/raw/HR_Employee_Attrition.csv")
OUT = Path("reports/eda")
TARGET = "Attrition"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(SOURCE)
    y = data[TARGET].map({"No": 0, "Yes": 1})
    numeric = data.select_dtypes(include="number")

    # Correlation of each numeric column with the binary target.
    target_corr = numeric.assign(_y=y).corr()["_y"].drop("_y").sort_values(key=abs, ascending=False)
    target_corr.round(3).to_frame("corr_with_attrition").to_csv(OUT / "numeric_target_correlation.csv")

    # Multicollinearity: numeric pairs with |corr| > 0.6, excluding the target.
    corr = numeric.corr().abs()
    mask = np.triu(np.ones(corr.shape, dtype=bool), k=1)
    pairs = corr.where(mask).stack()
    rows = [
        (a, b, round(float(value), 3))
        for (a, b), value in pairs.items()
        if value >= 0.6
    ]
    pd.DataFrame(rows, columns=["feature_a", "feature_b", "abs_corr"]).sort_values(
        "abs_corr", ascending=False
    ).to_csv(OUT / "numeric_multicollinearity_pairs.csv", index=False)

    print(f"Wrote numeric_target_correlation.csv and numeric_multicollinearity_pairs.csv to {OUT.resolve()}")


if __name__ == "__main__":
    main()
