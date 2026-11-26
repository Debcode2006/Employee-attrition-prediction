"""Lightweight first-pass EDA for the HR employee attrition CSV.

Run from the project root:
    python scripts/eda.py
    python scripts/eda.py --input HR_Employee_Attrition.csv --out reports/eda

Writes readable CSV summaries; it does not fit a model or alter the source data.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

TARGET = "Attrition"


def analyze(data: pd.DataFrame, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    if TARGET not in data:
        raise ValueError(f"Expected target column {TARGET!r}; found: {list(data.columns)}")

    overview = pd.DataFrame({
        "dtype": data.dtypes.astype(str),
        "missing_count": data.isna().sum(),
        "missing_pct": (data.isna().mean() * 100).round(2),
        "unique_count": data.nunique(dropna=False),
    })
    overview.to_csv(out / "column_overview.csv", index_label="column")

    target_counts = data[TARGET].value_counts(dropna=False).rename_axis(TARGET).to_frame("count")
    target_counts["share_pct"] = (target_counts["count"] / len(data) * 100).round(2)
    target_counts.to_csv(out / "target_balance.csv")

    # Attrition rate is reported as a percentage for every categorical feature.
    categorical = data.select_dtypes(include=["object", "category", "bool"]).columns.drop(TARGET, errors="ignore")
    for column in categorical:
        table = (data.groupby(column, dropna=False)[TARGET]
                 .agg(rows="size", attrition_rate=lambda s: (s == "Yes").mean() * 100)
                 .reset_index())
        table["attrition_rate"] = table["attrition_rate"].round(2)
        table.to_csv(out / f"attrition_by_{column}.csv", index=False)

    numeric = data.select_dtypes(include="number")
    numeric.describe().T.to_csv(out / "numeric_summary.csv", float_format="%.3f")
    # Numeric risk profiles use quantile bins for continuous values and exact
    # values for low-cardinality ratings/counts. Duplicated quantile edges are handled.
    for column in numeric.columns:
        series = numeric[column]
        if series.nunique(dropna=True) > 12:
            group = pd.qcut(series, q=5, duplicates="drop")
        else:
            group = series
        table = (data.assign(_group=group).groupby("_group", observed=True, dropna=False)[TARGET]
                 .agg(rows="size", attrition_rate=lambda s: (s == "Yes").mean() * 100)
                 .reset_index().rename(columns={"_group": column}))
        table["attrition_rate"] = table["attrition_rate"].round(2)
        table.to_csv(out / f"attrition_by_{column}.csv", index=False)

    numeric.corr().to_csv(out / "numeric_correlations.csv", float_format="%.3f")
    findings = [
        f"Rows: {len(data)}",
        f"Columns: {data.shape[1]}",
        f"Duplicate rows: {int(data.duplicated().sum())}",
        "Constant columns: " + ", ".join(data.columns[data.nunique(dropna=False) <= 1]) if (data.nunique(dropna=False) <= 1).any() else "Constant columns: none",
        "Potential unique identifiers: " + ", ".join(data.columns[(data.nunique(dropna=False) == len(data)) & (data.columns != TARGET)]) if ((data.nunique(dropna=False) == len(data)) & (data.columns != TARGET)).any() else "Potential unique identifiers: none",
        "Missing cells: " + str(int(data.isna().sum().sum())),
    ]
    (out / "quick_findings.txt").write_text("\n".join(findings) + "\n", encoding="utf-8")
    print(f"EDA summaries written to {out.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/raw/HR_Employee_Attrition.csv"))
    parser.add_argument("--out", type=Path, default=Path("reports/eda"))
    args = parser.parse_args()
    analyze(pd.read_csv(args.input), args.out)


if __name__ == "__main__":
    main()
