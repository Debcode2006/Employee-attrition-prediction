"""Additional candidate feature tables, building on scripts/feature_variants.py.
Covers two common angles not in the v1 candidates: a satisfaction/engagement
composite index with job-hopping and promotion-stagnation ratios, and a
multicollinearity-reduced variant for the classic (non-regularized-by-default)
sklearn GradientBoostingClassifier.

Run from the project root:
    python scripts/feature_variants_v2.py

Exports feature tables only; no estimator is fitted. One-hot levels are
learned on the full file for inspection convenience -- fit encoders per
training fold in real evaluation.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

SOURCE = Path("data/raw/HR_Employee_Attrition.csv")
OUT = Path("data/processed/feature_variants")
TARGET = "Attrition"
DROP = ["EmployeeNumber", "EmployeeCount", "StandardHours", "Over18"]
NOMINAL = ["BusinessTravel", "Department", "EducationField", "Gender", "JobRole", "MaritalStatus", "OverTime"]

# From reports/eda/numeric_multicollinearity_pairs.csv: keep the member of each
# highly-correlated (>=0.6) pair that correlates more strongly with the target
# (reports/eda/numeric_target_correlation.csv), drop the redundant partner.
REDUNDANT_TO_DROP = [
    "MonthlyIncome",        # 0.95 with JobLevel; JobLevel correlates slightly more with target
    "TotalWorkingYears",    # 0.78/0.77/0.68 with JobLevel/MonthlyIncome/Age; Age kept as simplest proxy
    "PerformanceRating",    # 0.77 with PercentSalaryHike; rating is low-variance (mostly 3s)
    "YearsWithCurrManager",  # 0.77/0.71 with YearsAtCompany/YearsInCurrentRole
    "YearsInCurrentRole",   # 0.76 with YearsAtCompany
]


def build_variants(data: pd.DataFrame) -> dict[str, pd.DataFrame]:
    if TARGET not in data:
        raise ValueError(f"Missing target column {TARGET!r}")
    y = data[TARGET].map({"No": 0, "Yes": 1})
    if y.isna().any():
        raise ValueError("Attrition must contain only 'Yes' and 'No'")

    base = data.drop(columns=[TARGET, *DROP], errors="ignore")
    variants: dict[str, pd.DataFrame] = {}

    # Candidate: composite satisfaction/engagement index + ratio features on
    # top of the plain baseline. Keep raw satisfaction columns too so the tree
    # can decide whether the composite adds anything beyond them.
    composite = base.copy()
    satisfaction_cols = ["JobSatisfaction", "EnvironmentSatisfaction", "RelationshipSatisfaction", "WorkLifeBalance"]
    if set(satisfaction_cols).issubset(composite.columns):
        composite["SatisfactionIndex"] = composite[satisfaction_cols].mean(axis=1)
    if {"YearsSinceLastPromotion", "YearsAtCompany"}.issubset(composite.columns):
        composite["PromotionStagnationRatio"] = (
            composite["YearsSinceLastPromotion"] / composite["YearsAtCompany"].where(composite["YearsAtCompany"] > 0)
        ).fillna(0)
    if {"NumCompaniesWorked", "TotalWorkingYears"}.issubset(composite.columns):
        composite["JobHoppingRate"] = (
            composite["NumCompaniesWorked"] / composite["TotalWorkingYears"].where(composite["TotalWorkingYears"] > 0)
        ).fillna(0)
    encoded_composite = pd.get_dummies(composite, columns=[c for c in NOMINAL if c in composite], dtype="int8")
    variants["composite_ratios_onehot"] = encoded_composite

    # Candidate: baseline one-hot with the most redundant half of each highly
    # correlated numeric pair removed, to see whether trimming collinearity
    # changes classic GBM accuracy or just feature-importance readability.
    reduced = base.drop(columns=[c for c in REDUNDANT_TO_DROP if c in base.columns], errors="ignore")
    encoded_reduced = pd.get_dummies(reduced, columns=[c for c in NOMINAL if c in reduced], dtype="int8")
    variants["multicollinearity_reduced_onehot"] = encoded_reduced

    for name, features in variants.items():
        if features.columns.duplicated().any():
            raise ValueError(f"Duplicate feature names in {name}")
        if TARGET in features:
            raise ValueError(f"Target leaked into {name}")
    return {name: features.assign(Attrition=y) for name, features in variants.items()}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    variants = build_variants(pd.read_csv(SOURCE))
    for name, frame in variants.items():
        frame.to_csv(OUT / f"{name}.csv", index=False)
        print(f"{name}: {frame.shape[0]} rows, {frame.shape[1] - 1} features -> {OUT / f'{name}.csv'}")


if __name__ == "__main__":
    main()
