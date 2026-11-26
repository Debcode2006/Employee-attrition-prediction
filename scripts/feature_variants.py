"""Build candidate feature tables for later gradient-boosting comparisons.

Run from the project root:
    python scripts/feature_variants.py

Exports feature tables only; no estimator is fitted and no target is included
in the features. Categorical one-hot levels are learned on this full dataset,
so for proper evaluation move encoding into a train-fold-fitted pipeline.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

SOURCE = Path("data/raw/HR_Employee_Attrition.csv")
OUT = Path("data/processed/feature_variants")
TARGET = "Attrition"
DROP = ["EmployeeNumber", "EmployeeCount", "StandardHours", "Over18"]
NOMINAL = ["BusinessTravel", "Department", "EducationField", "Gender", "JobRole", "MaritalStatus", "OverTime"]


def build_variants(data: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Return baseline and modestly engineered, one-hot encoded candidates."""
    if TARGET not in data:
        raise ValueError(f"Missing target column {TARGET!r}")
    y = data[TARGET].map({"No": 0, "Yes": 1})
    if y.isna().any():
        raise ValueError("Attrition must contain only 'Yes' and 'No'")

    base = data.drop(columns=[TARGET, *DROP], errors="ignore")
    encoded = pd.get_dummies(base, columns=[c for c in NOMINAL if c in base], dtype="int8")
    variants = {"baseline_onehot": encoded.copy()}

    engineered = base.copy()
    # Simple, interpretable tenure context. Keep raw fields as well so the tree
    # can decide whether these summaries add value.
    if {"YearsAtCompany", "TotalWorkingYears"}.issubset(engineered.columns):
        engineered["CareerYearsBeforeCompany"] = (engineered["TotalWorkingYears"] - engineered["YearsAtCompany"]).clip(lower=0)
        engineered["CompanyTenureShare"] = (
            engineered["YearsAtCompany"] / engineered["TotalWorkingYears"].where(engineered["TotalWorkingYears"] > 0)
        ).fillna(0)
    if {"YearsAtCompany", "YearsInCurrentRole"}.issubset(engineered.columns):
        engineered["YearsAtCompanyOutsideCurrentRole"] = (
            engineered["YearsAtCompany"] - engineered["YearsInCurrentRole"]
        ).clip(lower=0)
    if {"YearsAtCompany", "YearsWithCurrManager"}.issubset(engineered.columns):
        engineered["YearsAtCompanyWithOtherManagers"] = (
            engineered["YearsAtCompany"] - engineered["YearsWithCurrManager"]
        ).clip(lower=0)
    encoded_engineered = pd.get_dummies(engineered, columns=[c for c in NOMINAL if c in engineered], dtype="int8")
    variants["tenure_engineered_onehot"] = encoded_engineered

    # Variant for models/workflows that retain low-cardinality nominal codes;
    # compare only as a candidate because arbitrary code ordering can mislead.
    ordinal = base.copy()
    for column in NOMINAL:
        if column in ordinal:
            ordinal[column] = ordinal[column].astype("category").cat.codes.astype("int16")
    variants["nominal_integer_codes"] = ordinal
    for name, features in variants.items():
        if features.columns.duplicated().any():
            raise ValueError(f"Duplicate feature names in {name}")
        if TARGET in features:
            raise ValueError(f"Target leaked into {name}")
    # Attach target consistently at export time only.
    return {name: features.assign(Attrition=y) for name, features in variants.items()}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    variants = build_variants(pd.read_csv(SOURCE))
    for name, frame in variants.items():
        frame.to_csv(OUT / f"{name}.csv", index=False)
        print(f"{name}: {frame.shape[0]} rows, {frame.shape[1] - 1} features -> {OUT / f'{name}.csv'}")


if __name__ == "__main__":
    main()
