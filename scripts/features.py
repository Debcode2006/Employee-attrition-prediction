"""Shared feature loading, engineering, and preprocessing for this project.

Centralizing this is what fixes the earlier leakage bug: feature tables used
to be one-hot encoded on the full file before any split
(data/processed/feature_variants/*.csv). Encoding now happens inside an
sklearn ColumnTransformer that is only ever fit on the training split, via
build_preprocessor() + a Pipeline in scripts/train.py / scripts/benchmark.py.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SOURCE = Path("data/raw/HR_Employee_Attrition.csv")
TARGET = "Attrition"
DROP = ["EmployeeNumber", "EmployeeCount", "StandardHours", "Over18"]
NOMINAL = ["BusinessTravel", "Department", "EducationField", "Gender", "JobRole", "MaritalStatus", "OverTime"]


def load_raw() -> tuple[pd.DataFrame, pd.Series]:
    """Read the source CSV, drop the id/constant columns, and split off the
    target as 0/1. Returns features un-encoded -- encoding happens per split
    inside the modeling pipeline, never here."""
    data = pd.read_csv(SOURCE)
    if TARGET not in data:
        raise ValueError(f"Missing target column {TARGET!r}")
    y = data[TARGET].map({"No": 0, "Yes": 1})
    if y.isna().any():
        raise ValueError("Attrition must contain only 'Yes' and 'No'")
    X = data.drop(columns=[TARGET, *DROP], errors="ignore")
    return X, y


def add_composite_ratios(X: pd.DataFrame) -> pd.DataFrame:
    """Satisfaction index + promotion-stagnation + job-hopping ratios, on top
    of the raw columns (kept so the model can decide if they add anything).
    Pure row-wise arithmetic on already-observed columns -- safe to compute
    before the split, unlike encoding, since it uses no cross-row statistic."""
    X = X.copy()
    satisfaction_cols = ["JobSatisfaction", "EnvironmentSatisfaction", "RelationshipSatisfaction", "WorkLifeBalance"]
    if set(satisfaction_cols).issubset(X.columns):
        X["SatisfactionIndex"] = X[satisfaction_cols].mean(axis=1)
    if {"YearsSinceLastPromotion", "YearsAtCompany"}.issubset(X.columns):
        X["PromotionStagnationRatio"] = (
            X["YearsSinceLastPromotion"] / X["YearsAtCompany"].where(X["YearsAtCompany"] > 0)
        ).fillna(0)
    if {"NumCompaniesWorked", "TotalWorkingYears"}.issubset(X.columns):
        X["JobHoppingRate"] = (
            X["NumCompaniesWorked"] / X["TotalWorkingYears"].where(X["TotalWorkingYears"] > 0)
        ).fillna(0)
    return X


def build_preprocessor(X: pd.DataFrame, scale_numeric: bool = False) -> ColumnTransformer:
    """ColumnTransformer that one-hot encodes nominal columns and leaves
    numeric columns as-is (or scales them, for linear models). Fit this only
    on X_train inside a Pipeline -- never on the full dataset."""
    nominal = [c for c in NOMINAL if c in X.columns]
    numeric = [c for c in X.columns if c not in nominal]
    numeric_transform = StandardScaler() if scale_numeric else "passthrough"
    return ColumnTransformer(
        transformers=[
            ("nominal", OneHotEncoder(handle_unknown="ignore"), nominal),
            ("numeric", numeric_transform, numeric),
        ]
    )


def get_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    return list(preprocessor.get_feature_names_out())
