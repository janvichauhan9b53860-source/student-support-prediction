"""Data cleaning and target encoding."""
import pandas as pd
from src.config import POSITIVE_VALUES, NEGATIVE_VALUES

def encode_target(series: pd.Series) -> pd.Series:
    def convert(value):
        key = str(value).strip().lower()
        if key in POSITIVE_VALUES: return 1
        if key in NEGATIVE_VALUES: return 0
        if key in {"1.0"}: return 1
        if key in {"0.0"}: return 0
        return None
    encoded = series.map(convert)
    return encoded

def clean_training_data(df, target, features, id_column=None):
    work = df.copy()
    before = len(work)
    if id_column:
        work = work.drop_duplicates(subset=[id_column], keep="first")
    else:
        work = work.drop_duplicates(keep="first")
    duplicate_count = before - len(work)
    y = encode_target(work[target])
    valid = y.notna()
    dropped_target = int((~valid).sum())
    work = work.loc[valid].copy()
    y = y.loc[valid].astype(int)
    X = work[features].copy()
    for col in features:
        X[col] = pd.to_numeric(X[col], errors="coerce")
        # Preserve the original workflow's 0–100 cap for percentage/score columns.
        if any(token in col.lower() for token in ("pct", "percent", "score", "marks")):
            X[col] = X[col].clip(0, 100)
    if y.nunique() != 2:
        raise ValueError("Target must contain both classes (Yes/No or 1/0).")
    return X, y, {
        "rows_before": int(before), "rows_after": int(len(work)),
        "duplicates_removed": int(duplicate_count),
        "rows_with_unknown_target_removed": dropped_target,
        "missing_feature_cells": int(X.isna().sum().sum()),
    }
