"""Exploratory data analysis helpers."""
import pandas as pd

def build_eda_report(df: pd.DataFrame, target: str) -> dict:
    numeric = df.select_dtypes(include="number")
    summary = numeric.describe().T.reset_index().rename(columns={"index": "feature"})
    missing = df.isna().sum().rename("missing").reset_index().rename(columns={"index": "column"})
    duplicate_rows = int(df.duplicated().sum())
    class_counts = df[target].astype(str).value_counts(dropna=False).to_dict()
    corr = numeric.corr().round(3) if len(numeric.columns) else pd.DataFrame()
    return {
        "rows": int(df.shape[0]), "columns": int(df.shape[1]),
        "column_types": {c: str(t) for c, t in df.dtypes.items()},
        "missing": missing, "duplicate_rows": duplicate_rows,
        "class_counts": class_counts, "numeric_summary": summary,
        "correlation": corr,
    }
