"""CSV loading and schema validation."""
import pandas as pd
from src.config import ID_HINTS, TARGET_HINTS

def load_csv(file) -> pd.DataFrame:
    df = pd.read_csv(file)
    if df.empty:
        raise ValueError("The uploaded CSV has no rows.")
    df.columns = [str(c).strip() for c in df.columns]
    return df

def detect_target(columns):
    for col in columns:
        if any(h in col.lower() for h in TARGET_HINTS):
            return col
    return columns[-1] if columns else None

def detect_id(columns):
    for col in columns:
        name = col.lower().replace(" ", "")
        if name in ID_HINTS or name.endswith("_id"):
            return col
    return None

def numeric_feature_columns(df, target, id_column=None):
    excluded = {target, id_column}
    return [
        c for c in df.columns
        if c not in excluded and pd.to_numeric(df[c], errors="coerce").notna().sum() > 0
        and pd.to_numeric(df[c], errors="coerce").notna().mean() >= 0.80
    ]
