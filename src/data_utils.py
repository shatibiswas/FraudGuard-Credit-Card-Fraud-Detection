
import pandas as pd
from .config import FEATURE_COLUMNS, TARGET

def load_dataset(path):
    df = pd.read_csv(path)
    missing = sorted(set(FEATURE_COLUMNS + [TARGET]) - set(df.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    df = df[FEATURE_COLUMNS + [TARGET]].copy()
    if df.isna().any().any():
        raise ValueError("Missing values found. Resolve them before training.")
    if not set(df[TARGET].unique()).issubset({0, 1}):
        raise ValueError("Class must contain only 0 (legitimate) and 1 (fraud).")
    df[TARGET] = df[TARGET].astype(int)
    return df

def validate_prediction_frame(df):
    missing = sorted(set(FEATURE_COLUMNS) - set(df.columns))
    if missing:
        raise ValueError(f"Missing required features: {missing}")
    frame = df[FEATURE_COLUMNS].copy()
    if frame.isna().any().any():
        raise ValueError("Input contains missing values.")
    for col in FEATURE_COLUMNS:
        frame[col] = pd.to_numeric(frame[col], errors="raise")
    return frame
