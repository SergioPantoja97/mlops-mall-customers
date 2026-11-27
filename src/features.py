import pandas as pd
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS = ["gender", "age", "annual_income_k", "spending_score"]


def get_features(df: pd.DataFrame) -> pd.DataFrame:
    missing = [column for column in FEATURE_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Faltan variables predictoras: {missing}")
    return df[FEATURE_COLUMNS].copy()


def scale_features(X: pd.DataFrame):
    scaler = StandardScaler()
    return scaler.fit_transform(X), scaler
