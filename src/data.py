import pandas as pd

from src.config import PROCESSED_DATA_PATH, RAW_DATA_PATH


def load_raw_data() -> pd.DataFrame:
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"No se encontro {RAW_DATA_PATH}. Coloca Mall_Customers.csv en data/raw/."
        )
    return pd.read_csv(RAW_DATA_PATH)


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    cleaned.columns = (
        cleaned.columns.str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
        .str.replace("(", "", regex=False)
        .str.replace(")", "", regex=False)
        .str.replace("-", "_", regex=False)
        .str.replace("$", "", regex=False)
    )
    return cleaned


def preprocess_data() -> pd.DataFrame:
    df = clean_column_names(load_raw_data())
    df = df.rename(
        columns={
            "annual_income_k": "annual_income_k",
            "spending_score_1_100": "spending_score",
        }
    )
    df = df.drop(columns=["customerid"], errors="ignore")

    expected_columns = ["gender", "age", "annual_income_k", "spending_score"]
    missing = [column for column in expected_columns if column not in df.columns]
    if missing:
        raise ValueError(f"Faltan columnas requeridas: {missing}. Encontradas: {list(df.columns)}")

    df = df[expected_columns].copy()
    gender = df["gender"].astype("string").str.strip().str.casefold()
    df["gender"] = gender.map({"male": 1, "female": 0})
    if df["gender"].isna().any():
        raise ValueError("La columna gender solo puede contener Male o Female.")

    for column in ["age", "annual_income_k", "spending_score"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    if df.isna().any().any():
        raise ValueError("El dataset contiene valores vacios o no numericos.")
    if not df["spending_score"].between(1, 100).all():
        raise ValueError("spending_score debe estar entre 1 y 100.")
    if (df[["age", "annual_income_k"]] <= 0).any().any():
        raise ValueError("age e annual_income_k deben ser mayores que cero.")

    df[expected_columns] = df[expected_columns].astype("int64")
    PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_DATA_PATH, index=False)
    return df


if __name__ == "__main__":
    processed = preprocess_data()
    print(processed.head())
    print(f"\nDatos procesados: {len(processed)} filas, {len(processed.columns)} columnas")
