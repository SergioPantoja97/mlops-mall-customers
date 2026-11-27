import mlflow
import mlflow.pyfunc
import pandas as pd

from src.config import MLFLOW_TRACKING_URI, REGISTERED_MODEL_NAME
from src.features import FEATURE_COLUMNS


def load_model():
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    return mlflow.pyfunc.load_model(f"models:/{REGISTERED_MODEL_NAME}@champion")


def predict_customer(gender: str, age: int, annual_income_k: int, spending_score: int) -> int:
    model = load_model()
    row = pd.DataFrame(
        [{
            "gender": 1 if gender.strip().casefold() == "male" else 0,
            "age": age,
            "annual_income_k": annual_income_k,
            "spending_score": spending_score,
        }],
        columns=FEATURE_COLUMNS,
    )
    return int(model.predict(row)[0])


if __name__ == "__main__":
    segment = predict_customer("Male", 35, 120, 50)
    print(f"Segmento predicho: {segment}")
