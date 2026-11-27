import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import mlflow
import mlflow.pyfunc
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field
from starlette.responses import Response

from src.config import MLFLOW_TRACKING_URI, MONITORING_DIR, REGISTERED_MODEL_NAME
from src.features import FEATURE_COLUMNS

PREDICTION_COUNT = Counter(
    "mall_customer_predictions",
    "Cantidad total de predicciones de segmentos de clientes",
)
PREDICTION_LATENCY = Histogram(
    "mall_customer_prediction_latency_seconds",
    "Latencia de prediccion del modelo en segundos",
)
SEGMENT_COUNTER = Counter(
    "mall_customer_segment_predictions",
    "Predicciones por segmento de cliente",
    ["segment"],
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    app.state.model = mlflow.pyfunc.load_model(
        f"models:/{REGISTERED_MODEL_NAME}@champion"
    )
    yield


app = FastAPI(title="Mall Customers Classification API", lifespan=lifespan)


class PredictionRequest(BaseModel):
    gender: str
    age: int = Field(ge=18, le=100)
    annual_income_k: int = Field(gt=0)
    spending_score: int = Field(ge=1, le=100)


@app.get("/")
def root():
    return {"message": "Mall Customers API activa"}


@app.get("/health")
def health(request: Request):
    ready = getattr(request.app.state, "model", None) is not None
    return {
        "status": "ready" if ready else "model_unavailable",
        "model": REGISTERED_MODEL_NAME,
        "alias": "champion",
    }


@app.post("/predict")
def predict(payload: PredictionRequest, request: Request):
    model = getattr(request.app.state, "model", None)
    if model is None:
        raise HTTPException(status_code=503, detail="El modelo no esta disponible.")

    gender = payload.gender.strip().casefold()
    if gender not in {"male", "female"}:
        raise HTTPException(status_code=422, detail="gender debe ser Male o Female.")

    input_df = pd.DataFrame(
        [{
            "gender": int(gender == "male"),
            "age": payload.age,
            "annual_income_k": payload.annual_income_k,
            "spending_score": payload.spending_score,
        }],
        columns=FEATURE_COLUMNS,
    )
    started_at = time.perf_counter()
    prediction = int(model.predict(input_df)[0])
    latency = time.perf_counter() - started_at

    PREDICTION_COUNT.inc()
    PREDICTION_LATENCY.observe(latency)
    SEGMENT_COUNTER.labels(segment=str(prediction)).inc()

    MONITORING_DIR.mkdir(parents=True, exist_ok=True)
    log_path = MONITORING_DIR / "api_predictions_log.csv"
    row = input_df.copy()
    row["customer_segment"] = prediction
    row["latency_seconds"] = latency
    row["timestamp"] = datetime.now(timezone.utc).isoformat()
    row.to_csv(log_path, mode="a", header=not log_path.exists(), index=False)

    return {
        "customer_segment": prediction,
        "message": f"El cliente pertenece al segmento {prediction}.",
        "latency_seconds": latency,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
