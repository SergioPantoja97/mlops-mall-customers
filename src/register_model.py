import mlflow
from mlflow.tracking import MlflowClient

from src.config import EXPERIMENT_NAME, MLFLOW_TRACKING_URI, REGISTERED_MODEL_NAME


def register_best_model() -> str:
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        raise ValueError(f"No existe el experimento {EXPERIMENT_NAME}. Ejecuta primero src.train.")

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["metrics.f1_weighted DESC"],
        max_results=1,
    )
    if not runs:
        raise ValueError("El experimento no contiene ejecuciones entrenadas.")

    best_run = runs[0]
    registered = mlflow.register_model(
        model_uri=f"runs:/{best_run.info.run_id}/model",
        name=REGISTERED_MODEL_NAME,
    )
    client.set_registered_model_alias(
        name=REGISTERED_MODEL_NAME, alias="champion", version=registered.version
    )
    print(
        f"Modelo champion registrado: {REGISTERED_MODEL_NAME} "
        f"version={registered.version}, f1={best_run.data.metrics['f1_weighted']:.3f}"
    )
    return registered.version


if __name__ == "__main__":
    register_best_model()
