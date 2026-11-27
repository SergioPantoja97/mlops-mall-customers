import matplotlib

matplotlib.use("Agg")

import mlflow
import mlflow.sklearn
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    EXPERIMENT_NAME,
    FIGURES_DIR,
    METRICS_DIR,
    MLFLOW_TRACKING_URI,
    RANDOM_STATE,
    SEGMENTED_DATA_PATH,
    TEST_SIZE,
)
from src.features import FEATURE_COLUMNS


def load_segmented_data() -> pd.DataFrame:
    if not SEGMENTED_DATA_PATH.exists():
        raise FileNotFoundError(
            "No existe el dataset segmentado. Ejecuta primero: python -m src.clustering"
        )
    return pd.read_csv(SEGMENTED_DATA_PATH)


def train_models() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    df = load_segmented_data()
    X = df[FEATURE_COLUMNS]
    y = df["customer_segment"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    models = {
        "logistic_regression": LogisticRegression(max_iter=500, random_state=RANDOM_STATE),
        "random_forest": RandomForestClassifier(
            n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "gradient_boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
    }

    for name, estimator in models.items():
        with mlflow.start_run(run_name=name):
            pipeline = Pipeline([("scaler", StandardScaler()), ("model", estimator)])
            pipeline.fit(X_train, y_train)
            predictions = pipeline.predict(X_test)
            metrics = {
                "accuracy": accuracy_score(y_test, predictions),
                "precision_weighted": precision_score(
                    y_test, predictions, average="weighted", zero_division=0
                ),
                "recall_weighted": recall_score(
                    y_test, predictions, average="weighted", zero_division=0
                ),
                "f1_weighted": f1_score(
                    y_test, predictions, average="weighted", zero_division=0
                ),
            }
            mlflow.log_param("model_name", name)
            mlflow.log_param("n_clusters", int(y.nunique()))
            mlflow.log_metrics(metrics)

            report_path = METRICS_DIR / f"classification_report_{name}.csv"
            pd.DataFrame(
                classification_report(
                    y_test, predictions, zero_division=0, output_dict=True
                )
            ).transpose().to_csv(report_path)
            mlflow.log_artifact(str(report_path), artifact_path="metrics")

            import matplotlib.pyplot as plt

            figure, axis = plt.subplots(figsize=(7, 5))
            sns.heatmap(
                confusion_matrix(y_test, predictions), annot=True, fmt="d", cmap="Blues", ax=axis
            )
            axis.set(title=f"Matriz de confusion - {name}", xlabel="Prediccion", ylabel="Real")
            figure.tight_layout()
            figure_path = FIGURES_DIR / f"confusion_matrix_{name}.png"
            figure.savefig(figure_path)
            plt.close(figure)
            mlflow.log_artifact(str(figure_path), artifact_path="figures")

            mlflow.sklearn.log_model(
                sk_model=pipeline,
                artifact_path="model",
                input_example=X_test.head(3),
                # The tree models are generated locally by this training code.
                skops_trusted_types=(
                    ["sklearn.tree._tree.Tree"]
                    if name in {"random_forest", "gradient_boosting"}
                    else None
                ),
            )
            print(f"{name}: accuracy={metrics['accuracy']:.3f}, f1={metrics['f1_weighted']:.3f}")


if __name__ == "__main__":
    train_models()
