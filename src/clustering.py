import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from src.config import (
    FIGURES_DIR,
    METRICS_DIR,
    N_CLUSTERS,
    RANDOM_STATE,
    SEGMENTED_DATA_PATH,
)
from src.data import preprocess_data
from src.features import get_features, scale_features


def create_customer_segments() -> pd.DataFrame:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    df = preprocess_data()
    X = get_features(df)
    X_scaled, scaler = scale_features(X)

    cluster_range = range(2, min(9, len(df)))
    inertias = []
    silhouette_scores = []
    for k in cluster_range:
        model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = model.fit_predict(X_scaled)
        inertias.append(model.inertia_)
        silhouette_scores.append(silhouette_score(X_scaled, labels))

    for scores, title, ylabel, filename in [
        (inertias, "Metodo del codo", "Inercia", "elbow_method.png"),
        (silhouette_scores, "Silhouette por numero de clusters", "Silhouette score", "silhouette_scores.png"),
    ]:
        plt.figure(figsize=(8, 5))
        plt.plot(list(cluster_range), scores, marker="o")
        plt.title(title)
        plt.xlabel("Numero de clusters")
        plt.ylabel(ylabel)
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / filename)
        plt.close()

    kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=RANDOM_STATE, n_init=10)
    df["customer_segment"] = kmeans.fit_predict(X_scaled)
    components = PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(X_scaled)
    df["pca_1"] = components[:, 0]
    df["pca_2"] = components[:, 1]

    plt.figure(figsize=(8, 6))
    sns.scatterplot(data=df, x="pca_1", y="pca_2", hue="customer_segment", palette="Set2")
    plt.title("Segmentos de clientes (PCA)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "customer_segments_pca.png")
    plt.close()

    summary = (
        df.groupby("customer_segment")
        .agg(
            age=("age", "mean"),
            annual_income_k=("annual_income_k", "mean"),
            spending_score=("spending_score", "mean"),
            female_share=("gender", lambda values: 1 - values.mean()),
            customers=("gender", "size"),
        )
        .reset_index()
    )
    summary.to_csv(METRICS_DIR / "segment_summary.csv", index=False)
    df.to_csv(SEGMENTED_DATA_PATH, index=False)
    print(f"Segmentos guardados en: {SEGMENTED_DATA_PATH}")
    print(summary.to_string(index=False))
    print("Nota: los IDs numericos de KMeans no son categorias comerciales estables.")
    return df


if __name__ == "__main__":
    create_customer_segments()
