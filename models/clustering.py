"""METHOD 1 - K-Means clustering (Lab Practical 2).

Idea: group AI models that have similar prices. Each model is a point
(input price, output price). K-Means finds 3 groups; we then name the groups
Budget / Mid-Range / Premium by comparing the groups' average combined price.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

IN_COL = "Input_Price_Per_1M_Tokens"
OUT_COL = "Output_Price_Per_1M_Tokens"
LABELS = ["Budget", "Mid-Range", "Premium"]  # cheapest -> most expensive centroid
N_CLUSTERS = 3


@dataclass
class ClusterResult:
    data: pd.DataFrame        # input df + Cluster, Category, Combined_Price, distances
    centroids: pd.DataFrame   # one row per category, centroids in USD (original units)
    inertia: float
    scaler_mean: np.ndarray
    scaler_std: np.ndarray


def run_kmeans(df: pd.DataFrame) -> ClusterResult:
    """Cluster models on (input price, output price) into 3 groups."""
    points = df[[IN_COL, OUT_COL]].astype(float)
    if len(points) < N_CLUSTERS:
        raise ValueError(f"K-Means needs at least {N_CLUSTERS} models; found {len(points)}.")
    if len(points.drop_duplicates()) < N_CLUSTERS:
        raise ValueError(f"K-Means needs at least {N_CLUSTERS} models with different prices.")

    # 1) StandardScaler: put both features on the same scale (mean 0, std 1)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(points)

    # 2) KMeans with the settings required by the practical
    km = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init=10)
    cluster_ids = km.fit_predict(X_scaled)

    # 3) Convert centroids back to dollars so they can be interpreted
    centers = scaler.inverse_transform(km.cluster_centers_)
    centroid_df = pd.DataFrame(centers, columns=["Avg_Input_Price", "Avg_Output_Price"])
    centroid_df["Cluster"] = range(N_CLUSTERS)
    centroid_df["Avg_Combined_Price"] = centroid_df["Avg_Input_Price"] + centroid_df["Avg_Output_Price"]
    centroid_df["Models"] = [int((cluster_ids == k).sum()) for k in range(N_CLUSTERS)]

    # 4) Name clusters by centroid price (NOT by cluster number, which is arbitrary)
    centroid_df = centroid_df.sort_values("Avg_Combined_Price").reset_index(drop=True)
    centroid_df["Category"] = LABELS
    label_of = dict(zip(centroid_df["Cluster"], centroid_df["Category"]))

    out = df.copy().reset_index(drop=True)
    out["Cluster"] = cluster_ids
    out["Category"] = out["Cluster"].map(label_of)
    out["Combined_Price"] = out[IN_COL] + out[OUT_COL]

    # Distance (in scaled space) from each model to each category's centroid
    dists = np.linalg.norm(X_scaled[:, None, :] - km.cluster_centers_[None, :, :], axis=2)
    for k, cat in label_of.items():
        out[f"Dist_{cat}"] = dists[:, k]

    return ClusterResult(
        data=out,
        centroids=centroid_df[["Category", "Cluster", "Models", "Avg_Input_Price",
                               "Avg_Output_Price", "Avg_Combined_Price"]],
        inertia=float(km.inertia_),
        scaler_mean=scaler.mean_,
        scaler_std=scaler.scale_,
    )


def explain_model(row: pd.Series, result: ClusterResult) -> str:
    """Plain-English reason why a model landed in its category."""
    c = result.centroids.set_index("Category")
    cat = row["Category"]
    return (
        f"{row['Model_Name']} costs ${row[IN_COL]:,.2f} input / ${row[OUT_COL]:,.2f} output "
        f"(combined ${row['Combined_Price']:,.2f}). It is closest to the {cat} centroid "
        f"(avg ${c.loc[cat, 'Avg_Input_Price']:,.2f} in / ${c.loc[cat, 'Avg_Output_Price']:,.2f} out)."
    )
