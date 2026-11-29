import numpy as np
import pandas as pd
import pytest

from models.clustering import run_kmeans
from utils.data_loader import load_default


def test_three_clusters_with_all_models_assigned():
    df = load_default()
    r = run_kmeans(df)
    assert set(r.data["Category"]) == {"Budget", "Mid-Range", "Premium"}
    assert r.data["Category"].notna().all() and len(r.data) == len(df)
    assert r.data["Cluster"].nunique() == 3


def test_labels_follow_centroid_prices_not_cluster_numbers():
    r = run_kmeans(load_default())
    c = r.centroids.set_index("Category")["Avg_Combined_Price"]
    assert c["Budget"] < c["Mid-Range"] < c["Premium"]
    # each model's category must match the mean combined price of its own group
    means = r.data.groupby("Category")["Combined_Price"].mean()
    assert means["Budget"] < means["Mid-Range"] < means["Premium"]


def test_obvious_cases():
    r = run_kmeans(load_default()).data.set_index("Model_Name")["Category"]
    assert r["GPT-6 Luna"] == "Budget" and r["Claude Haiku 5.5"] == "Budget"
    assert r["GPT-6.2 Astra"] == "Premium"


def test_result_independent_of_row_order():
    df = load_default()
    a = run_kmeans(df).data.set_index("Model_Name")["Category"]
    b = run_kmeans(df.sample(frac=1, random_state=1).reset_index(drop=True)).data.set_index("Model_Name")["Category"]
    assert (a.sort_index() == b.reindex(a.index).sort_index()).all()


def test_reproducible():
    df = load_default()
    assert (run_kmeans(df).data["Cluster"].values == run_kmeans(df).data["Cluster"].values).all()


def test_dynamic_with_new_data():
    rows = [(f"M{i}", p, p * 4) for i, p in enumerate([0.1, 0.2, 0.15, 10, 11, 12, 50, 52, 55])]
    df = pd.DataFrame({"Provider": "X", "Model_Name": [r[0] for r in rows],
                       "Input_Price_Per_1M_Tokens": [r[1] for r in rows],
                       "Output_Price_Per_1M_Tokens": [r[2] for r in rows]})
    out = run_kmeans(df).data.set_index("Model_Name")["Category"]
    assert set(out[["M0", "M1", "M2"]]) == {"Budget"}
    assert set(out[["M3", "M4", "M5"]]) == {"Mid-Range"}
    assert set(out[["M6", "M7", "M8"]]) == {"Premium"}


def test_too_few_models():
    df = load_default().head(2)
    with pytest.raises(ValueError):
        run_kmeans(df)


def test_identical_prices_rejected():
    df = load_default().head(5).copy()
    df["Input_Price_Per_1M_Tokens"] = 1.0
    df["Output_Price_Per_1M_Tokens"] = 2.0
    with pytest.raises(ValueError):
        run_kmeans(df)
