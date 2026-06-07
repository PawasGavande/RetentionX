"""
RetentionX — Module 3: Customer Segmentation
RFM scoring + K-Means clustering for behavioural segments.
"""

import numpy as np
import pandas as pd
import joblib
import os
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings("ignore")

MODEL_DIR = "/home/claude/retentionx/models"
os.makedirs(MODEL_DIR, exist_ok=True)


# ─────────────────────────────────────────────
# RFM SEGMENTATION
# ─────────────────────────────────────────────

def compute_rfm_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Assign quintile-based RFM scores (1–5) to each customer."""
    rfm = df[["customer_id", "recency_days", "purchase_frequency", "total_revenue"]].copy()

    def safe_qcut(series, q, ascending=True):
        try:
            labels = list(range(1, q + 1)) if ascending else list(range(q, 0, -1))
            return pd.qcut(series, q=q, labels=labels, duplicates="drop")
        except Exception:
            return pd.cut(series, bins=q, labels=list(range(1, q + 1)) if ascending else list(range(q, 0, -1)))

    # Lower recency = more recent = better score (reverse)
    rfm["R_score"] = safe_qcut(rfm["recency_days"], q=5, ascending=False).astype(int)
    rfm["F_score"] = safe_qcut(rfm["purchase_frequency"], q=5, ascending=True).astype(int)
    rfm["M_score"] = safe_qcut(rfm["total_revenue"], q=5, ascending=True).astype(int)
    rfm["RFM_score"] = rfm["R_score"] + rfm["F_score"] + rfm["M_score"]

    return rfm


def assign_rfm_segment(row) -> str:
    r, f, m = row["R_score"], row["F_score"], row["M_score"]
    score   = row["RFM_score"]

    if r >= 4 and f >= 4 and m >= 4:
        return "Champions"
    elif r >= 3 and f >= 3 and m >= 3:
        return "Loyal Customers"
    elif r >= 3 and f >= 2:
        return "Potential Loyalists"
    elif r >= 4 and f <= 2:
        return "Recent Customers"
    elif r >= 3 and f <= 2 and m >= 3:
        return "Promising"
    elif r == 3 and f >= 3:
        return "Need Attention"
    elif r <= 2 and f >= 3 and m >= 3:
        return "At-Risk Customers"
    elif r <= 2 and f >= 4 and m >= 4:
        return "Cannot Lose Them"
    elif r <= 2 and f <= 2:
        return "Hibernating"
    else:
        return "Lost Customers"


# ─────────────────────────────────────────────
# K-MEANS CLUSTERING
# ─────────────────────────────────────────────

CLUSTER_FEATURES = [
    "recency_days", "purchase_frequency", "total_revenue",
    "engagement_score", "ticket_count", "avg_csat",
    "days_since_last_login", "tenure_days", "mrr",
]

CLUSTER_LABELS = {
    0: "High-Value Active",
    1: "Engaged Mid-Tier",
    2: "At-Risk Low-Usage",
    3: "New & Growing",
    4: "Churned / Dormant",
}


def find_optimal_clusters(X_scaled: np.ndarray, k_range=(3, 8)) -> int:
    """Find optimal k using silhouette scores."""
    best_k, best_score = 5, -1
    for k in range(*k_range):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        score = silhouette_score(X_scaled, labels, sample_size=2000, random_state=42)
        if score > best_score:
            best_score, best_k = score, k
    return best_k


def run_kmeans_segmentation(df: pd.DataFrame, n_clusters: int = 5) -> pd.DataFrame:
    """Fit K-Means and return cluster assignments with labels."""
    avail = [c for c in CLUSTER_FEATURES if c in df.columns]
    X = df[avail].fillna(0).copy()

    # Clip outliers
    for col in X.columns:
        X[col] = X[col].clip(upper=X[col].quantile(0.99))

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=20, max_iter=300)
    cluster_ids = km.fit_predict(X_scaled)

    # Intelligently label clusters based on centroid characteristics
    centroids = pd.DataFrame(scaler.inverse_transform(km.cluster_centers_), columns=avail)
    cluster_name_map = _auto_label_clusters(centroids)

    result = df[["customer_id"]].copy()
    result["cluster_id"] = cluster_ids
    result["cluster_name"] = result["cluster_id"].map(cluster_name_map)

    # Save artefacts
    joblib.dump(km, f"{MODEL_DIR}/kmeans_model.pkl")
    joblib.dump(scaler, f"{MODEL_DIR}/kmeans_scaler.pkl")

    return result


def _auto_label_clusters(centroids: pd.DataFrame) -> dict:
    """Auto-label clusters by their centroid properties."""
    labels = {}
    pool = [
        "High-Value Active",
        "Engaged Mid-Tier",
        "At-Risk Low-Usage",
        "New & Growing",
        "Churned / Dormant",
    ]

    scores = centroids.copy()
    scores["value_score"] = (
        centroids.get("total_revenue", 0) * 0.4
        + centroids.get("engagement_score", 0) * 0.3
        - centroids.get("recency_days", 0) * 0.15
        - centroids.get("days_since_last_login", 0) * 0.15
    )
    rank = scores["value_score"].rank(ascending=False).astype(int) - 1

    label_order = ["High-Value Active", "Engaged Mid-Tier", "New & Growing",
                   "At-Risk Low-Usage", "Churned / Dormant"]
    for idx in range(len(centroids)):
        r = rank[idx]
        labels[idx] = label_order[min(r, len(label_order) - 1)]
    return labels


# ─────────────────────────────────────────────
# FULL SEGMENTATION PIPELINE
# ─────────────────────────────────────────────

def build_segmentation(df: pd.DataFrame) -> pd.DataFrame:
    """Run both RFM and K-Means segmentation and merge results."""
    print("Computing RFM scores...")
    rfm = compute_rfm_scores(df)
    rfm["rfm_segment"] = rfm.apply(assign_rfm_segment, axis=1)

    print("Running K-Means clustering...")
    clusters = run_kmeans_segmentation(df, n_clusters=5)

    # Merge back
    result = df.merge(
        rfm[["customer_id", "R_score", "F_score", "M_score", "RFM_score", "rfm_segment"]],
        on="customer_id", how="left"
    ).merge(
        clusters[["customer_id", "cluster_id", "cluster_name"]],
        on="customer_id", how="left"
    )

    output_path = "/home/claude/retentionx/data/processed/segmentation.csv"
    result[["customer_id", "R_score", "F_score", "M_score", "RFM_score",
            "rfm_segment", "cluster_id", "cluster_name"]].to_csv(output_path, index=False)

    print(f"✓ Segmentation saved → {output_path}")
    print("\nRFM Segment Distribution:")
    dist = result["rfm_segment"].value_counts()
    for seg, cnt in dist.items():
        print(f"  {seg:25s}: {cnt:,} ({cnt/len(result):.1%})")

    print("\nCluster Distribution:")
    dist2 = result["cluster_name"].value_counts()
    for seg, cnt in dist2.items():
        print(f"  {seg:25s}: {cnt:,} ({cnt/len(result):.1%})")

    return result


def get_segment_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate metrics by segment for dashboard display."""
    summary = df.groupby("rfm_segment").agg(
        customer_count=("customer_id", "count"),
        avg_revenue=("total_revenue", "mean"),
        avg_mrr=("mrr", "mean"),
        avg_tenure=("tenure_days", "mean"),
        avg_engagement=("engagement_score", "mean"),
        churn_rate=("churned", "mean"),
        total_revenue=("total_revenue", "sum"),
    ).round(2)
    summary["revenue_share"] = (summary["total_revenue"] / summary["total_revenue"].sum() * 100).round(1)
    return summary.reset_index()


if __name__ == "__main__":
    df = pd.read_csv("/home/claude/retentionx/data/processed/feature_store.csv")
    result = build_segmentation(df)
    summary = get_segment_summary(result)
    print("\nSegment Summary:")
    print(summary[["rfm_segment", "customer_count", "avg_revenue", "churn_rate", "revenue_share"]].to_string())
