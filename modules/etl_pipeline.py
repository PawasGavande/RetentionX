"""
RetentionX — ETL Pipeline & Feature Engineering
Transforms raw data into an analytics-ready feature store.
"""

import numpy as np
import pandas as pd
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")

REF_DATE = datetime(2024, 12, 31)
REF_TS = pd.Timestamp(REF_DATE)


def load_raw_data(base_path: str = "/home/claude/retentionx/data/raw") -> dict:
    profiles    = pd.read_csv(f"{base_path}/customer_profiles.csv", parse_dates=["join_date"])
    transactions = pd.read_csv(f"{base_path}/transactions.csv", parse_dates=["transaction_date"])
    support     = pd.read_csv(f"{base_path}/support_tickets.csv", parse_dates=["ticket_date"])
    logins      = pd.read_csv(f"{base_path}/login_events.csv", parse_dates=["login_date"])
    return {"profiles": profiles, "transactions": transactions, "support": support, "logins": logins}


def build_rfm_features(transactions: pd.DataFrame) -> pd.DataFrame:
    """Compute RFM (Recency, Frequency, Monetary) features per customer."""
    paid_txns = transactions[transactions["payment_status"] == "Paid"].copy()

    recency = (
        paid_txns.groupby("customer_id")["transaction_date"]
        .max()
        .apply(lambda d: (REF_TS - d).days)
        .rename("recency_days")
    )
    frequency = paid_txns.groupby("customer_id")["transaction_date"].count().rename("purchase_frequency")
    monetary  = paid_txns.groupby("customer_id")["amount"].agg(
        total_revenue="sum",
        avg_order_value="mean",
        max_order_value="max",
        revenue_last_90d=lambda x: x[
            paid_txns.loc[x.index, "transaction_date"] >= (REF_TS - pd.Timedelta(days=90))
        ].sum()
    ).round(2)

    failed_payments = (
        transactions[transactions["payment_status"] == "Failed"]
        .groupby("customer_id").size().rename("failed_payment_count")
    )

    rfm = pd.concat([recency, frequency, monetary, failed_payments], axis=1).fillna(0)
    return rfm


def build_support_features(support: pd.DataFrame) -> pd.DataFrame:
    """Compute customer support behaviour features."""
    feats = support.groupby("customer_id").agg(
        ticket_count=("ticket_date", "count"),
        high_priority_tickets=("priority", lambda x: (x.isin(["High", "Critical"])).sum()),
        avg_resolution_hours=("resolution_hours", "mean"),
        negative_sentiment_count=("sentiment", lambda x: (x == "Negative").sum()),
        avg_csat=("csat_score", "mean"),
        billing_tickets=("category", lambda x: (x == "Billing").sum()),
    ).round(2)

    recent_tickets = (
        support[support["ticket_date"] >= (REF_TS - pd.Timedelta(days=90))]
        .groupby("customer_id").size().rename("tickets_last_90d")
    )
    return pd.concat([feats, recent_tickets], axis=1).fillna(0)


def build_engagement_features(logins: pd.DataFrame) -> pd.DataFrame:
    """Compute product engagement and activity features."""
    days_since_login = (
        logins.groupby("customer_id")["login_date"]
        .max()
        .apply(lambda d: (REF_TS - d).days)
        .rename("days_since_last_login")
    )

    feats = logins.groupby("customer_id").agg(
        total_logins=("login_date", "count"),
        avg_session_duration=("session_duration_min", "mean"),
        avg_features_used=("features_used", "mean"),
        unique_days_active=("login_date", pd.Series.nunique),
    ).round(2)

    logins_90d = (
        logins[logins["login_date"] >= (REF_TS - pd.Timedelta(days=90))]
        .groupby("customer_id").size().rename("logins_last_90d")
    )

    return pd.concat([days_since_login, feats, logins_90d], axis=1).fillna(0)


def build_churn_label(
    profiles: pd.DataFrame,
    transactions: pd.DataFrame,
    rfm: pd.DataFrame,
    engagement: pd.DataFrame
) -> pd.Series:
    """
    Heuristic churn label based on recency, engagement, tenure, failed payments.
    Targets ~28% churn rate (realistic SaaS benchmark).
    """
    merged = profiles.set_index("customer_id").join(rfm).join(engagement)

    # Fill NaN before scoring
    for col in ["recency_days","days_since_last_login","failed_payment_count","logins_last_90d"]:
        if col in merged.columns:
            merged[col] = merged[col].fillna(0)

    max_recency = max(merged["recency_days"].max(), 1)
    max_login   = max(merged["days_since_last_login"].max(), 1)

    score = pd.Series(0.0, index=merged.index)
    score += (merged["recency_days"] / max_recency) * 35
    score += (merged["days_since_last_login"] / max_login) * 25
    fp = merged["failed_payment_count"] if "failed_payment_count" in merged.columns else pd.Series(0, index=merged.index)
    score += (fp.clip(0, 5) / 5) * 20
    score += (1 - (merged["tenure_days"].clip(0, 730) / 730)) * 10
    l90 = merged["logins_last_90d"] if "logins_last_90d" in merged.columns else pd.Series(0, index=merged.index)
    score += ((l90 < 3).astype(float)) * 10

    np.random.seed(99)
    noise = np.random.normal(0, 6, len(score))
    score = (score + noise).clip(0, 100)

    threshold = np.percentile(score, 72)
    churn = (score >= threshold).astype(int)
    return churn.rename("churned")


def compute_engagement_score(row) -> float:
    """Composite 0-100 engagement score."""
    login_score    = min(row.get("logins_last_90d", 0) / 30, 1) * 40
    session_score  = min(row.get("avg_session_duration", 0) / 30, 1) * 30
    feature_score  = min(row.get("avg_features_used", 0) / 10, 1) * 30
    return round(login_score + session_score + feature_score, 1)


def build_feature_store(base_path: str = "/home/claude/retentionx/data") -> pd.DataFrame:
    """Full ETL: load → engineer → label → output."""
    raw = load_raw_data(f"{base_path}/raw")
    profiles     = raw["profiles"]
    transactions = raw["transactions"]
    support      = raw["support"]
    logins       = raw["logins"]

    rfm        = build_rfm_features(transactions)
    support_ft = build_support_features(support)
    engage_ft  = build_engagement_features(logins)

    churn_label = build_churn_label(profiles, transactions, rfm, engage_ft)

    feature_store = (
        profiles.set_index("customer_id")
        .join(rfm, how="left")
        .join(support_ft, how="left")
        .join(engage_ft, how="left")
        .join(churn_label, how="left")
    )

    # Fill missing values
    fill_zero_cols = [
        "recency_days", "purchase_frequency", "total_revenue", "avg_order_value",
        "max_order_value", "revenue_last_90d", "failed_payment_count",
        "ticket_count", "high_priority_tickets", "avg_resolution_hours",
        "negative_sentiment_count", "avg_csat", "billing_tickets", "tickets_last_90d",
        "days_since_last_login", "total_logins", "avg_session_duration",
        "avg_features_used", "unique_days_active", "logins_last_90d"
    ]
    for col in fill_zero_cols:
        if col in feature_store.columns:
            feature_store[col] = feature_store[col].fillna(0)

    feature_store["avg_csat"] = feature_store["avg_csat"].replace(0, 3.0)
    mask = feature_store["days_since_last_login"] == 0
    feature_store.loc[mask, "days_since_last_login"] = feature_store.loc[mask, "tenure_days"]

    # Derived features
    feature_store["engagement_score"] = feature_store.apply(compute_engagement_score, axis=1)
    feature_store["revenue_per_day"] = (
        feature_store["total_revenue"] / feature_store["tenure_days"].clip(1)
    ).round(4)
    feature_store["complaint_rate"] = (
        feature_store["ticket_count"] / feature_store["tenure_days"].clip(1) * 30
    ).round(4)
    feature_store["avg_monthly_logins"] = (
        feature_store["total_logins"] / (feature_store["tenure_days"].clip(1) / 30)
    ).round(2)

    plan_map = {"Basic": 0, "Standard": 1, "Premium": 2, "Enterprise": 3}
    feature_store["plan_tier"] = feature_store["plan"].map(plan_map)

    contract_map = {"Monthly": 0, "Annual": 1, "Multi-Year": 2}
    feature_store["contract_tier"] = feature_store["contract_type"].map(contract_map)

    feature_store["churned"] = feature_store["churned"].fillna(0).astype(int)

    output_path = f"{base_path}/processed/feature_store.csv"
    feature_store.reset_index().to_csv(output_path, index=False)
    print(f"✓ Feature store saved → {output_path}")
    print(f"  Shape: {feature_store.shape}")
    print(f"  Churn rate: {feature_store['churned'].mean():.1%}")
    return feature_store.reset_index()


if __name__ == "__main__":
    df = build_feature_store()
    print(df[["customer_id", "total_revenue", "recency_days", "engagement_score", "churned"]].head(10))
