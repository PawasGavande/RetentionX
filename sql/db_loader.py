"""
RetentionX — PostgreSQL Database Loader
Loads all processed CSVs into PostgreSQL with upsert logic and batch commits.

Usage:
    python sql/db_loader.py --host localhost --port 5432 --db retentionx \
                            --user postgres --password secret
"""

import os
import sys
import json
import argparse
import logging
from datetime import datetime
from pathlib import Path

import pandas as pd
import psycopg2
from psycopg2.extras import execute_values, RealDictCursor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("retentionx.db_loader")

BASE = Path(__file__).resolve().parent.parent
DATA_RAW       = BASE / "data" / "raw"
DATA_PROCESSED = BASE / "data" / "processed"
MODELS         = BASE / "models"

BATCH_SIZE = 500


# ─── Connection ──────────────────────────────────────────────────────────────

def get_connection(host, port, db, user, password):
    conn = psycopg2.connect(
        host=host, port=port, dbname=db,
        user=user, password=password,
        connect_timeout=10,
    )
    conn.autocommit = False
    return conn


# ─── Generic batch upsert ────────────────────────────────────────────────────

def upsert_batch(cur, table: str, rows: list[dict], conflict_col: str):
    if not rows:
        return
    cols    = list(rows[0].keys())
    values  = [[r.get(c) for c in cols] for r in rows]
    updates = ", ".join(f"{c} = EXCLUDED.{c}" for c in cols if c != conflict_col)

    sql = f"""
        INSERT INTO {table} ({", ".join(cols)})
        VALUES %s
        ON CONFLICT ({conflict_col}) DO UPDATE SET {updates}
    """
    execute_values(cur, sql, values, page_size=BATCH_SIZE)


def load_table(conn, table: str, df: pd.DataFrame,
               conflict_col: str, transform_fn=None):
    if transform_fn:
        df = transform_fn(df)

    df = df.where(pd.notna(df), None)  # NaN → None for psycopg2
    rows = df.to_dict("records")
    total = len(rows)
    loaded = 0

    with conn.cursor() as cur:
        for i in range(0, total, BATCH_SIZE):
            batch = rows[i : i + BATCH_SIZE]
            upsert_batch(cur, table, batch, conflict_col)
            loaded += len(batch)
            log.info(f"  {table}: {loaded:,}/{total:,} rows")
        conn.commit()

    log.info(f"  ✓ {table}: {total:,} rows committed")
    return total


# ─── Transform helpers ───────────────────────────────────────────────────────

def transform_customers(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["join_date"] = pd.to_datetime(df["join_date"]).dt.date
    plan_map     = {"Basic": 0, "Standard": 1, "Premium": 2, "Enterprise": 3}
    contract_map = {"Monthly": 0, "Annual": 1, "Multi-Year": 2}
    df["plan_tier"]     = df["plan"].map(plan_map)
    df["contract_tier"] = df["contract_type"].map(contract_map)
    cols = ["customer_id","join_date","tenure_days","segment","plan","mrr",
            "region","acquisition_channel","industry","company_size",
            "contract_type","plan_tier","contract_tier"]
    return df[[c for c in cols if c in df.columns]]


def transform_transactions(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["transaction_date"] = pd.to_datetime(df["transaction_date"]).dt.date
    return df[["customer_id","transaction_date","amount","transaction_type","payment_status"]]


def transform_support(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ticket_date"] = pd.to_datetime(df["ticket_date"]).dt.date
    df["csat_score"]  = df["csat_score"].fillna(3).clip(1, 5).astype(int)
    return df[["customer_id","ticket_date","category","priority",
               "resolution_hours","sentiment","csat_score"]]


def transform_logins(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["login_date"] = pd.to_datetime(df["login_date"]).dt.date
    return df[["customer_id","login_date","session_duration_min","features_used","device"]]


def transform_feature_store(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    numeric_cols = [
        "recency_days","purchase_frequency","total_revenue","avg_order_value",
        "max_order_value","revenue_last_90d","failed_payment_count",
        "ticket_count","high_priority_tickets","avg_resolution_hours",
        "negative_sentiment_count","avg_csat","billing_tickets","tickets_last_90d",
        "days_since_last_login","total_logins","avg_session_duration",
        "avg_features_used","unique_days_active","logins_last_90d",
        "engagement_score","revenue_per_day","complaint_rate","avg_monthly_logins",
        "churned",
    ]
    for c in numeric_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    keep = ["customer_id"] + [c for c in numeric_cols if c in df.columns]
    return df[keep]


def transform_segmentation(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    cols = ["customer_id","r_score","f_score","m_score","rfm_score",
            "rfm_segment","cluster_id","cluster_name"]
    rename = {"R_score":"r_score","F_score":"f_score","M_score":"m_score","RFM_score":"rfm_score"}
    df = df.rename(columns=rename)
    return df[[c for c in cols if c in df.columns]]


def transform_churn_predictions(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["model_version"] = "xgb_v1.0"
    df = df.rename(columns={"churn_probability":"churn_probability","churn_risk":"churn_risk"})
    return df[["customer_id","model_version","churn_probability","churn_risk"]]


def transform_recommendations(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    cols = [
        "customer_id","churn_probability","churn_risk","recommendation_rank",
        "action_id","action_title","action_description","channel",
        "urgency","category","estimated_lift","cost_fraction_mrr",
    ]
    df = df.rename(columns={"action_description":"action_description"})
    return df[[c for c in cols if c in df.columns]]


def transform_strategy_sim(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    cols = [
        "strategy_id","strategy_name","at_risk_customers","customers_targeted",
        "customers_retained","cumulative_revenue_saved","total_cost","net_revenue",
        "roi_percent","baseline_churn_rate","new_churn_rate","churn_rate_improvement",
    ]
    df["simulation_months"]  = 12
    df["risk_threshold"]     = 60.0
    return df[[c for c in cols if c in df.columns] + ["simulation_months","risk_threshold"]]


def load_model_registry(conn):
    metrics_path = MODELS / "model_metrics.json"
    if not metrics_path.exists():
        log.warning("  model_metrics.json not found — skipping model registry")
        return

    with open(metrics_path) as f:
        m = json.load(f)

    row = {
        "model_name":      "XGBoost Churn Classifier",
        "model_version":   "xgb_v1.0",
        "model_type":      "XGBClassifier",
        "accuracy":        m.get("accuracy"),
        "precision_score": m.get("precision"),
        "recall_score":    m.get("recall"),
        "f1_score":        m.get("f1_score"),
        "roc_auc":         m.get("roc_auc"),
        "cv_auc_mean":     m.get("cv_auc_mean"),
        "cv_auc_std":      m.get("cv_auc_std"),
        "n_features":      m.get("n_features"),
        "train_size":      m.get("train_size"),
        "test_size":       m.get("test_size"),
        "is_active":       True,
        "notes":           "Trained on synthetic RetentionX dataset v1",
    }

    sql = """
        INSERT INTO model_registry
            (model_name, model_version, model_type, accuracy, precision_score,
             recall_score, f1_score, roc_auc, cv_auc_mean, cv_auc_std,
             n_features, train_size, test_size, is_active, notes)
        VALUES
            (%(model_name)s, %(model_version)s, %(model_type)s, %(accuracy)s,
             %(precision_score)s, %(recall_score)s, %(f1_score)s, %(roc_auc)s,
             %(cv_auc_mean)s, %(cv_auc_std)s, %(n_features)s, %(train_size)s,
             %(test_size)s, %(is_active)s, %(notes)s)
        ON CONFLICT DO NOTHING
    """
    with conn.cursor() as cur:
        cur.execute(sql, row)
        conn.commit()
    log.info("  ✓ model_registry: 1 row committed")


# ─── Main loader ─────────────────────────────────────────────────────────────

def run_loader(conn):
    t0 = datetime.now()
    log.info("Starting RetentionX database load")
    log.info("=" * 50)

    steps = [
        # (label, csv_path, table, conflict_col, transform_fn)
        ("Customer profiles",
         DATA_RAW / "customer_profiles.csv",
         "customers", "customer_id", transform_customers),

        ("Transactions",
         DATA_RAW / "transactions.csv",
         "transactions", None, transform_transactions),   # UUID PK — insert only

        ("Support tickets",
         DATA_RAW / "support_tickets.csv",
         "support_tickets", None, transform_support),

        ("Login events",
         DATA_RAW / "login_events.csv",
         "login_events", None, transform_logins),

        ("Feature store",
         DATA_PROCESSED / "feature_store.csv",
         "feature_store", "customer_id", transform_feature_store),

        ("Segmentation",
         DATA_PROCESSED / "segmentation.csv",
         "customer_segments", "customer_id", transform_segmentation),

        ("Churn predictions",
         MODELS / "churn_scores.csv",
         "churn_predictions", None, transform_churn_predictions),

        ("Recommendations",
         DATA_PROCESSED / "recommendations.csv",
         "retention_recommendations", None, transform_recommendations),

        ("Strategy simulations",
         DATA_PROCESSED / "strategy_comparison.csv",
         "strategy_simulations", None, transform_strategy_sim),
    ]

    total_rows = 0
    for label, csv_path, table, conflict_col, transform_fn in steps:
        log.info(f"\nLoading: {label}")
        if not Path(csv_path).exists():
            log.warning(f"  File not found: {csv_path} — skipping")
            continue

        df = pd.read_csv(csv_path)

        if conflict_col is None:
            # Insert-only tables (UUID PK auto-generated by DB)
            df_t = transform_fn(df)
            df_t = df_t.where(pd.notna(df_t), None)
            rows = df_t.to_dict("records")
            cols = list(rows[0].keys())
            sql  = f"INSERT INTO {table} ({', '.join(cols)}) VALUES %s ON CONFLICT DO NOTHING"
            with conn.cursor() as cur:
                for i in range(0, len(rows), BATCH_SIZE):
                    batch = rows[i : i + BATCH_SIZE]
                    execute_values(cur, sql, [[r.get(c) for c in cols] for r in batch])
                conn.commit()
            log.info(f"  ✓ {table}: {len(rows):,} rows committed")
            total_rows += len(rows)
        else:
            n = load_table(conn, table, df, conflict_col, transform_fn)
            total_rows += n

    # Model registry (from JSON, not CSV)
    log.info("\nLoading: Model registry")
    load_model_registry(conn)

    elapsed = (datetime.now() - t0).total_seconds()
    log.info(f"\n{'='*50}")
    log.info(f"Load complete: {total_rows:,} total rows in {elapsed:.1f}s")


# ─── CLI ─────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="RetentionX DB Loader")
    p.add_argument("--host",     default=os.getenv("PG_HOST",     "localhost"))
    p.add_argument("--port",     default=int(os.getenv("PG_PORT", "5432")), type=int)
    p.add_argument("--db",       default=os.getenv("PG_DB",       "retentionx"))
    p.add_argument("--user",     default=os.getenv("PG_USER",     "postgres"))
    p.add_argument("--password", default=os.getenv("PG_PASSWORD", ""))
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    log.info(f"Connecting to {args.host}:{args.port}/{args.db} as {args.user}")

    try:
        conn = get_connection(args.host, args.port, args.db, args.user, args.password)
        log.info("Connected successfully")
        run_loader(conn)
    except psycopg2.OperationalError as e:
        log.error(f"Connection failed: {e}")
        sys.exit(1)
    finally:
        if "conn" in locals():
            conn.close()
