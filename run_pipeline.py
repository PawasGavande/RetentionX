"""
RetentionX — Master Pipeline Runner
Executes the full end-to-end data science pipeline:
  1. Generate synthetic data
  2. ETL & feature engineering
  3. Train XGBoost churn model
  4. Build customer segmentation
  5. Compute SHAP explanations
  6. Generate retention recommendations
  7. Run strategy simulations
"""

import sys
import os
import time

sys.path.insert(0, "/home/claude/retentionx/modules")

def run_step(name: str, fn, *args, **kwargs):
    print(f"\n{'─'*60}")
    print(f"  STEP: {name}")
    print(f"{'─'*60}")
    t0 = time.time()
    result = fn(*args, **kwargs)
    elapsed = time.time() - t0
    print(f"  ✓ Completed in {elapsed:.1f}s")
    return result


def main():
    print("=" * 60)
    print("  RetentionX — Full Pipeline Execution")
    print("=" * 60)

    # ── Step 1: Generate Data ──────────────────────────────────
    from data_generator import (
        generate_customer_profiles,
        generate_transactions,
        generate_support_tickets,
        generate_login_events,
    )
    import pandas as pd, os

    os.makedirs("/home/claude/retentionx/data/raw", exist_ok=True)
    os.makedirs("/home/claude/retentionx/data/processed", exist_ok=True)
    os.makedirs("/home/claude/retentionx/models", exist_ok=True)

    profiles = run_step("Generate Customer Profiles", generate_customer_profiles)
    txns     = run_step("Generate Transactions",      generate_transactions, profiles)
    support  = run_step("Generate Support Tickets",   generate_support_tickets, profiles)
    logins   = run_step("Generate Login Events",      generate_login_events, profiles)

    profiles.to_csv("/home/claude/retentionx/data/raw/customer_profiles.csv", index=False)
    txns.to_csv("/home/claude/retentionx/data/raw/transactions.csv", index=False)
    support.to_csv("/home/claude/retentionx/data/raw/support_tickets.csv", index=False)
    logins.to_csv("/home/claude/retentionx/data/raw/login_events.csv", index=False)

    # ── Step 2: ETL & Feature Engineering ─────────────────────
    from etl_pipeline import build_feature_store
    df = run_step("ETL & Feature Engineering", build_feature_store)

    # ── Step 3: Train Churn Model ──────────────────────────────
    from churn_model import train_model, score_all_customers
    result = run_step("Train XGBoost Model", train_model, df)
    scores  = run_step("Score All Customers", score_all_customers, df, result["model"])

    # ── Step 4: Segmentation ──────────────────────────────────
    from segmentation import build_segmentation
    seg_df = run_step("Customer Segmentation", build_segmentation, df)

    # ── Step 5: SHAP Global Importance ────────────────────────
    from explainability import (
        load_model_and_data, get_feature_cols,
        prepare_X, compute_global_shap
    )
    def run_shap():
        model, df2, scores2 = load_model_and_data()
        feature_cols = get_feature_cols(model)
        X = prepare_X(df2, feature_cols)
        return compute_global_shap(model, X, sample_size=2000)

    run_step("Global SHAP Importance", run_shap)

    # ── Step 6: Recommendations ───────────────────────────────
    from recommendation_engine import build_recommendations
    recs = run_step("Build Recommendations", build_recommendations, df, scores, 3)

    # ── Step 7: Strategy Simulation ───────────────────────────
    from revenue_simulator import compare_strategies
    summary, full = run_step("Strategy Simulation", compare_strategies, df, scores)

    print("\n" + "=" * 60)
    print("  PIPELINE COMPLETE")
    print("=" * 60)
    print("\nOutputs:")
    print("  data/processed/feature_store.csv")
    print("  data/processed/segmentation.csv")
    print("  data/processed/recommendations.csv")
    print("  data/processed/strategy_comparison.csv")
    print("  models/xgb_churn_model.pkl")
    print("  models/model_metrics.json")
    print("  models/churn_scores.csv")
    print("  models/global_shap.csv")

    print("\nModel Performance Summary:")
    import json
    with open("/home/claude/retentionx/models/model_metrics.json") as f:
        metrics = json.load(f)
    for k in ["accuracy", "precision", "recall", "f1_score", "roc_auc"]:
        print(f"  {k:12s}: {metrics[k]:.4f}")

    print("\nStrategy Simulation Summary:")
    print(summary[["strategy_name", "customers_retained",
                    "net_revenue", "roi_percent"]].to_string(index=False))

    print("\n✅ RetentionX pipeline ready. Launch Streamlit app with:")
    print("   streamlit run streamlit_app/app.py")


if __name__ == "__main__":
    main()
