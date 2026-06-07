"""
RetentionX — Module 4: Explainable AI (SHAP)
Global feature importance + per-customer local explanations.
"""

import numpy as np
import pandas as pd
import joblib
import shap
import warnings
warnings.filterwarnings("ignore")

MODEL_DIR = "/home/claude/retentionx/models"

FEATURE_DISPLAY_NAMES = {
    "recency_days":           "Days Since Last Purchase",
    "purchase_frequency":     "Purchase Frequency",
    "total_revenue":          "Total Revenue",
    "avg_order_value":        "Avg Order Value",
    "revenue_last_90d":       "Revenue (Last 90 Days)",
    "failed_payment_count":   "Failed Payments",
    "ticket_count":           "Support Ticket Count",
    "high_priority_tickets":  "High-Priority Tickets",
    "avg_resolution_hours":   "Avg Resolution Time (hrs)",
    "negative_sentiment_count": "Negative Sentiment Events",
    "avg_csat":               "Avg CSAT Score",
    "tickets_last_90d":       "Tickets (Last 90 Days)",
    "days_since_last_login":  "Days Since Last Login",
    "total_logins":           "Total Logins",
    "avg_session_duration":   "Avg Session Duration (min)",
    "avg_features_used":      "Avg Features Used",
    "logins_last_90d":        "Logins (Last 90 Days)",
    "engagement_score":       "Engagement Score",
    "tenure_days":            "Customer Tenure (days)",
    "mrr":                    "Monthly Recurring Revenue",
    "plan_tier":              "Plan Tier",
    "contract_tier":          "Contract Type",
    "company_size":           "Company Size",
    "revenue_per_day":        "Revenue per Day",
    "complaint_rate":         "Monthly Complaint Rate",
    "avg_monthly_logins":     "Avg Monthly Logins",
}


def load_model_and_data():
    model = joblib.load(f"{MODEL_DIR}/xgb_churn_model.pkl")
    df    = pd.read_csv("/home/claude/retentionx/data/processed/feature_store.csv")
    scores = pd.read_csv(f"{MODEL_DIR}/churn_scores.csv")
    return model, df, scores


def get_feature_cols(model) -> list:
    return model.get_booster().feature_names


def prepare_X(df: pd.DataFrame, feature_cols: list) -> pd.DataFrame:
    avail = [c for c in feature_cols if c in df.columns]
    X = df[avail].fillna(0).copy()
    for col in X.columns:
        X[col] = X[col].clip(upper=X[col].quantile(0.99) * 2)
    return X


def compute_global_shap(model, X: pd.DataFrame, sample_size: int = 1000) -> pd.DataFrame:
    """Compute global mean |SHAP| importance."""
    if len(X) > sample_size:
        X_sample = X.sample(sample_size, random_state=42)
    else:
        X_sample = X

    explainer  = shap.TreeExplainer(model)
    shap_vals  = explainer.shap_values(X_sample)

    mean_abs = np.abs(shap_vals).mean(axis=0)
    importance = pd.DataFrame({
        "feature":       X_sample.columns.tolist(),
        "shap_importance": mean_abs,
        "display_name":  [FEATURE_DISPLAY_NAMES.get(c, c) for c in X_sample.columns]
    }).sort_values("shap_importance", ascending=False).reset_index(drop=True)

    importance.to_csv(f"{MODEL_DIR}/global_shap.csv", index=False)
    print(f"✓ Global SHAP saved → {MODEL_DIR}/global_shap.csv")
    return importance


def explain_customer(
    customer_id: str,
    df: pd.DataFrame,
    model,
    scores: pd.DataFrame,
    top_n: int = 6
) -> dict:
    """Generate a per-customer SHAP explanation."""
    row = df[df["customer_id"] == customer_id]
    if row.empty:
        return {"error": f"Customer {customer_id} not found"}

    feature_cols = get_feature_cols(model)
    X = prepare_X(row, feature_cols)

    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(X)

    customer_shap = pd.DataFrame({
        "feature":    X.columns.tolist(),
        "shap_value": shap_vals[0],
        "feature_value": X.iloc[0].values,
        "display_name": [FEATURE_DISPLAY_NAMES.get(c, c) for c in X.columns],
    })

    # Risk drivers (positive = pushes toward churn)
    drivers = customer_shap.sort_values("shap_value", ascending=False).head(top_n)
    protectors = customer_shap.sort_values("shap_value", ascending=True).head(top_n)

    score_row = scores[scores["customer_id"] == customer_id]
    churn_prob = float(score_row["churn_probability"].values[0]) if not score_row.empty else None
    churn_risk = str(score_row["churn_risk"].values[0]) if not score_row.empty else None

    explanation = {
        "customer_id":   customer_id,
        "churn_probability": churn_prob,
        "churn_risk":    churn_risk,
        "base_value":    float(explainer.expected_value),
        "drivers": [
            {
                "feature":       r["feature"],
                "display_name":  r["display_name"],
                "shap_value":    round(float(r["shap_value"]), 4),
                "feature_value": round(float(r["feature_value"]), 2),
                "direction":     "↑ Churn Risk" if r["shap_value"] > 0 else "↓ Reduces Risk",
            }
            for _, r in drivers.iterrows()
        ],
        "protectors": [
            {
                "feature":       r["feature"],
                "display_name":  r["display_name"],
                "shap_value":    round(float(r["shap_value"]), 4),
                "feature_value": round(float(r["feature_value"]), 2),
                "direction":     "↓ Reduces Risk",
            }
            for _, r in protectors.iterrows()
        ],
        "all_features": customer_shap.to_dict("records"),
    }

    return explanation


def format_explanation_text(explanation: dict) -> str:
    """Format explanation as a human-readable summary."""
    lines = [
        f"Customer: {explanation['customer_id']}",
        f"Churn Risk: {explanation['churn_risk']} ({explanation['churn_probability']:.1f}%)",
        "",
        "Top Churn Drivers:",
    ]
    for d in explanation["drivers"][:3]:
        lines.append(f"  • {d['display_name']}: {d['feature_value']} ({d['direction']})")
    lines.append("")
    lines.append("Retention Strengths:")
    for p in explanation["protectors"][:3]:
        lines.append(f"  • {p['display_name']}: {p['feature_value']} ({p['direction']})")
    return "\n".join(lines)


if __name__ == "__main__":
    model, df, scores = load_model_and_data()
    feature_cols = get_feature_cols(model)
    X = prepare_X(df, feature_cols)

    print("Computing global SHAP importances...")
    importance = compute_global_shap(model, X)
    print("\nTop 10 Features:")
    print(importance[["display_name", "shap_importance"]].head(10).to_string(index=False))

    # Example customer explanation
    high_risk = scores[scores["churn_risk"] == "High"].iloc[0]["customer_id"]
    print(f"\nExplaining customer: {high_risk}")
    exp = explain_customer(high_risk, df, model, scores)
    print(format_explanation_text(exp))
