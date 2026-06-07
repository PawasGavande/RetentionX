"""
RetentionX — Module 5: Personalized Retention Recommendation Engine
Rule-based engine that maps customer risk profiles to targeted interventions.
"""

import pandas as pd
import numpy as np
from typing import Optional

# ─────────────────────────────────────────────
# ACTION CATALOG
# ─────────────────────────────────────────────

ACTIONS = {
    "PREMIUM_DISCOUNT": {
        "action_id": "PREMIUM_DISCOUNT",
        "title": "Premium Retention Discount",
        "description": "Offer 25–30% discount on next 3 months for high-value at-risk customers",
        "channel": "Email + Phone",
        "urgency": "High",
        "estimated_retention_lift": 0.35,
        "cost_per_customer": 0.30,   # fraction of MRR
        "icon": "💎",
        "category": "Financial Incentive",
    },
    "LOYALTY_UPGRADE": {
        "action_id": "LOYALTY_UPGRADE",
        "title": "Loyalty Programme Enrolment",
        "description": "Enrol customer in VIP loyalty programme with exclusive benefits and rewards",
        "channel": "Email",
        "urgency": "Medium",
        "estimated_retention_lift": 0.25,
        "cost_per_customer": 0.10,
        "icon": "⭐",
        "category": "Loyalty Programme",
    },
    "REENGAGEMENT_CAMPAIGN": {
        "action_id": "REENGAGEMENT_CAMPAIGN",
        "title": "Re-engagement Campaign",
        "description": "Personalised email series highlighting new features and product value",
        "channel": "Email Sequence",
        "urgency": "Medium",
        "estimated_retention_lift": 0.20,
        "cost_per_customer": 0.02,
        "icon": "📧",
        "category": "Marketing",
    },
    "CS_CALL": {
        "action_id": "CS_CALL",
        "title": "Priority Customer Success Call",
        "description": "Dedicated CSM call to address concerns, provide training and support",
        "channel": "Phone",
        "urgency": "High",
        "estimated_retention_lift": 0.40,
        "cost_per_customer": 0.15,
        "icon": "📞",
        "category": "Customer Success",
    },
    "PLAN_UPGRADE_OFFER": {
        "action_id": "PLAN_UPGRADE_OFFER",
        "title": "Plan Upgrade Incentive",
        "description": "Offer complimentary upgrade to next plan tier for 2 months",
        "channel": "In-App + Email",
        "urgency": "Medium",
        "estimated_retention_lift": 0.22,
        "cost_per_customer": 0.20,
        "icon": "🚀",
        "category": "Product",
    },
    "BILLING_INTERVENTION": {
        "action_id": "BILLING_INTERVENTION",
        "title": "Billing Issue Resolution",
        "description": "Proactive outreach to resolve payment failures and billing concerns",
        "channel": "Phone + Email",
        "urgency": "Critical",
        "estimated_retention_lift": 0.50,
        "cost_per_customer": 0.05,
        "icon": "💳",
        "category": "Billing",
    },
    "FEATURE_TRAINING": {
        "action_id": "FEATURE_TRAINING",
        "title": "Personalised Product Training",
        "description": "1:1 training session on underutilised features with dedicated specialist",
        "channel": "Video Call",
        "urgency": "Low",
        "estimated_retention_lift": 0.18,
        "cost_per_customer": 0.08,
        "icon": "🎓",
        "category": "Education",
    },
    "WINBACK_OFFER": {
        "action_id": "WINBACK_OFFER",
        "title": "Win-Back Campaign",
        "description": "Competitive win-back offer with extended free trial and migration support",
        "channel": "Email + Phone",
        "urgency": "High",
        "estimated_retention_lift": 0.30,
        "cost_per_customer": 0.40,
        "icon": "🔄",
        "category": "Win-Back",
    },
    "HEALTH_CHECK": {
        "action_id": "HEALTH_CHECK",
        "title": "Account Health Check",
        "description": "Quarterly business review and usage optimisation consultation",
        "channel": "Video Call",
        "urgency": "Low",
        "estimated_retention_lift": 0.15,
        "cost_per_customer": 0.10,
        "icon": "🏥",
        "category": "Account Management",
    },
    "NPS_SURVEY": {
        "action_id": "NPS_SURVEY",
        "title": "NPS Survey & Follow-up",
        "description": "Targeted NPS survey with immediate follow-up for detractors",
        "channel": "Email",
        "urgency": "Low",
        "estimated_retention_lift": 0.08,
        "cost_per_customer": 0.01,
        "icon": "📊",
        "category": "Feedback",
    },
}


# ─────────────────────────────────────────────
# RULE ENGINE
# ─────────────────────────────────────────────

def _is_high_value(row) -> bool:
    return row.get("mrr", 0) > 150 or row.get("total_revenue", 0) > 3000

def _is_billing_issue(row) -> bool:
    return row.get("failed_payment_count", 0) >= 2

def _is_inactive(row, days: int = 60) -> bool:
    return row.get("days_since_last_login", 0) >= days

def _has_complaints(row, threshold: int = 3) -> bool:
    return row.get("ticket_count", 0) >= threshold or row.get("negative_sentiment_count", 0) >= 2

def _is_low_engagement(row) -> bool:
    return row.get("engagement_score", 100) < 30

def _is_new_customer(row) -> bool:
    return row.get("tenure_days", 365) < 90

def _is_plan_basic(row) -> bool:
    return row.get("plan", "") == "Basic" or row.get("plan_tier", 1) == 0


def recommend_actions(row: dict, top_n: int = 3) -> list:
    """Apply rule engine to a single customer row and return ranked actions."""
    churn_prob = row.get("churn_probability", 0)
    actions_triggered = []

    # Rule 1: Billing intervention (highest priority)
    if _is_billing_issue(row):
        actions_triggered.append(("BILLING_INTERVENTION", 10.0))

    # Rule 2: High-value + high churn risk
    if churn_prob > 70 and _is_high_value(row):
        actions_triggered.append(("PREMIUM_DISCOUNT", 9.0))
        actions_triggered.append(("CS_CALL", 8.5))

    # Rule 3: High churn risk, not necessarily high value
    elif churn_prob > 70:
        actions_triggered.append(("CS_CALL", 8.0))
        actions_triggered.append(("REENGAGEMENT_CAMPAIGN", 7.0))

    # Rule 4: Medium churn risk + inactivity
    if 40 < churn_prob <= 70 and _is_inactive(row, 45):
        actions_triggered.append(("REENGAGEMENT_CAMPAIGN", 7.5))

    # Rule 5: Long inactivity
    if _is_inactive(row, 90):
        if _is_high_value(row):
            actions_triggered.append(("WINBACK_OFFER", 7.0))
        else:
            actions_triggered.append(("REENGAGEMENT_CAMPAIGN", 6.0))

    # Rule 6: High complaint count
    if _has_complaints(row):
        actions_triggered.append(("CS_CALL", 8.0))

    # Rule 7: Low engagement
    if _is_low_engagement(row):
        actions_triggered.append(("FEATURE_TRAINING", 6.5))

    # Rule 8: New customers at risk
    if _is_new_customer(row) and churn_prob > 40:
        actions_triggered.append(("FEATURE_TRAINING", 7.0))
        actions_triggered.append(("CS_CALL", 6.5))

    # Rule 9: Loyalty programme for mid-risk loyal customers
    if 20 < churn_prob <= 50 and row.get("purchase_frequency", 0) >= 5:
        actions_triggered.append(("LOYALTY_UPGRADE", 6.0))

    # Rule 10: Plan upgrade for basic customers with good engagement
    if _is_plan_basic(row) and row.get("engagement_score", 0) >= 40:
        actions_triggered.append(("PLAN_UPGRADE_OFFER", 5.5))

    # Default: always add low-touch actions for monitoring
    if not actions_triggered or churn_prob < 20:
        actions_triggered.append(("HEALTH_CHECK", 4.0))
        actions_triggered.append(("NPS_SURVEY", 3.0))

    # Deduplicate, sort by priority
    seen = set()
    ranked = []
    for action_id, score in sorted(actions_triggered, key=lambda x: -x[1]):
        if action_id not in seen:
            seen.add(action_id)
            action = ACTIONS[action_id].copy()
            action["priority_score"] = score
            ranked.append(action)

    return ranked[:top_n]


# ─────────────────────────────────────────────
# BATCH RECOMMENDATION
# ─────────────────────────────────────────────

def build_recommendations(
    df: pd.DataFrame,
    scores: pd.DataFrame,
    top_n: int = 3
) -> pd.DataFrame:
    """Generate recommendations for all customers."""
    merged = df.merge(
        scores[["customer_id", "churn_probability", "churn_risk"]],
        on="customer_id", how="left"
    )

    records = []
    for _, row in merged.iterrows():
        row_dict = row.to_dict()
        actions = recommend_actions(row_dict, top_n=top_n)

        for rank, action in enumerate(actions, 1):
            records.append({
                "customer_id":        row["customer_id"],
                "churn_probability":  row.get("churn_probability", 0),
                "churn_risk":         row.get("churn_risk", "Unknown"),
                "mrr":                row.get("mrr", 0),
                "segment":            row.get("segment", ""),
                "plan":               row.get("plan", ""),
                "recommendation_rank": rank,
                "action_id":          action["action_id"],
                "action_title":       action["title"],
                "action_description": action["description"],
                "channel":            action["channel"],
                "urgency":            action["urgency"],
                "category":           action["category"],
                "estimated_lift":     action["estimated_retention_lift"],
                "cost_fraction_mrr":  action["cost_per_customer"],
            })

    result = pd.DataFrame(records)

    output_path = "/home/claude/retentionx/data/processed/recommendations.csv"
    result.to_csv(output_path, index=False)
    print(f"✓ Recommendations saved → {output_path}")
    print(f"  {len(df):,} customers × {top_n} recommendations = {len(result):,} records")

    print("\nTop Action Distribution:")
    top1 = result[result["recommendation_rank"] == 1]
    for act, cnt in top1["action_title"].value_counts().head(5).items():
        print(f"  {act:40s}: {cnt:,}")

    return result


def get_customer_recommendations(
    customer_id: str,
    df: pd.DataFrame,
    scores: pd.DataFrame,
    top_n: int = 5
) -> dict:
    """Get recommendations for a single customer."""
    row = df[df["customer_id"] == customer_id]
    if row.empty:
        return {"error": f"Customer {customer_id} not found"}

    score_row = scores[scores["customer_id"] == customer_id]
    row_dict  = row.iloc[0].to_dict()
    row_dict["churn_probability"] = float(score_row["churn_probability"].values[0]) if not score_row.empty else 0
    row_dict["churn_risk"]        = str(score_row["churn_risk"].values[0]) if not score_row.empty else "Unknown"

    actions = recommend_actions(row_dict, top_n=top_n)
    return {
        "customer_id":    customer_id,
        "churn_probability": row_dict["churn_probability"],
        "churn_risk":     row_dict["churn_risk"],
        "recommendations": actions,
    }


if __name__ == "__main__":
    df     = pd.read_csv("/home/claude/retentionx/data/processed/feature_store.csv")
    scores = pd.read_csv("/home/claude/retentionx/models/churn_scores.csv")

    recs = build_recommendations(df, scores, top_n=3)
    print("\nSample recommendation:")
    print(recs[recs["recommendation_rank"] == 1].head(3)[
        ["customer_id", "churn_probability", "churn_risk", "action_title", "urgency"]
    ].to_string())
