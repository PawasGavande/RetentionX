"""
RetentionX — Module 6: What-If Revenue Impact Simulator
Models financial outcomes of different retention strategies.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional
import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────
# STRATEGY CATALOG
# ─────────────────────────────────────────────

@dataclass
class RetentionStrategy:
    strategy_id:        str
    name:               str
    description:        str
    icon:               str
    base_retention_lift: float        # % of at-risk customers retained
    discount_fraction:  float         # fraction of MRR given as cost
    fixed_cost_per_customer: float    # flat $ cost per customer touched
    campaign_reach:     float         # fraction of high-risk customers reached
    ramp_months:        int = 1       # months before full effectiveness
    tags:               list = field(default_factory=list)


STRATEGIES = {
    "discount_campaign": RetentionStrategy(
        strategy_id="discount_campaign",
        name="20% Discount Campaign",
        description="Offer a 20% discount for 3 months to high-risk customers via email + phone.",
        icon="💰",
        base_retention_lift=0.32,
        discount_fraction=0.20,
        fixed_cost_per_customer=5.0,
        campaign_reach=0.75,
        ramp_months=1,
        tags=["Financial", "Quick Win"],
    ),
    "loyalty_program": RetentionStrategy(
        strategy_id="loyalty_program",
        name="Loyalty Rewards Program",
        description="Long-term loyalty programme with points, rewards, and exclusive perks.",
        icon="⭐",
        base_retention_lift=0.28,
        discount_fraction=0.08,
        fixed_cost_per_customer=12.0,
        campaign_reach=0.90,
        ramp_months=3,
        tags=["Long-Term", "Engagement"],
    ),
    "cs_outreach": RetentionStrategy(
        strategy_id="cs_outreach",
        name="Customer Success Outreach",
        description="Dedicated CSM calls, health checks, and personalised success plans.",
        icon="📞",
        base_retention_lift=0.42,
        discount_fraction=0.00,
        fixed_cost_per_customer=45.0,
        campaign_reach=0.60,
        ramp_months=1,
        tags=["High-Touch", "Relationship"],
    ),
    "feature_adoption": RetentionStrategy(
        strategy_id="feature_adoption",
        name="Feature Adoption Drive",
        description="In-app guidance, training webinars, and 1:1 onboarding to boost product usage.",
        icon="🚀",
        base_retention_lift=0.22,
        discount_fraction=0.00,
        fixed_cost_per_customer=8.0,
        campaign_reach=0.85,
        ramp_months=2,
        tags=["Product", "Engagement"],
    ),
    "combined_premium": RetentionStrategy(
        strategy_id="combined_premium",
        name="Premium Retention Bundle",
        description="Combined approach: discount + CSM + loyalty for highest-value at-risk customers.",
        icon="💎",
        base_retention_lift=0.58,
        discount_fraction=0.15,
        fixed_cost_per_customer=60.0,
        campaign_reach=0.70,
        ramp_months=1,
        tags=["High-Touch", "Premium", "Combined"],
    ),
}


# ─────────────────────────────────────────────
# SIMULATION ENGINE
# ─────────────────────────────────────────────

def simulate_strategy(
    strategy: RetentionStrategy,
    df: pd.DataFrame,
    scores: pd.DataFrame,
    risk_threshold: float = 60.0,
    simulation_months: int = 12,
    mrr_growth_rate: float = 0.02,
    customer_lifetime_months: int = 24,
) -> dict:
    """
    Simulate financial impact of a retention strategy.

    Parameters
    ----------
    strategy            : RetentionStrategy config
    df                  : Feature store with customer data
    scores              : Churn probability scores
    risk_threshold      : Churn probability % above which customers are targeted
    simulation_months   : Forecast horizon in months
    mrr_growth_rate     : Expected MRR growth per retained customer per month
    customer_lifetime_months : Expected lifetime for retained customers
    """
    merged = df.merge(scores[["customer_id", "churn_probability", "churn_risk"]], on="customer_id", how="left")

    # Target: high-risk customers within campaign reach
    at_risk = merged[merged["churn_probability"] >= risk_threshold].copy()
    n_at_risk = len(at_risk)
    n_targeted = int(n_at_risk * strategy.campaign_reach)
    targeted = at_risk.sample(min(n_targeted, len(at_risk)), random_state=42)

    # Customers retained due to strategy
    retention_rate = strategy.base_retention_lift
    n_retained = int(n_targeted * retention_rate)
    retained_customers = targeted.sample(min(n_retained, len(targeted)), random_state=99)

    avg_mrr = retained_customers["mrr"].mean() if len(retained_customers) > 0 else 0
    total_retained_mrr = retained_customers["mrr"].sum()

    # ── Revenue Impact ──────────────────────────────
    # Without strategy: at-risk customers would churn
    baseline_revenue_lost = at_risk["mrr"].sum() * simulation_months

    # Revenue saved = retained MRR × lifetime (accounting for ramp-up)
    ramp_factor = 1 - (strategy.ramp_months / max(simulation_months, 1)) * 0.3
    monthly_revenue_saved = total_retained_mrr * (1 - strategy.discount_fraction)

    # Compound growth over forecast period
    cumulative_revenue = sum(
        monthly_revenue_saved * ((1 + mrr_growth_rate) ** m)
        for m in range(simulation_months)
    ) * ramp_factor

    # ── Costs ───────────────────────────────────────
    discount_cost    = total_retained_mrr * strategy.discount_fraction * min(3, simulation_months)
    operational_cost = n_targeted * strategy.fixed_cost_per_customer
    total_cost       = discount_cost + operational_cost

    # ── ROI ─────────────────────────────────────────
    net_revenue = cumulative_revenue - total_cost
    roi = ((net_revenue / total_cost) * 100) if total_cost > 0 else 0

    # ── Retention Rate Impact ───────────────────────
    total_customers   = len(merged)
    baseline_churn_n  = len(at_risk)
    new_churn_n       = baseline_churn_n - n_retained
    baseline_churn_rate = baseline_churn_n / total_customers
    new_churn_rate      = new_churn_n / total_customers
    churn_rate_improvement = baseline_churn_rate - new_churn_rate

    # ── Monthly projection ──────────────────────────
    monthly_projection = []
    cumulative = 0
    for m in range(1, simulation_months + 1):
        if m <= strategy.ramp_months:
            eff = (m / strategy.ramp_months) * ramp_factor
        else:
            eff = ramp_factor
        monthly_saved = monthly_revenue_saved * ((1 + mrr_growth_rate) ** m) * eff
        monthly_cost  = (operational_cost / simulation_months) + (discount_cost / min(3, simulation_months) if m <= 3 else 0)
        cumulative   += (monthly_saved - monthly_cost)
        monthly_projection.append({
            "month":           m,
            "revenue_saved":   round(monthly_saved, 2),
            "cost":            round(monthly_cost, 2),
            "net":             round(monthly_saved - monthly_cost, 2),
            "cumulative_net":  round(cumulative, 2),
        })

    return {
        "strategy_id":            strategy.strategy_id,
        "strategy_name":          strategy.name,
        "strategy_icon":          strategy.icon,
        "description":            strategy.description,
        # Scope
        "total_customers":        total_customers,
        "at_risk_customers":      n_at_risk,
        "customers_targeted":     n_targeted,
        "customers_retained":     n_retained,
        # Revenue
        "baseline_revenue_at_risk": round(baseline_revenue_lost, 2),
        "cumulative_revenue_saved": round(cumulative_revenue, 2),
        "monthly_revenue_saved":    round(monthly_revenue_saved, 2),
        "avg_mrr_retained_customer": round(avg_mrr, 2),
        # Costs
        "discount_cost":    round(discount_cost, 2),
        "operational_cost": round(operational_cost, 2),
        "total_cost":       round(total_cost, 2),
        # Returns
        "net_revenue":      round(net_revenue, 2),
        "roi_percent":      round(roi, 1),
        # Churn rates
        "baseline_churn_rate":     round(baseline_churn_rate * 100, 2),
        "new_churn_rate":          round(new_churn_rate * 100, 2),
        "churn_rate_improvement":  round(churn_rate_improvement * 100, 2),
        # Monthly breakdown
        "monthly_projection":      monthly_projection,
        # Params used
        "params": {
            "risk_threshold":       risk_threshold,
            "simulation_months":    simulation_months,
            "mrr_growth_rate":      mrr_growth_rate,
            "retention_lift":       strategy.base_retention_lift,
            "campaign_reach":       strategy.campaign_reach,
            "discount_fraction":    strategy.discount_fraction,
        }
    }


def compare_strategies(
    df: pd.DataFrame,
    scores: pd.DataFrame,
    strategy_ids: Optional[list] = None,
    risk_threshold: float = 60.0,
    simulation_months: int = 12,
) -> pd.DataFrame:
    """Run simulation for multiple strategies and return comparison DataFrame."""
    if strategy_ids is None:
        strategy_ids = list(STRATEGIES.keys())

    results = []
    for sid in strategy_ids:
        if sid not in STRATEGIES:
            print(f"  Warning: unknown strategy '{sid}', skipping.")
            continue
        strategy = STRATEGIES[sid]
        result   = simulate_strategy(
            strategy, df, scores,
            risk_threshold=risk_threshold,
            simulation_months=simulation_months
        )
        results.append(result)

    summary_cols = [
        "strategy_id", "strategy_name", "strategy_icon",
        "customers_targeted", "customers_retained",
        "cumulative_revenue_saved", "total_cost", "net_revenue",
        "roi_percent", "churn_rate_improvement",
        "baseline_churn_rate", "new_churn_rate",
    ]
    df_summary = pd.DataFrame([{k: r[k] for k in summary_cols} for r in results])
    df_summary = df_summary.sort_values("roi_percent", ascending=False).reset_index(drop=True)

    output_path = "/home/claude/retentionx/data/processed/strategy_comparison.csv"
    df_summary.to_csv(output_path, index=False)
    print(f"✓ Strategy comparison saved → {output_path}")

    return df_summary, results


def get_custom_simulation(
    df: pd.DataFrame,
    scores: pd.DataFrame,
    retention_lift: float,
    discount_pct: float,
    fixed_cost: float,
    campaign_reach: float,
    strategy_name: str = "Custom Strategy",
    risk_threshold: float = 60.0,
    simulation_months: int = 12,
) -> dict:
    """Allow users to define a fully custom strategy."""
    custom = RetentionStrategy(
        strategy_id="custom",
        name=strategy_name,
        description="User-defined custom retention strategy",
        icon="⚙️",
        base_retention_lift=retention_lift / 100,
        discount_fraction=discount_pct / 100,
        fixed_cost_per_customer=fixed_cost,
        campaign_reach=campaign_reach / 100,
        ramp_months=1,
    )
    return simulate_strategy(custom, df, scores, risk_threshold, simulation_months)


if __name__ == "__main__":
    df     = pd.read_csv("/home/claude/retentionx/data/processed/feature_store.csv")
    scores = pd.read_csv("/home/claude/retentionx/models/churn_scores.csv")

    print("Running strategy comparison...\n")
    summary, full = compare_strategies(df, scores, simulation_months=12)

    print("\nStrategy Comparison (sorted by ROI):")
    print(summary[[
        "strategy_name", "customers_retained", "cumulative_revenue_saved",
        "total_cost", "net_revenue", "roi_percent", "churn_rate_improvement"
    ]].to_string(index=False))
