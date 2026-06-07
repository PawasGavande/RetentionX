"""
RetentionX — Data Generator
Generates realistic synthetic customer data for telecom/SaaS/banking domains.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random
import warnings
warnings.filterwarnings("ignore")

SEED = 42
np.random.seed(SEED)
random.seed(SEED)

N_CUSTOMERS = 5000
REF_DATE = datetime(2024, 12, 31)


def generate_customer_profiles(n: int = N_CUSTOMERS) -> pd.DataFrame:
    """Generate base customer demographic and account profiles."""
    np.random.seed(SEED)

    customer_ids = [f"CUST-{str(i).zfill(5)}" for i in range(1, n + 1)]
    tenure_days = np.random.gamma(shape=2.5, scale=300, size=n).clip(30, 2000).astype(int)
    join_dates = [REF_DATE - timedelta(days=int(d)) for d in tenure_days]

    segments = np.random.choice(
        ["Enterprise", "SMB", "Consumer", "Startup"],
        size=n, p=[0.15, 0.30, 0.40, 0.15]
    )
    plans = np.where(
        segments == "Enterprise",
        np.random.choice(["Premium", "Enterprise"], size=n, p=[0.4, 0.6]),
        np.where(
            segments == "SMB",
            np.random.choice(["Standard", "Premium"], size=n, p=[0.5, 0.5]),
            np.where(
                segments == "Consumer",
                np.random.choice(["Basic", "Standard"], size=n, p=[0.6, 0.4]),
                np.random.choice(["Basic", "Standard", "Premium"], size=n, p=[0.4, 0.4, 0.2])
            )
        )
    )

    plan_prices = {"Basic": 29, "Standard": 79, "Premium": 199, "Enterprise": 499}
    mrr = np.array([plan_prices[p] for p in plans]) * np.random.uniform(0.85, 1.15, n)

    regions = np.random.choice(
        ["North America", "Europe", "Asia Pacific", "Latin America", "Middle East"],
        size=n, p=[0.40, 0.30, 0.15, 0.10, 0.05]
    )
    channels = np.random.choice(
        ["Organic", "Paid Search", "Referral", "Direct Sales", "Partner"],
        size=n, p=[0.25, 0.20, 0.20, 0.25, 0.10]
    )
    industries = np.random.choice(
        ["Technology", "Finance", "Healthcare", "Retail", "Manufacturing", "Education", "Media"],
        size=n, p=[0.22, 0.18, 0.15, 0.15, 0.12, 0.10, 0.08]
    )

    df = pd.DataFrame({
        "customer_id": customer_ids,
        "join_date": join_dates,
        "tenure_days": tenure_days,
        "segment": segments,
        "plan": plans,
        "mrr": mrr.round(2),
        "region": regions,
        "acquisition_channel": channels,
        "industry": industries,
        "company_size": np.random.randint(1, 5000, n),
        "contract_type": np.random.choice(["Monthly", "Annual", "Multi-Year"], size=n, p=[0.45, 0.40, 0.15]),
    })
    return df


def generate_transactions(profiles: pd.DataFrame) -> pd.DataFrame:
    """Generate transaction history per customer."""
    np.random.seed(SEED + 1)
    records = []

    for _, row in profiles.iterrows():
        n_txns = int(np.random.poisson(lam=max(1, row["tenure_days"] / 30)))
        base_amount = row["mrr"]

        for _ in range(n_txns):
            days_ago = np.random.randint(0, min(row["tenure_days"], 730))
            txn_date = REF_DATE - timedelta(days=int(days_ago))
            amount = base_amount * np.random.uniform(0.8, 1.3)
            records.append({
                "customer_id": row["customer_id"],
                "transaction_date": txn_date,
                "amount": round(amount, 2),
                "transaction_type": np.random.choice(
                    ["Subscription", "Add-on", "Overage", "Renewal"],
                    p=[0.60, 0.20, 0.10, 0.10]
                ),
                "payment_status": np.random.choice(
                    ["Paid", "Failed", "Refunded"],
                    p=[0.90, 0.07, 0.03]
                )
            })

    return pd.DataFrame(records)


def generate_support_tickets(profiles: pd.DataFrame) -> pd.DataFrame:
    """Generate customer support interaction history."""
    np.random.seed(SEED + 2)
    records = []

    churn_prone_mask = profiles["plan"].isin(["Basic"]) | (profiles["tenure_days"] < 90)

    for idx, row in profiles.iterrows():
        base_rate = 0.8 if churn_prone_mask.iloc[idx] else 0.3
        n_tickets = int(np.random.poisson(lam=max(0, row["tenure_days"] / 60 * base_rate)))

        for _ in range(n_tickets):
            days_ago = np.random.randint(0, min(row["tenure_days"], 365))
            created_date = REF_DATE - timedelta(days=int(days_ago))
            resolution_hours = np.random.exponential(scale=8)

            records.append({
                "customer_id": row["customer_id"],
                "ticket_date": created_date,
                "category": np.random.choice(
                    ["Billing", "Technical", "Feature Request", "Account", "Performance"],
                    p=[0.25, 0.35, 0.15, 0.15, 0.10]
                ),
                "priority": np.random.choice(["Low", "Medium", "High", "Critical"], p=[0.40, 0.35, 0.18, 0.07]),
                "resolution_hours": round(resolution_hours, 1),
                "sentiment": np.random.choice(["Positive", "Neutral", "Negative"], p=[0.30, 0.40, 0.30]),
                "csat_score": np.random.choice([1, 2, 3, 4, 5], p=[0.10, 0.10, 0.20, 0.35, 0.25])
            })

    return pd.DataFrame(records)


def generate_login_events(profiles: pd.DataFrame) -> pd.DataFrame:
    """Generate login / engagement event history."""
    np.random.seed(SEED + 3)
    records = []

    for _, row in profiles.iterrows():
        engagement = np.random.beta(a=2, b=2)
        n_logins = int(engagement * row["tenure_days"] * 0.5)

        for _ in range(n_logins):
            days_ago = np.random.randint(0, min(row["tenure_days"], 365))
            records.append({
                "customer_id": row["customer_id"],
                "login_date": REF_DATE - timedelta(days=int(days_ago)),
                "session_duration_min": round(np.random.exponential(scale=15), 1),
                "features_used": np.random.randint(1, 12),
                "device": np.random.choice(["Desktop", "Mobile", "Tablet"], p=[0.65, 0.28, 0.07])
            })

    return pd.DataFrame(records)


if __name__ == "__main__":
    print("Generating synthetic data...")
    profiles = generate_customer_profiles()
    transactions = generate_transactions(profiles)
    support = generate_support_tickets(profiles)
    logins = generate_login_events(profiles)

    profiles.to_csv("/home/claude/retentionx/data/raw/customer_profiles.csv", index=False)
    transactions.to_csv("/home/claude/retentionx/data/raw/transactions.csv", index=False)
    support.to_csv("/home/claude/retentionx/data/raw/support_tickets.csv", index=False)
    logins.to_csv("/home/claude/retentionx/data/raw/login_events.csv", index=False)

    print(f"✓ Profiles:     {len(profiles):,} customers")
    print(f"✓ Transactions: {len(transactions):,} records")
    print(f"✓ Support:      {len(support):,} tickets")
    print(f"✓ Logins:       {len(logins):,} events")
