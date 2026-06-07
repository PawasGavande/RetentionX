"""
Generates the three RetentionX Jupyter notebooks:
  01_eda_and_feature_engineering.ipynb
  02_churn_model_training.ipynb
  03_segmentation_and_recommendations.ipynb
"""

import nbformat as nbf
from pathlib import Path

OUT = Path("/home/claude/retentionx/notebooks")
OUT.mkdir(exist_ok=True)


def nb(cells):
    n = nbf.v4.new_notebook()
    n.cells = cells
    n.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python", "version": "3.11.0"}}
    return n


def md(src):  return nbf.v4.new_markdown_cell(src)
def code(src): return nbf.v4.new_code_cell(src)


# ══════════════════════════════════════════════════════════════════════════════
# NOTEBOOK 1 — EDA & Feature Engineering
# ══════════════════════════════════════════════════════════════════════════════
nb1 = nb([
    md("# RetentionX — Notebook 1: EDA & Feature Engineering\n\nThis notebook walks through the full data generation, exploratory data analysis, and feature engineering pipeline."),

    md("## 1. Setup & Imports"),
    code("""import sys, warnings
sys.path.insert(0, "../modules")
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns

plt.style.use("dark_background")
plt.rcParams.update({"figure.facecolor":"#0f172a","axes.facecolor":"#1e293b",
                     "axes.edgecolor":"#334155","text.color":"#e2e8f0",
                     "axes.labelcolor":"#94a3b8","xtick.color":"#94a3b8",
                     "ytick.color":"#94a3b8","grid.color":"#334155",
                     "figure.dpi":110,"font.family":"sans-serif"})
print("Setup complete")"""),

    md("## 2. Generate Synthetic Data"),
    code("""from data_generator import (
    generate_customer_profiles,
    generate_transactions,
    generate_support_tickets,
    generate_login_events,
)
import os
os.makedirs("../data/raw", exist_ok=True)

profiles     = generate_customer_profiles(5000)
transactions = generate_transactions(profiles)
support      = generate_support_tickets(profiles)
logins       = generate_login_events(profiles)

profiles.to_csv("../data/raw/customer_profiles.csv", index=False)
transactions.to_csv("../data/raw/transactions.csv", index=False)
support.to_csv("../data/raw/support_tickets.csv", index=False)
logins.to_csv("../data/raw/login_events.csv", index=False)

print(f"Profiles:     {len(profiles):,} rows")
print(f"Transactions: {len(transactions):,} rows")
print(f"Support:      {len(support):,} rows")
print(f"Logins:       {len(logins):,} rows")"""),

    md("## 3. Customer Profile EDA"),
    code("""print(profiles.dtypes)
profiles.describe(include="all").T"""),
    code("""fig, axes = plt.subplots(2, 3, figsize=(15, 8))
fig.suptitle("Customer Profile Distributions", fontsize=14, color="#e2e8f0", y=1.01)

profiles["segment"].value_counts().plot(kind="bar", ax=axes[0,0], color="#6366f1")
axes[0,0].set_title("Segment")
axes[0,0].tick_params(axis="x", rotation=30)

profiles["plan"].value_counts().plot(kind="bar", ax=axes[0,1], color="#34d399")
axes[0,1].set_title("Plan")

profiles["contract_type"].value_counts().plot(kind="pie", ax=axes[0,2],
    colors=["#6366f1","#34d399","#fb923c"], autopct="%1.1f%%")
axes[0,2].set_title("Contract Type")

axes[1,0].hist(profiles["mrr"], bins=40, color="#f87171", edgecolor="none")
axes[1,0].set_title("MRR Distribution")
axes[1,0].xaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))

axes[1,1].hist(profiles["tenure_days"], bins=40, color="#38bdf8", edgecolor="none")
axes[1,1].set_title("Tenure (days)")

profiles["region"].value_counts().plot(kind="barh", ax=axes[1,2], color="#a78bfa")
axes[1,2].set_title("Region")

plt.tight_layout()
plt.show()"""),

    md("## 4. Transaction EDA"),
    code("""transactions["transaction_date"] = pd.to_datetime(transactions["transaction_date"])
paid = transactions[transactions["payment_status"] == "Paid"]

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

paid["transaction_type"].value_counts().plot(kind="bar", ax=axes[0], color="#818cf8")
axes[0].set_title("Transaction Types")

transactions["payment_status"].value_counts().plot(kind="pie", ax=axes[1],
    colors=["#34d399","#f87171","#fb923c"], autopct="%1.1f%%")
axes[1].set_title("Payment Status")

paid.set_index("transaction_date")["amount"].resample("ME").sum().plot(
    ax=axes[2], color="#34d399", linewidth=2)
axes[2].set_title("Monthly Revenue")
axes[2].yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))

plt.tight_layout()
plt.show()
print(f"Total revenue: ${paid['amount'].sum():,.0f}")
print(f"Avg order value: ${paid['amount'].mean():,.2f}")"""),

    md("## 5. Support Ticket EDA"),
    code("""fig, axes = plt.subplots(1, 3, figsize=(15, 4))

support["category"].value_counts().plot(kind="bar", ax=axes[0], color="#fb923c")
axes[0].set_title("Ticket Categories")
axes[0].tick_params(axis="x", rotation=30)

support["priority"].value_counts().reindex(
    ["Low","Medium","High","Critical"]).plot(kind="bar", ax=axes[1],
    color=["#34d399","#fb923c","#f87171","#dc2626"])
axes[1].set_title("Priority Levels")

support["sentiment"].value_counts().plot(kind="pie", ax=axes[2],
    colors=["#34d399","#94a3b8","#f87171"], autopct="%1.1f%%")
axes[2].set_title("Sentiment")

plt.tight_layout()
plt.show()

print(f"Avg CSAT: {support['csat_score'].mean():.2f}/5")
print(f"Negative rate: {(support['sentiment']=='Negative').mean():.1%}")"""),

    md("## 6. Feature Engineering"),
    code("""from etl_pipeline import build_feature_store
import os
os.makedirs("../data/processed", exist_ok=True)

df = build_feature_store(base_path="../data")
print(f"Feature store shape: {df.shape}")
print(f"Churn rate: {df['churned'].mean():.1%}")
df.head()"""),
    code("""print("Feature summary:")
feature_cols = ["recency_days","purchase_frequency","total_revenue","engagement_score",
                "days_since_last_login","ticket_count","failed_payment_count",
                "avg_csat","tenure_days","mrr"]
df[feature_cols + ["churned"]].describe().round(2)"""),

    md("## 7. Churn Label Analysis"),
    code("""fig, axes = plt.subplots(2, 3, figsize=(15, 8))
fig.suptitle("Feature Distributions: Churned vs Retained", fontsize=13, color="#e2e8f0")

features = ["recency_days","engagement_score","days_since_last_login",
            "ticket_count","failed_payment_count","mrr"]
labels   = ["Recency (days)","Engagement Score","Days Since Login",
            "Ticket Count","Failed Payments","MRR ($)"]

for ax, feat, label in zip(axes.flat, features, labels):
    for val, color, lbl in [(0,"#34d399","Retained"),(1,"#f87171","Churned")]:
        ax.hist(df[df["churned"]==val][feat].clip(upper=df[feat].quantile(0.95)),
                bins=30, alpha=0.6, color=color, label=lbl, density=True)
    ax.set_title(label, fontsize=11)
    ax.legend(fontsize=9)

plt.tight_layout()
plt.show()"""),
    code("""# Correlation heatmap
corr_cols = ["recency_days","purchase_frequency","total_revenue","avg_order_value",
             "engagement_score","ticket_count","failed_payment_count",
             "days_since_last_login","tenure_days","mrr","churned"]
corr = df[corr_cols].corr()

fig, ax = plt.subplots(figsize=(10, 8))
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
            center=0, ax=ax, linewidths=0.3,
            annot_kws={"size": 8}, cbar_kws={"shrink": 0.8})
ax.set_title("Feature Correlation Matrix", fontsize=13, color="#e2e8f0")
plt.tight_layout()
plt.show()

print("\\nTop correlations with churn:")
print(corr["churned"].drop("churned").abs().sort_values(ascending=False).head(8))"""),
])

# ══════════════════════════════════════════════════════════════════════════════
# NOTEBOOK 2 — Model Training & Evaluation
# ══════════════════════════════════════════════════════════════════════════════
nb2 = nb([
    md("# RetentionX — Notebook 2: Churn Model Training & Evaluation\n\nEnd-to-end XGBoost model training with full evaluation suite, SHAP explainability, and scoring."),

    md("## 1. Setup"),
    code("""import sys, warnings, json
sys.path.insert(0, "../modules")
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

plt.style.use("dark_background")
plt.rcParams.update({"figure.facecolor":"#0f172a","axes.facecolor":"#1e293b",
                     "axes.edgecolor":"#334155","text.color":"#e2e8f0",
                     "axes.labelcolor":"#94a3b8","xtick.color":"#94a3b8",
                     "ytick.color":"#94a3b8","grid.color":"#334155",
                     "figure.dpi":110})
print("Ready")"""),

    md("## 2. Load Feature Store"),
    code("""df = pd.read_csv("../data/processed/feature_store.csv")
print(f"Shape: {df.shape}")
print(f"Churn rate: {df['churned'].mean():.1%}")
print(f"Churned: {df['churned'].sum():,} | Retained: {(df['churned']==0).sum():,}")"""),

    md("## 3. Train XGBoost Model"),
    code("""from churn_model import train_model, score_all_customers
import os
os.makedirs("../models", exist_ok=True)

print("Training XGBoost churn model...")
result = train_model(df)
model   = result["model"]
metrics = result["metrics"]
print("\\n✓ Training complete")"""),

    md("## 4. Model Performance Deep-Dive"),
    code("""print("=" * 40)
print("  MODEL PERFORMANCE SUMMARY")
print("=" * 40)
for k in ["accuracy","precision","recall","f1_score","roc_auc","cv_auc_mean","cv_auc_std"]:
    bar = "█" * int(metrics[k] * 20)
    print(f"  {k:15s} {metrics[k]:.4f}  {bar}")
print(f"\\n  Training samples: {metrics['train_size']:,}")
print(f"  Test samples:     {metrics['test_size']:,}")
print(f"  Features used:    {metrics['n_features']}")"""),
    code("""from sklearn.metrics import classification_report
import seaborn as sns

X_test, y_test = result["X_test"], result["y_test"]
y_pred  = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Model Evaluation", fontsize=13, color="#e2e8f0")

# ROC Curve
from sklearn.metrics import roc_curve, auc
fpr, tpr, _ = roc_curve(y_test, y_proba)
axes[0].plot(fpr, tpr, color="#6366f1", lw=2, label=f"AUC = {auc(fpr,tpr):.3f}")
axes[0].plot([0,1],[0,1], "--", color="#334155")
axes[0].fill_between(fpr, tpr, alpha=0.15, color="#6366f1")
axes[0].set_xlabel("False Positive Rate"); axes[0].set_ylabel("True Positive Rate")
axes[0].set_title("ROC Curve"); axes[0].legend()

# Confusion matrix
from sklearn.metrics import confusion_matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[1],
            xticklabels=["Retained","Churned"], yticklabels=["Retained","Churned"],
            cbar=False)
axes[1].set_xlabel("Predicted"); axes[1].set_ylabel("Actual")
axes[1].set_title("Confusion Matrix")

# Score distribution
axes[2].hist(y_proba[y_test==0], bins=30, alpha=0.6, color="#34d399", label="Retained", density=True)
axes[2].hist(y_proba[y_test==1], bins=30, alpha=0.6, color="#f87171", label="Churned",  density=True)
axes[2].axvline(0.5, color="white", linestyle="--", lw=1, label="Threshold 0.5")
axes[2].set_xlabel("Predicted Churn Probability")
axes[2].set_title("Score Distribution"); axes[2].legend()

plt.tight_layout()
plt.show()"""),

    md("## 5. Feature Importance"),
    code("""fi = pd.Series(metrics["feature_importance"]).sort_values(ascending=False)

fig, ax = plt.subplots(figsize=(10, 7))
colors = ["#f87171" if i < 5 else "#6366f1" if i < 12 else "#334155" for i in range(len(fi))]
fi.head(20).sort_values().plot(kind="barh", ax=ax, color=colors[:20][::-1])
ax.set_title("XGBoost Feature Importances (Top 20)", fontsize=13, color="#e2e8f0")
ax.set_xlabel("Importance Score")

for i, v in enumerate(fi.head(20).sort_values().values):
    ax.text(v + 0.001, i, f"{v:.4f}", va="center", fontsize=8, color="#94a3b8")

plt.tight_layout()
plt.show()"""),

    md("## 6. SHAP Explainability"),
    code("""import shap

feature_cols = model.get_booster().feature_names
X_all = df[feature_cols].fillna(0).copy()
for col in X_all.columns:
    X_all[col] = X_all[col].clip(upper=X_all[col].quantile(0.99) * 2)

explainer  = shap.TreeExplainer(model)
X_sample   = X_all.sample(800, random_state=42)
shap_vals  = explainer.shap_values(X_sample)

print(f"SHAP values shape: {shap_vals.shape}")
print(f"Base value: {explainer.expected_value:.4f}")"""),
    code("""# Global SHAP bar chart (matplotlib)
mean_abs = np.abs(shap_vals).mean(axis=0)
shap_importance = pd.Series(mean_abs, index=X_sample.columns).sort_values(ascending=False)

display_names = {
    "recency_days":"Days Since Last Purchase","days_since_last_login":"Days Since Login",
    "failed_payment_count":"Failed Payments","engagement_score":"Engagement Score",
    "total_revenue":"Total Revenue","ticket_count":"Ticket Count",
    "tenure_days":"Customer Tenure","mrr":"MRR","logins_last_90d":"Logins (90d)",
    "avg_csat":"Avg CSAT Score","purchase_frequency":"Purchase Frequency",
    "revenue_last_90d":"Revenue (90d)","complaint_rate":"Complaint Rate",
    "avg_monthly_logins":"Avg Monthly Logins","plan_tier":"Plan Tier",
}

top = shap_importance.head(12)
labels = [display_names.get(f, f) for f in top.index]

fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.barh(range(len(top)), top.values[::-1],
               color=["#f87171" if i < 4 else "#6366f1" for i in range(len(top))][::-1])
ax.set_yticks(range(len(top)))
ax.set_yticklabels(labels[::-1], fontsize=10)
ax.set_xlabel("Mean |SHAP Value|")
ax.set_title("Global Feature Importance (SHAP)", fontsize=13, color="#e2e8f0")
for i, v in enumerate(top.values[::-1]):
    ax.text(v + 0.001, i, f"{v:.4f}", va="center", fontsize=9, color="#94a3b8")
plt.tight_layout()
plt.show()"""),
    code("""# Customer-level waterfall explanation
from explainability import explain_customer, load_model_and_data
import os
os.makedirs("../models", exist_ok=True)

scores = score_all_customers(df, model)
model2, df2, scores2 = load_model_and_data()

high_risk_id = scores[scores["churn_risk"] == "High"].iloc[0]["customer_id"]
exp = explain_customer(high_risk_id, df2, model2, scores2, top_n=8)

print(f"Customer:    {exp['customer_id']}")
print(f"Churn Risk:  {exp['churn_risk']} ({exp['churn_probability']:.1f}%)")
print()
print("Top Churn Drivers:")
for d in exp["drivers"][:5]:
    bar = "▓" * int(abs(d["shap_value"]) * 100)
    print(f"  {d['display_name']:35s}  val={d['feature_value']:>8.2f}  {bar}")"""),

    md("## 7. Score All Customers"),
    code("""scores = score_all_customers(df, model)
print(scores["churn_risk"].value_counts())
print(f"\\nRevenue at risk (High): ${df.merge(scores).query('churn_risk==\"High\"')['mrr'].sum():,.0f}")"""),
    code("""fig, axes = plt.subplots(1, 2, figsize=(12, 4))

scores["churn_probability"].hist(bins=40, ax=axes[0], color="#6366f1", edgecolor="none")
axes[0].set_title("Churn Probability Distribution")
axes[0].set_xlabel("Churn Probability (%)")

risk_colors = {"Low":"#34d399","Medium":"#fb923c","High":"#f87171"}
scores["churn_risk"].value_counts().reindex(["Low","Medium","High"]).plot(
    kind="bar", ax=axes[1],
    color=[risk_colors[r] for r in ["Low","Medium","High"]])
axes[1].set_title("Risk Category Distribution")
axes[1].tick_params(axis="x", rotation=0)

plt.tight_layout()
plt.show()"""),
])

# ══════════════════════════════════════════════════════════════════════════════
# NOTEBOOK 3 — Segmentation, Recommendations & Revenue Simulation
# ══════════════════════════════════════════════════════════════════════════════
nb3 = nb([
    md("# RetentionX — Notebook 3: Segmentation, Recommendations & Revenue Simulation\n\nRFM scoring, K-Means clustering, personalised retention actions, and what-if financial modelling."),

    md("## 1. Setup"),
    code("""import sys, warnings
sys.path.insert(0, "../modules")
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns

plt.style.use("dark_background")
plt.rcParams.update({"figure.facecolor":"#0f172a","axes.facecolor":"#1e293b",
                     "axes.edgecolor":"#334155","text.color":"#e2e8f0",
                     "axes.labelcolor":"#94a3b8","xtick.color":"#94a3b8",
                     "ytick.color":"#94a3b8","grid.color":"#334155","figure.dpi":110})

df     = pd.read_csv("../data/processed/feature_store.csv")
scores = pd.read_csv("../models/churn_scores.csv")
print(f"Customers: {len(df):,} | Churn rate: {df['churned'].mean():.1%}")"""),

    md("## 2. RFM Segmentation"),
    code("""from segmentation import compute_rfm_scores, assign_rfm_segment, build_segmentation

rfm = compute_rfm_scores(df)
rfm["rfm_segment"] = rfm.apply(assign_rfm_segment, axis=1)

seg_summary = rfm.merge(df[["customer_id","total_revenue","mrr","churned"]], on="customer_id")

print("Segment Distribution:")
seg_counts = seg_summary["rfm_segment"].value_counts()
for seg, cnt in seg_counts.items():
    pct = cnt / len(seg_counts.sum()) * 100 if len(seg_counts) else 0
    print(f"  {seg:25s}: {cnt:4,}")"""),
    code("""# RFM score distributions
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, score, color, title in zip(
    axes, ["R_score","F_score","M_score"],
    ["#f87171","#34d399","#818cf8"],
    ["Recency Score (R)","Frequency Score (F)","Monetary Score (M)"]
):
    rfm[score].value_counts().sort_index().plot(kind="bar", ax=ax, color=color)
    ax.set_title(title); ax.set_xlabel("Score (1=Low, 5=High)")
    ax.tick_params(axis="x", rotation=0)
plt.suptitle("RFM Score Distributions", y=1.02, fontsize=13, color="#e2e8f0")
plt.tight_layout(); plt.show()"""),
    code("""# Segment treemap via squarify
try:
    import squarify
    seg_rev = seg_summary.groupby("rfm_segment")["total_revenue"].sum().sort_values(ascending=False)
    churn_rates = seg_summary.groupby("rfm_segment")["churned"].mean()

    colors_map = {
        "Champions":"#818cf8","Loyal Customers":"#34d399","Potential Loyalists":"#38bdf8",
        "At-Risk Customers":"#fb923c","Lost Customers":"#f87171","Hibernating":"#94a3b8",
        "Recent Customers":"#a78bfa","Need Attention":"#fbbf24","Promising":"#6ee7b7",
        "Cannot Lose Them":"#f472b6",
    }
    fig, ax = plt.subplots(figsize=(12, 6))
    squarify.plot(
        sizes=seg_rev.values,
        label=[f"{s}\\n${v/1e3:.0f}K\\nChurn: {churn_rates[s]:.0%}" for s,v in seg_rev.items()],
        color=[colors_map.get(s,"#6366f1") for s in seg_rev.index],
        alpha=0.85, ax=ax, text_kwargs={"fontsize":8,"color":"white"}
    )
    ax.set_title("Customer Segments by Revenue (Treemap)", fontsize=13, color="#e2e8f0")
    ax.axis("off"); plt.tight_layout(); plt.show()
except ImportError:
    print("Install squarify for treemap: pip install squarify")
    seg_rev.plot(kind="barh", color="#6366f1", figsize=(10,5))
    plt.title("Revenue by Segment"); plt.tight_layout(); plt.show()"""),

    md("## 3. K-Means Clustering"),
    code("""from segmentation import run_kmeans_segmentation

clusters = run_kmeans_segmentation(df, n_clusters=5)
print("Cluster distribution:")
print(clusters["cluster_name"].value_counts())"""),
    code("""cluster_df = df.merge(clusters, on="customer_id")
cluster_agg = cluster_df.groupby("cluster_name").agg(
    Customers=("customer_id","count"),
    Avg_Revenue=("total_revenue","mean"),
    Avg_Engagement=("engagement_score","mean"),
    Avg_MRR=("mrr","mean"),
    Churn_Rate=("churned","mean"),
).round(2)

# Scatter: Engagement vs Revenue bubble chart
cluster_colors = {
    "High-Value Active":"#818cf8","Engaged Mid-Tier":"#34d399",
    "At-Risk Low-Usage":"#fb923c","New & Growing":"#38bdf8","Churned / Dormant":"#f87171",
}
fig, ax = plt.subplots(figsize=(9, 6))
for name, row in cluster_agg.iterrows():
    color = cluster_colors.get(name, "#6366f1")
    ax.scatter(row["Avg_Engagement"], row["Avg_Revenue"],
               s=row["Customers"] * 0.5, color=color, alpha=0.85, label=name)
    ax.annotate(name, (row["Avg_Engagement"], row["Avg_Revenue"]),
                textcoords="offset points", xytext=(6, 4), fontsize=8, color=color)

ax.set_xlabel("Avg Engagement Score"); ax.set_ylabel("Avg Revenue ($)")
ax.set_title("K-Means Clusters: Engagement vs Revenue", fontsize=13, color="#e2e8f0")
ax.legend(fontsize=8, loc="upper left"); plt.tight_layout(); plt.show()"""),

    md("## 4. Churn Rate by Segment"),
    code("""seg_churn = seg_summary.merge(scores, on="customer_id") \
    .groupby("rfm_segment")["churn_probability"].mean() \
    .sort_values(ascending=False)

fig, ax = plt.subplots(figsize=(10, 5))
colors = ["#f87171" if v > 60 else "#fb923c" if v > 40 else "#34d399" for v in seg_churn.values]
seg_churn.plot(kind="bar", ax=ax, color=colors)
ax.set_title("Avg Churn Probability by RFM Segment", fontsize=13, color="#e2e8f0")
ax.set_ylabel("Avg Churn Probability (%)")
ax.yaxis.set_major_formatter(mtick.PercentFormatter())
ax.axhline(50, color="white", linestyle="--", lw=1, alpha=0.5, label="50% threshold")
ax.tick_params(axis="x", rotation=35); ax.legend()
plt.tight_layout(); plt.show()"""),

    md("## 5. Retention Recommendations"),
    code("""from recommendation_engine import build_recommendations, get_customer_recommendations

recs = build_recommendations(df, scores, top_n=3)
print("Action distribution (top recommendations):")
top1 = recs[recs["recommendation_rank"] == 1]
print(top1["action_title"].value_counts().head(8).to_string())"""),
    code("""# Recommendation coverage by urgency
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

urgency_colors = {"Critical":"#dc2626","High":"#fb923c","Medium":"#38bdf8","Low":"#34d399"}
top1["urgency"].value_counts().reindex(["Critical","High","Medium","Low"]).plot(
    kind="bar", ax=axes[0],
    color=[urgency_colors[u] for u in ["Critical","High","Medium","Low"]])
axes[0].set_title("Actions by Urgency"); axes[0].tick_params(axis="x", rotation=0)

top1.groupby("churn_risk")["estimated_lift"].mean().mul(100).plot(
    kind="bar", ax=axes[1], color=["#34d399","#fb923c","#f87171"])
axes[1].set_title("Avg Retention Lift by Risk Tier")
axes[1].set_ylabel("Estimated Lift (%)")
axes[1].tick_params(axis="x", rotation=0)

plt.suptitle("Recommendation Engine Analysis", y=1.02, fontsize=13, color="#e2e8f0")
plt.tight_layout(); plt.show()"""),
    code("""# Example: high-risk customer recommendations
high_risk_customer = scores[scores["churn_risk"]=="High"].iloc[2]["customer_id"]
reco = get_customer_recommendations(high_risk_customer, df, scores, top_n=5)

print(f"Customer: {reco['customer_id']}")
print(f"Churn:    {reco['churn_risk']} ({reco['churn_probability']:.1f}%)")
print()
for i, action in enumerate(reco["recommendations"], 1):
    print(f"  [{i}] {action['icon']} {action['title']}")
    print(f"      {action['description'][:70]}...")
    print(f"      Urgency: {action['urgency']} | Lift: {action['estimated_retention_lift']*100:.0f}%")
    print()"""),

    md("## 6. Revenue Impact Simulation"),
    code("""from revenue_simulator import STRATEGIES, simulate_strategy, compare_strategies

summary, full_results = compare_strategies(df, scores, simulation_months=12)
print("Strategy comparison (sorted by ROI):")
print(summary[["strategy_name","customers_retained","cumulative_revenue_saved",
               "total_cost","net_revenue","roi_percent"]].to_string(index=False))"""),
    code("""# ROI comparison chart
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
colors = ["#818cf8","#34d399","#38bdf8","#fbbf24","#f472b6"]

summary_sorted = summary.sort_values("roi_percent", ascending=True)
summary_sorted["roi_percent"].plot(kind="barh", ax=axes[0], color=colors)
axes[0].set_yticklabels(summary_sorted["strategy_name"])
axes[0].set_title("ROI by Strategy"); axes[0].set_xlabel("ROI (%)")
for i, v in enumerate(summary_sorted["roi_percent"]):
    axes[0].text(v + 10, i, f"{v:.0f}%", va="center", fontsize=9)

summary_sorted2 = summary.sort_values("net_revenue", ascending=True)
(summary_sorted2["net_revenue"] / 1000).plot(kind="barh", ax=axes[1], color=colors)
axes[1].set_yticklabels(summary_sorted2["strategy_name"])
axes[1].set_title("Net Revenue Saved"); axes[1].set_xlabel("Net Revenue ($K)")

plt.suptitle("Retention Strategy Simulation Results", y=1.02, fontsize=13, color="#e2e8f0")
plt.tight_layout(); plt.show()"""),
    code("""# Monthly projection for best ROI strategy
best_strategy_id = summary.loc[summary["roi_percent"].idxmax(), "strategy_id"]
best_result = next(r for r in full_results if r["strategy_id"] == best_strategy_id)
mp = pd.DataFrame(best_result["monthly_projection"])

fig, ax = plt.subplots(figsize=(11, 5))
ax.bar(mp["month"], mp["revenue_saved"] / 1000, label="Revenue Saved ($K)", color="#34d399", alpha=0.8)
ax.bar(mp["month"], -mp["cost"] / 1000, label="Campaign Cost ($K)", color="#f87171", alpha=0.8)
ax2 = ax.twinx()
ax2.plot(mp["month"], mp["cumulative_net"] / 1000, color="#818cf8", lw=2.5,
         marker="o", markersize=4, label="Cumulative Net ($K)")
ax2.set_ylabel("Cumulative Net ($K)", color="#818cf8")
ax2.tick_params(axis="y", colors="#818cf8")

ax.set_title(f"Monthly Projection — {best_result['strategy_name']} (Best ROI)", fontsize=13, color="#e2e8f0")
ax.set_xlabel("Month"); ax.set_ylabel("Revenue / Cost ($K)")
ax.axhline(0, color="#334155", lw=0.8)

lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=9)
plt.tight_layout(); plt.show()

print(f"Strategy: {best_result['strategy_name']}")
print(f"ROI: {best_result['roi_percent']:.0f}%")
print(f"Net Revenue: ${best_result['net_revenue']:,.0f}")
print(f"Customers Retained: {best_result['customers_retained']:,}")"""),

    md("## 7. Final Summary"),
    code("""import json
with open("../models/model_metrics.json") as f:
    m = json.load(f)

print("=" * 55)
print("  RETENTIONX — PROJECT SUMMARY")
print("=" * 55)
print(f"  Customers analysed:      {len(df):,}")
print(f"  Overall churn rate:      {df['churned'].mean():.1%}")
print(f"  High-risk customers:     {(scores['churn_risk']=='High').sum():,}")
print(f"  MRR at risk:             ${df.merge(scores).query('churn_risk==\"High\"')['mrr'].sum():,.0f}")
print()
print("  Model Performance:")
print(f"    Accuracy:   {m['accuracy']:.3f}")
print(f"    ROC-AUC:    {m['roc_auc']:.3f}")
print(f"    F1 Score:   {m['f1_score']:.3f}")
print()
best = summary.loc[summary["roi_percent"].idxmax()]
print(f"  Best Strategy:           {best['strategy_name']}")
print(f"    ROI:                   {best['roi_percent']:.0f}%")
print(f"    Customers retained:    {int(best['customers_retained']):,}")
print(f"    Net revenue saved:     ${best['net_revenue']:,.0f}")
print("=" * 55)"""),
])


# ─── Write notebooks ──────────────────────────────────────────────────────────
notebooks = [
    ("01_eda_and_feature_engineering.ipynb", nb1),
    ("02_churn_model_training.ipynb",        nb2),
    ("03_segmentation_and_recommendations.ipynb", nb3),
]

for fname, notebook in notebooks:
    path = OUT / fname
    nbf.write(notebook, str(path))
    print(f"✓ Written: {path}")

print(f"\nAll 3 notebooks written to {OUT}")
