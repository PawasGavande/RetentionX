"""
RetentionX — Streamlit Application
Main entry point with multi-page navigation.
"""

import streamlit as st
import sys
import os

sys.path.insert(0, "/home/claude/retentionx/modules")

st.set_page_config(
    page_title="RetentionX",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Global ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
    border-right: 1px solid #334155;
}
[data-testid="stSidebar"] * { color: #e2e8f0 !important; }
[data-testid="stSidebar"] .stRadio label {
    padding: 10px 14px !important;
    border-radius: 8px !important;
    margin: 3px 0 !important;
    cursor: pointer !important;
    transition: background 0.2s !important;
    display: block !important;
    font-weight: 500 !important;
}
[data-testid="stSidebar"] .stRadio label:hover {
    background: rgba(99,102,241,0.2) !important;
}

/* ── Metric cards ── */
.metric-card {
    background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
    border: 1px solid #334155;
    border-radius: 14px;
    padding: 22px 20px 18px 20px;
    text-align: center;
    transition: transform 0.2s, box-shadow 0.2s;
}
.metric-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 8px 32px rgba(99,102,241,0.15);
}
.metric-card .metric-value {
    font-size: 2.1rem;
    font-weight: 700;
    color: #818cf8;
    line-height: 1.1;
    margin: 6px 0 4px 0;
}
.metric-card .metric-label {
    font-size: 0.78rem;
    color: #94a3b8;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    font-weight: 500;
}
.metric-card .metric-delta {
    font-size: 0.8rem;
    margin-top: 6px;
    font-weight: 600;
}
.metric-card .delta-up   { color: #f87171; }
.metric-card .delta-down { color: #34d399; }

/* ── Risk badges ── */
.risk-high   { background:#fef2f2; color:#dc2626; border:1px solid #fca5a5; padding:3px 10px; border-radius:20px; font-size:0.8rem; font-weight:600; }
.risk-medium { background:#fffbeb; color:#d97706; border:1px solid #fcd34d; padding:3px 10px; border-radius:20px; font-size:0.8rem; font-weight:600; }
.risk-low    { background:#f0fdf4; color:#16a34a; border:1px solid #86efac; padding:3px 10px; border-radius:20px; font-size:0.8rem; font-weight:600; }

/* ── Section headers ── */
.section-header {
    display: flex; align-items: center; gap: 10px;
    font-size: 1.2rem; font-weight: 700; color: #f1f5f9;
    margin: 24px 0 16px 0; padding-bottom: 10px;
    border-bottom: 1px solid #334155;
}

/* ── Action cards ── */
.action-card {
    background: #1e293b; border: 1px solid #334155;
    border-radius: 12px; padding: 16px 18px; margin-bottom: 10px;
    border-left: 4px solid #6366f1;
    transition: border-color 0.2s;
}
.action-card:hover { border-left-color: #818cf8; }
.action-card .action-title { font-weight: 700; color: #e2e8f0; font-size: 0.95rem; }
.action-card .action-meta  { color: #94a3b8; font-size: 0.8rem; margin-top: 4px; }

/* ── Table styling ── */
.stDataFrame { border-radius: 10px; overflow: hidden; }

/* ── Hide Streamlit branding ── */
#MainMenu { visibility: hidden; }
footer    { visibility: hidden; }
header    { visibility: hidden; }

/* ── Page title ── */
.page-title {
    font-size: 1.9rem; font-weight: 800; color: #f1f5f9;
    margin-bottom: 4px; letter-spacing: -0.02em;
}
.page-subtitle { color: #94a3b8; font-size: 0.95rem; margin-bottom: 24px; }
</style>
""", unsafe_allow_html=True)


# ─── Data loader (cached) ────────────────────────────────────────────────────
@st.cache_data(ttl=3600)
def load_all_data():
    import pandas as pd, json
    base = "/home/claude/retentionx"

    df       = pd.read_csv(f"{base}/data/processed/feature_store.csv")
    scores   = pd.read_csv(f"{base}/models/churn_scores.csv")
    seg      = pd.read_csv(f"{base}/data/processed/segmentation.csv")
    recs     = pd.read_csv(f"{base}/data/processed/recommendations.csv")
    sim      = pd.read_csv(f"{base}/data/processed/strategy_comparison.csv")
    shap_df  = pd.read_csv(f"{base}/models/global_shap.csv")

    with open(f"{base}/models/model_metrics.json") as f:
        metrics = json.load(f)

    # Merge segmentation into main df
    merged = df.merge(
        seg[["customer_id", "R_score", "F_score", "M_score", "RFM_score",
             "rfm_segment", "cluster_id", "cluster_name"]],
        on="customer_id", how="left"
    ).merge(scores[["customer_id", "churn_probability", "churn_risk"]], on="customer_id", how="left")

    return {
        "df": merged, "scores": scores, "seg": seg,
        "recs": recs, "sim": sim, "shap": shap_df, "metrics": metrics
    }


@st.cache_resource
def load_model():
    import joblib
    return joblib.load("/home/claude/retentionx/models/xgb_churn_model.pkl")


# ─── Sidebar navigation ──────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 16px 0 24px 0;'>
        <div style='font-size:2.2rem;'>🔮</div>
        <div style='font-size:1.3rem; font-weight:800; color:#818cf8; letter-spacing:-0.02em;'>RetentionX</div>
        <div style='font-size:0.72rem; color:#64748b; font-weight:500; letter-spacing:0.08em; text-transform:uppercase; margin-top:2px;'>Predictive Retention Platform</div>
    </div>
    """, unsafe_allow_html=True)

    nav_options = [
        "📊  Executive Dashboard",
        "🔍  Customer Lookup",
        "🤖  Churn Prediction",
        "🧩  Segmentation Analysis",
        "🔬  Explainable AI",
        "💡  Retention Recommendations",
        "💰  Revenue Impact Simulator",
    ]

    page = st.radio("Navigation", nav_options, label_visibility="collapsed")

    st.markdown("---")
    data = load_all_data()
    total_at_risk = (data["df"]["churn_risk"] == "High").sum()
    revenue_at_risk = data["df"][data["df"]["churn_risk"] == "High"]["mrr"].sum()

    st.markdown(f"""
    <div style='background:#0f172a; border:1px solid #334155; border-radius:10px; padding:14px; margin-top:8px;'>
        <div style='color:#64748b; font-size:0.7rem; text-transform:uppercase; letter-spacing:0.08em; font-weight:600;'>System Status</div>
        <div style='display:flex; justify-content:space-between; margin-top:10px;'>
            <span style='color:#94a3b8; font-size:0.8rem;'>High-Risk</span>
            <span style='color:#f87171; font-weight:700; font-size:0.8rem;'>{total_at_risk:,}</span>
        </div>
        <div style='display:flex; justify-content:space-between; margin-top:6px;'>
            <span style='color:#94a3b8; font-size:0.8rem;'>MRR at Risk</span>
            <span style='color:#fb923c; font-weight:700; font-size:0.8rem;'>${revenue_at_risk:,.0f}</span>
        </div>
        <div style='display:flex; justify-content:space-between; margin-top:6px;'>
            <span style='color:#94a3b8; font-size:0.8rem;'>Model AUC</span>
            <span style='color:#34d399; font-weight:700; font-size:0.8rem;'>{data["metrics"]["roc_auc"]:.3f}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)


# ─── Page router ─────────────────────────────────────────────────────────────
page_key = page.split("  ")[1].strip()

if page_key == "Executive Dashboard":
    from pages.dashboard import render
elif page_key == "Customer Lookup":
    from pages.customer_lookup import render
elif page_key == "Churn Prediction":
    from pages.churn_prediction import render
elif page_key == "Segmentation Analysis":
    from pages.segmentation import render
elif page_key == "Explainable AI":
    from pages.explainability import render
elif page_key == "Retention Recommendations":
    from pages.recommendations import render
elif page_key == "Revenue Impact Simulator":
    from pages.simulator import render
else:
    from pages.dashboard import render

render(data, load_model)
