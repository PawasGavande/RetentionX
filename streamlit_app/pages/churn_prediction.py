"""RetentionX — Churn Prediction Page"""
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import json

COLORS = {"primary":"#6366f1","success":"#34d399","warning":"#fb923c","danger":"#f87171",
          "info":"#38bdf8","bg":"#0f172a","card":"#1e293b","border":"#334155",
          "text":"#e2e8f0","muted":"#94a3b8"}
PLOT_LAYOUT = dict(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                   font=dict(family="Inter", color=COLORS["text"]), margin=dict(l=10,r=10,t=30,b=10))


def render(data: dict, load_model):
    df      = data["df"]
    scores  = data["scores"]
    metrics = data["metrics"]

    st.markdown('<div class="page-title">🤖 Churn Prediction</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">XGBoost model performance, score distribution, and customer churn probabilities.</div>', unsafe_allow_html=True)

    # ── Model Metrics ────────────────────────────────────────────────────────
    st.markdown('<div class="section-header">📊 Model Performance Metrics</div>', unsafe_allow_html=True)
    m1,m2,m3,m4,m5,m6 = st.columns(6)
    kpis = [
        ("Accuracy",  metrics["accuracy"]),
        ("Precision", metrics["precision"]),
        ("Recall",    metrics["recall"]),
        ("F1 Score",  metrics["f1_score"]),
        ("ROC-AUC",   metrics["roc_auc"]),
        ("CV AUC",    metrics["cv_auc_mean"]),
    ]
    for col, (label, val) in zip([m1,m2,m3,m4,m5,m6], kpis):
        color = COLORS["success"] if val >= 0.8 else COLORS["warning"] if val >= 0.7 else COLORS["danger"]
        with col:
            st.markdown(f"""
            <div class='metric-card'>
                <div class='metric-label'>{label}</div>
                <div class='metric-value' style='font-size:1.4rem; color:{color};'>{val:.3f}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── ROC Curve + Confusion Matrix ─────────────────────────────────────────
    col_roc, col_cm = st.columns(2)

    with col_roc:
        st.markdown('<div class="section-header">ROC Curve</div>', unsafe_allow_html=True)
        roc = metrics.get("roc_curve", {})
        if roc:
            fig_roc = go.Figure()
            fig_roc.add_trace(go.Scatter(
                x=[0]+roc["fpr"]+[1], y=[0]+roc["tpr"]+[1],
                mode="lines", line=dict(color=COLORS["primary"], width=2.5),
                fill="tozeroy", fillcolor="rgba(99,102,241,0.1)",
                name=f"AUC = {metrics['roc_auc']:.3f}",
            ))
            fig_roc.add_trace(go.Scatter(
                x=[0,1], y=[0,1], mode="lines",
                line=dict(color=COLORS["muted"], width=1, dash="dash"), name="Random",
            ))
            fig_roc.update_layout(
                **PLOT_LAYOUT, height=300,
                xaxis=dict(title="False Positive Rate", color=COLORS["muted"], gridcolor="#1e293b"),
                yaxis=dict(title="True Positive Rate", color=COLORS["muted"], gridcolor="#1e293b"),
                legend=dict(x=0.6, y=0.1, bgcolor="rgba(0,0,0,0)"),
            )
            st.plotly_chart(fig_roc, use_container_width=True)

    with col_cm:
        st.markdown('<div class="section-header">Confusion Matrix (Test Set)</div>', unsafe_allow_html=True)
        cm = metrics.get("confusion_matrix", [[0,0],[0,0]])
        labels = ["Retained (0)", "Churned (1)"]
        fig_cm = px.imshow(
            cm, x=labels, y=labels,
            text_auto=True, color_continuous_scale=[[0,"#0f172a"],[0.5,"#4338ca"],[1,"#818cf8"]],
            aspect="auto",
        )
        fig_cm.update_layout(**PLOT_LAYOUT, height=300,
            xaxis=dict(title="Predicted", color=COLORS["muted"]),
            yaxis=dict(title="Actual", color=COLORS["muted"]),
            coloraxis_showscale=False,
        )
        st.plotly_chart(fig_cm, use_container_width=True)

    # ── Score Distribution ───────────────────────────────────────────────────
    st.markdown('<div class="section-header">📈 Churn Probability Distribution</div>', unsafe_allow_html=True)
    col_hist, col_stats = st.columns([2, 1])

    with col_hist:
        fig_dist = go.Figure()
        for risk, color in [("Low", COLORS["success"]), ("Medium", COLORS["warning"]), ("High", COLORS["danger"])]:
            subset = df[df["churn_risk"] == risk]["churn_probability"]
            fig_dist.add_trace(go.Histogram(
                x=subset, nbinsx=30, name=risk, marker_color=color, opacity=0.8,
            ))
        fig_dist.update_layout(
            **PLOT_LAYOUT, height=300, barmode="stack",
            xaxis=dict(title="Churn Probability (%)", color=COLORS["muted"], gridcolor="#1e293b"),
            yaxis=dict(title="Customers", color=COLORS["muted"], gridcolor="#1e293b"),
            legend=dict(bgcolor="rgba(0,0,0,0)"),
        )
        st.plotly_chart(fig_dist, use_container_width=True)

    with col_stats:
        st.markdown(f"""
        <div style='background:#1e293b;border:1px solid #334155;border-radius:12px;padding:20px;'>
            <div style='color:#64748b;font-size:0.72rem;text-transform:uppercase;letter-spacing:.08em;font-weight:600;margin-bottom:14px;'>Score Summary</div>
            {"".join([
                f'<div style="display:flex;justify-content:space-between;padding:8px 0;border-bottom:1px solid #334155;">'
                f'<span style="color:#94a3b8;font-size:0.85rem;">{label}</span>'
                f'<span style="color:#e2e8f0;font-weight:700;font-size:0.85rem;">{val}</span>'
                f'</div>'
                for label, val in [
                    ("Total Customers", f"{len(df):,}"),
                    ("Avg Probability", f"{df['churn_probability'].mean():.1f}%"),
                    ("Median Probability", f"{df['churn_probability'].median():.1f}%"),
                    ("High Risk (>60%)", f"{(df['churn_risk']=='High').sum():,}"),
                    ("Medium Risk", f"{(df['churn_risk']=='Medium').sum():,}"),
                    ("Low Risk (<30%)", f"{(df['churn_risk']=='Low').sum():,}"),
                    ("Train Size", f"{metrics['train_size']:,}"),
                    ("Features Used", f"{metrics['n_features']}"),
                ]
            ])}
        </div>
        """, unsafe_allow_html=True)

    # ── Customer Scores Table ────────────────────────────────────────────────
    st.markdown('<div class="section-header">📋 Customer Churn Scores</div>', unsafe_allow_html=True)

    col_filter1, col_filter2, col_filter3 = st.columns(3)
    with col_filter1:
        risk_filter = st.multiselect("Risk Level", ["High","Medium","Low"], default=["High","Medium"])
    with col_filter2:
        seg_filter = st.multiselect("Plan", df["plan"].unique().tolist(), default=[])
    with col_filter3:
        min_prob = st.slider("Min Churn Probability", 0, 100, 40)

    filtered = df.copy()
    if risk_filter:
        filtered = filtered[filtered["churn_risk"].isin(risk_filter)]
    if seg_filter:
        filtered = filtered[filtered["plan"].isin(seg_filter)]
    filtered = filtered[filtered["churn_probability"] >= min_prob]

    display = filtered[["customer_id","segment","plan","mrr","churn_probability","churn_risk",
                         "tenure_days","engagement_score","rfm_segment"]].copy()
    display = display.sort_values("churn_probability", ascending=False)
    display["churn_probability"] = display["churn_probability"].map(lambda x: f"{x:.1f}%")
    display["mrr"] = display["mrr"].map(lambda x: f"${x:,.0f}")
    display.columns = [c.replace("_"," ").title() for c in display.columns]

    st.caption(f"Showing {len(display):,} customers")
    st.dataframe(display.head(500), use_container_width=True, height=380)
