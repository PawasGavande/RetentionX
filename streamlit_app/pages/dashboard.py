"""
RetentionX — Executive Dashboard Page
"""
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots


COLORS = {
    "primary":   "#6366f1",
    "success":   "#34d399",
    "warning":   "#fb923c",
    "danger":    "#f87171",
    "info":      "#38bdf8",
    "bg":        "#0f172a",
    "card":      "#1e293b",
    "border":    "#334155",
    "text":      "#e2e8f0",
    "muted":     "#94a3b8",
}

PLOT_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter", color=COLORS["text"]),
    margin=dict(l=10, r=10, t=30, b=10),
)

SEGMENT_COLORS = {
    "Champions":           "#818cf8",
    "Loyal Customers":     "#34d399",
    "Potential Loyalists": "#38bdf8",
    "At-Risk Customers":   "#fb923c",
    "Lost Customers":      "#f87171",
    "Hibernating":         "#94a3b8",
    "Recent Customers":    "#a78bfa",
    "Need Attention":      "#fbbf24",
    "Promising":           "#6ee7b7",
    "Cannot Lose Them":    "#f472b6",
}


def metric_card(label, value, delta=None, delta_good=False, prefix="", suffix=""):
    delta_html = ""
    if delta is not None:
        cls = "delta-down" if delta_good else "delta-up"
        arrow = "↓" if delta_good else "↑"
        delta_html = f'<div class="metric-delta {cls}">{arrow} {delta}</div>'
    return f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{prefix}{value}{suffix}</div>
        {delta_html}
    </div>
    """


def render(data: dict, load_model):
    df      = data["df"]
    metrics = data["metrics"]
    shap    = data["shap"]

    st.markdown('<div class="page-title">Executive Dashboard</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Real-time customer retention intelligence across your entire customer base</div>', unsafe_allow_html=True)

    # ── KPI Row ──────────────────────────────────────────────────────────────
    total_customers  = len(df)
    active_customers = (df["churn_risk"] != "High").sum()
    churn_rate       = df["churned"].mean()
    high_risk_n      = (df["churn_risk"] == "High").sum()
    revenue_at_risk  = df[df["churn_risk"] == "High"]["mrr"].sum()
    total_mrr        = df["mrr"].sum()
    avg_engagement   = df["engagement_score"].mean()

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.markdown(metric_card("Total Customers", f"{total_customers:,}"), unsafe_allow_html=True)
    with c2:
        st.markdown(metric_card("Active Customers", f"{active_customers:,}", delta_good=True), unsafe_allow_html=True)
    with c3:
        st.markdown(metric_card("Churn Rate", f"{churn_rate:.1%}", delta=f"{churn_rate:.1%}", delta_good=False), unsafe_allow_html=True)
    with c4:
        st.markdown(metric_card("High-Risk Customers", f"{high_risk_n:,}", delta=f"{high_risk_n:,}", delta_good=False), unsafe_allow_html=True)
    with c5:
        st.markdown(metric_card("MRR at Risk", f"${revenue_at_risk:,.0f}", delta=f"${revenue_at_risk:,.0f}", delta_good=False), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Row 2: Churn Risk Distribution + Segment Donut ───────────────────────
    col_left, col_right = st.columns([1.2, 1])

    with col_left:
        st.markdown('<div class="section-header">📊 Churn Risk Distribution</div>', unsafe_allow_html=True)
        risk_counts = df["churn_risk"].value_counts().reindex(["Low", "Medium", "High"]).fillna(0)
        fig_risk = go.Figure(go.Bar(
            x=risk_counts.index,
            y=risk_counts.values,
            marker_color=[COLORS["success"], COLORS["warning"], COLORS["danger"]],
            text=risk_counts.values.astype(int),
            textposition="outside",
            textfont=dict(color=COLORS["text"], size=13),
        ))
        fig_risk.update_layout(
            **PLOT_LAYOUT,
            height=280,
            xaxis=dict(showgrid=False, color=COLORS["muted"]),
            yaxis=dict(showgrid=True, gridcolor="#1e293b", color=COLORS["muted"]),
            showlegend=False,
        )
        st.plotly_chart(fig_risk, use_container_width=True)

    with col_right:
        st.markdown('<div class="section-header">🧩 Customer Segments</div>', unsafe_allow_html=True)
        seg_counts = df["rfm_segment"].value_counts()
        fig_seg = px.pie(
            values=seg_counts.values,
            names=seg_counts.index,
            hole=0.55,
            color=seg_counts.index,
            color_discrete_map=SEGMENT_COLORS,
        )
        fig_seg.update_traces(textinfo="percent", textfont_size=11)
        fig_seg.update_layout(
            **PLOT_LAYOUT,
            height=280,
            showlegend=True,
            legend=dict(font=dict(size=10), orientation="v", x=1.05),
        )
        st.plotly_chart(fig_seg, use_container_width=True)

    # ── Row 3: Revenue by Segment + SHAP Top Drivers ─────────────────────────
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown('<div class="section-header">💰 Revenue by RFM Segment</div>', unsafe_allow_html=True)
        rev_seg = df.groupby("rfm_segment")["total_revenue"].sum().sort_values(ascending=True)
        fig_rev = go.Figure(go.Bar(
            x=rev_seg.values,
            y=rev_seg.index,
            orientation="h",
            marker=dict(
                color=rev_seg.values,
                colorscale=[[0, "#1e293b"], [0.5, "#6366f1"], [1, "#818cf8"]],
            ),
            text=[f"${v/1e3:.0f}K" for v in rev_seg.values],
            textposition="outside",
            textfont=dict(color=COLORS["text"], size=11),
        ))
        fig_rev.update_layout(
            **PLOT_LAYOUT,
            height=300,
            xaxis=dict(showgrid=True, gridcolor="#1e293b", color=COLORS["muted"], tickprefix="$"),
            yaxis=dict(showgrid=False, color=COLORS["muted"]),
        )
        st.plotly_chart(fig_rev, use_container_width=True)

    with col_b:
        st.markdown('<div class="section-header">🔬 Top Churn Drivers (SHAP)</div>', unsafe_allow_html=True)
        top_shap = shap.head(10).sort_values("shap_importance", ascending=True)
        fig_shap = go.Figure(go.Bar(
            x=top_shap["shap_importance"],
            y=top_shap["display_name"],
            orientation="h",
            marker=dict(
                color=top_shap["shap_importance"],
                colorscale=[[0, "#1e293b"], [0.5, "#f87171"], [1, "#dc2626"]],
            ),
            text=top_shap["shap_importance"].round(3),
            textposition="outside",
            textfont=dict(color=COLORS["text"], size=10),
        ))
        fig_shap.update_layout(
            **PLOT_LAYOUT,
            height=300,
            xaxis=dict(showgrid=True, gridcolor="#1e293b", color=COLORS["muted"], title="Mean |SHAP|"),
            yaxis=dict(showgrid=False, color=COLORS["muted"]),
        )
        st.plotly_chart(fig_shap, use_container_width=True)

    # ── Row 4: Churn Rate by Segment + Model Metrics ─────────────────────────
    col_c, col_d = st.columns(2)

    with col_c:
        st.markdown('<div class="section-header">⚠️ Churn Rate by Segment</div>', unsafe_allow_html=True)
        churn_seg = df.groupby("rfm_segment")["churned"].mean().sort_values(ascending=False) * 100
        colors_seg = [COLORS["danger"] if v > 40 else COLORS["warning"] if v > 20 else COLORS["success"]
                      for v in churn_seg.values]
        fig_churn = go.Figure(go.Bar(
            x=churn_seg.index,
            y=churn_seg.values,
            marker_color=colors_seg,
            text=[f"{v:.1f}%" for v in churn_seg.values],
            textposition="outside",
            textfont=dict(color=COLORS["text"], size=11),
        ))
        fig_churn.update_layout(
            **PLOT_LAYOUT,
            height=280,
            xaxis=dict(showgrid=False, color=COLORS["muted"], tickangle=-30),
            yaxis=dict(showgrid=True, gridcolor="#1e293b", color=COLORS["muted"], ticksuffix="%"),
        )
        st.plotly_chart(fig_churn, use_container_width=True)

    with col_d:
        st.markdown('<div class="section-header">🎯 Model Performance</div>', unsafe_allow_html=True)

        metric_names = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]
        metric_vals  = [
            metrics["accuracy"], metrics["precision"],
            metrics["recall"],   metrics["f1_score"], metrics["roc_auc"]
        ]
        colors_m = [COLORS["success"] if v > 0.8 else COLORS["warning"] if v > 0.7 else COLORS["danger"]
                    for v in metric_vals]

        fig_metrics = go.Figure(go.Bar(
            x=metric_names,
            y=metric_vals,
            marker_color=colors_m,
            text=[f"{v:.3f}" for v in metric_vals],
            textposition="outside",
            textfont=dict(color=COLORS["text"], size=13),
        ))
        fig_metrics.add_shape(
            type="line", x0=-0.5, x1=4.5, y0=0.8, y1=0.8,
            line=dict(color=COLORS["primary"], width=1.5, dash="dash"),
        )
        fig_metrics.add_annotation(x=4.2, y=0.82, text="0.80 target",
                                   font=dict(color=COLORS["primary"], size=10), showarrow=False)
        fig_metrics.update_layout(
            **PLOT_LAYOUT,
            height=280,
            xaxis=dict(showgrid=False, color=COLORS["muted"]),
            yaxis=dict(showgrid=True, gridcolor="#1e293b", color=COLORS["muted"], range=[0, 1.05]),
        )
        st.plotly_chart(fig_metrics, use_container_width=True)

    # ── Row 5: High-Risk Customers Table ─────────────────────────────────────
    st.markdown('<div class="section-header">🚨 High-Risk Customer Watch List</div>', unsafe_allow_html=True)

    high_risk_df = df[df["churn_risk"] == "High"].sort_values("churn_probability", ascending=False).head(20)
    display_cols = ["customer_id", "segment", "plan", "mrr", "churn_probability",
                    "tenure_days", "engagement_score", "rfm_segment"]
    available    = [c for c in display_cols if c in high_risk_df.columns]

    styled = high_risk_df[available].copy()
    styled["churn_probability"] = styled["churn_probability"].map(lambda x: f"{x:.1f}%")
    styled["mrr"]               = styled["mrr"].map(lambda x: f"${x:,.0f}")
    styled.columns = [c.replace("_", " ").title() for c in styled.columns]

    st.dataframe(styled, use_container_width=True, height=340)
