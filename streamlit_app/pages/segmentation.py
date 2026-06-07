"""RetentionX — Segmentation Analysis Page"""
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

COLORS = {"primary":"#6366f1","success":"#34d399","warning":"#fb923c","danger":"#f87171",
          "info":"#38bdf8","bg":"#0f172a","card":"#1e293b","border":"#334155","text":"#e2e8f0","muted":"#94a3b8"}
PLOT_LAYOUT = dict(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                   font=dict(family="Inter",color=COLORS["text"]), margin=dict(l=10,r=10,t=30,b=10))

SEGMENT_COLORS = {
    "Champions":"#818cf8","Loyal Customers":"#34d399","Potential Loyalists":"#38bdf8",
    "At-Risk Customers":"#fb923c","Lost Customers":"#f87171","Hibernating":"#94a3b8",
    "Recent Customers":"#a78bfa","Need Attention":"#fbbf24","Promising":"#6ee7b7",
    "Cannot Lose Them":"#f472b6",
}
CLUSTER_COLORS = {
    "High-Value Active":"#818cf8","Engaged Mid-Tier":"#34d399","At-Risk Low-Usage":"#fb923c",
    "New & Growing":"#38bdf8","Churned / Dormant":"#f87171",
}


def render(data: dict, load_model):
    df = data["df"]

    st.markdown('<div class="page-title">🧩 Segmentation Analysis</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">RFM behavioural segments and K-Means clustering insights.</div>', unsafe_allow_html=True)

    tab1, tab2 = st.tabs(["📊 RFM Segments", "🔵 K-Means Clusters"])

    # ── RFM TAB ───────────────────────────────────────────────────────────────
    with tab1:
        st.markdown('<div class="section-header">Segment Overview</div>', unsafe_allow_html=True)

        seg_agg = df.groupby("rfm_segment").agg(
            Customers=("customer_id","count"),
            Total_Revenue=("total_revenue","sum"),
            Avg_MRR=("mrr","mean"),
            Avg_Tenure=("tenure_days","mean"),
            Churn_Rate=("churned","mean"),
            Avg_Engagement=("engagement_score","mean"),
        ).round(2)
        seg_agg["Revenue_Share"] = (seg_agg["Total_Revenue"] / seg_agg["Total_Revenue"].sum() * 100).round(1)
        seg_agg = seg_agg.reset_index().sort_values("Total_Revenue", ascending=False)

        # Summary cards
        cols = st.columns(min(len(seg_agg), 5))
        for i, (_, row) in enumerate(seg_agg.head(5).iterrows()):
            color = SEGMENT_COLORS.get(row["rfm_segment"], COLORS["primary"])
            with cols[i]:
                st.markdown(f"""
                <div style='background:#1e293b;border:1px solid #334155;border-radius:12px;
                            padding:16px;border-top:3px solid {color};text-align:center;'>
                    <div style='font-size:0.72rem;color:#94a3b8;text-transform:uppercase;letter-spacing:.06em;font-weight:600;'>{row["rfm_segment"]}</div>
                    <div style='font-size:1.5rem;font-weight:800;color:{color};margin:8px 0 4px 0;'>{int(row["Customers"]):,}</div>
                    <div style='font-size:0.8rem;color:#94a3b8;'>${row["Avg_MRR"]:,.0f} avg MRR</div>
                    <div style='font-size:0.8rem;color:#f87171;margin-top:4px;'>Churn: {row["Churn_Rate"]:.0%}</div>
                </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown('<div class="section-header">Revenue by Segment</div>', unsafe_allow_html=True)
            fig_rev = px.treemap(
                seg_agg, path=["rfm_segment"], values="Total_Revenue",
                color="Churn_Rate",
                color_continuous_scale=[[0,"#14532d"],[0.5,"#713f12"],[1,"#450a0a"]],
                hover_data={"Customers":True,"Revenue_Share":True},
            )
            fig_rev.update_layout(**PLOT_LAYOUT, height=340, coloraxis_colorbar=dict(title="Churn Rate"))
            fig_rev.update_traces(textinfo="label+percent root")
            st.plotly_chart(fig_rev, use_container_width=True)

        with col2:
            st.markdown('<div class="section-header">RFM Score Heatmap by Segment</div>', unsafe_allow_html=True)
            rfm_heatmap = df.groupby("rfm_segment")[["R_score","F_score","M_score"]].mean().round(2)
            rfm_heatmap = rfm_heatmap.reindex(seg_agg["rfm_segment"].tolist())
            fig_heat = px.imshow(
                rfm_heatmap, text_auto=".1f",
                color_continuous_scale=[[0,"#0f172a"],[0.5,"#4338ca"],[1,"#818cf8"]],
                aspect="auto", labels=dict(x="RFM Component", y="Segment"),
            )
            fig_heat.update_layout(**PLOT_LAYOUT, height=340,
                xaxis=dict(color=COLORS["muted"]), yaxis=dict(color=COLORS["muted"]),
                coloraxis_showscale=False)
            st.plotly_chart(fig_heat, use_container_width=True)

        st.markdown('<div class="section-header">Segment Comparison Table</div>', unsafe_allow_html=True)
        display_seg = seg_agg.copy()
        display_seg["Total_Revenue"]  = display_seg["Total_Revenue"].map(lambda x: f"${x:,.0f}")
        display_seg["Avg_MRR"]        = display_seg["Avg_MRR"].map(lambda x: f"${x:,.0f}")
        display_seg["Avg_Tenure"]     = display_seg["Avg_Tenure"].map(lambda x: f"{x:.0f}d")
        display_seg["Churn_Rate"]     = display_seg["Churn_Rate"].map(lambda x: f"{x:.1%}")
        display_seg["Avg_Engagement"] = display_seg["Avg_Engagement"].map(lambda x: f"{x:.1f}")
        display_seg["Revenue_Share"]  = display_seg["Revenue_Share"].map(lambda x: f"{x:.1f}%")
        display_seg.columns = [c.replace("_"," ") for c in display_seg.columns]
        st.dataframe(display_seg, use_container_width=True, hide_index=True)

    # ── CLUSTER TAB ───────────────────────────────────────────────────────────
    with tab2:
        st.markdown('<div class="section-header">K-Means Cluster Analysis</div>', unsafe_allow_html=True)

        if "cluster_name" not in df.columns:
            st.warning("Cluster data not available. Re-run the pipeline.")
            return

        cluster_agg = df.groupby("cluster_name").agg(
            Customers=("customer_id","count"),
            Avg_Revenue=("total_revenue","mean"),
            Avg_MRR=("mrr","mean"),
            Avg_Engagement=("engagement_score","mean"),
            Churn_Rate=("churned","mean"),
            Avg_Recency=("recency_days","mean"),
            Avg_Logins=("total_logins","mean"),
        ).round(2).reset_index()

        col_a, col_b = st.columns(2)
        with col_a:
            fig_bar = go.Figure(go.Bar(
                x=cluster_agg["cluster_name"],
                y=cluster_agg["Customers"],
                marker_color=[CLUSTER_COLORS.get(n, COLORS["primary"]) for n in cluster_agg["cluster_name"]],
                text=cluster_agg["Customers"],
                textposition="outside",
                textfont=dict(color=COLORS["text"]),
            ))
            fig_bar.update_layout(**PLOT_LAYOUT, height=300, title="Cluster Size",
                xaxis=dict(color=COLORS["muted"], tickangle=-20),
                yaxis=dict(color=COLORS["muted"], gridcolor="#1e293b"))
            st.plotly_chart(fig_bar, use_container_width=True)

        with col_b:
            fig_scatter = px.scatter(
                cluster_agg, x="Avg_Engagement", y="Avg_Revenue",
                size="Customers", color="cluster_name",
                color_discrete_map=CLUSTER_COLORS,
                text="cluster_name", size_max=60,
                hover_data=["Churn_Rate","Avg_MRR"],
            )
            fig_scatter.update_traces(textposition="top center", textfont=dict(size=9))
            fig_scatter.update_layout(**PLOT_LAYOUT, height=300, title="Revenue vs Engagement",
                xaxis=dict(title="Avg Engagement Score", color=COLORS["muted"], gridcolor="#1e293b"),
                yaxis=dict(title="Avg Revenue ($)", color=COLORS["muted"], gridcolor="#1e293b"),
                showlegend=False)
            st.plotly_chart(fig_scatter, use_container_width=True)

        # Cluster churn rate
        fig_churn = go.Figure(go.Bar(
            x=cluster_agg["cluster_name"],
            y=(cluster_agg["Churn_Rate"] * 100).round(1),
            marker_color=[COLORS["danger"] if r > 0.4 else COLORS["warning"] if r > 0.2 else COLORS["success"]
                          for r in cluster_agg["Churn_Rate"]],
            text=[f"{r:.1f}%" for r in cluster_agg["Churn_Rate"]*100],
            textposition="outside",
            textfont=dict(color=COLORS["text"]),
        ))
        fig_churn.update_layout(**PLOT_LAYOUT, height=260, title="Churn Rate by Cluster",
            xaxis=dict(color=COLORS["muted"]),
            yaxis=dict(color=COLORS["muted"], gridcolor="#1e293b", ticksuffix="%"))
        st.plotly_chart(fig_churn, use_container_width=True)

        # Table
        display_cl = cluster_agg.copy()
        display_cl["Avg_Revenue"] = display_cl["Avg_Revenue"].map(lambda x: f"${x:,.0f}")
        display_cl["Avg_MRR"]     = display_cl["Avg_MRR"].map(lambda x: f"${x:,.0f}")
        display_cl["Churn_Rate"]  = display_cl["Churn_Rate"].map(lambda x: f"{x:.1%}")
        display_cl.columns = [c.replace("_"," ") for c in display_cl.columns]
        st.dataframe(display_cl, use_container_width=True, hide_index=True)
