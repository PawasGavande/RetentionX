"""RetentionX — Retention Recommendations Page"""
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

COLORS = {"primary":"#6366f1","success":"#34d399","warning":"#fb923c","danger":"#f87171",
          "info":"#38bdf8","bg":"#0f172a","card":"#1e293b","border":"#334155","text":"#e2e8f0","muted":"#94a3b8"}
PLOT_LAYOUT = dict(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
                   font=dict(family="Inter",color=COLORS["text"]),margin=dict(l=10,r=10,t=30,b=10))

URGENCY_COLORS = {"Critical":COLORS["danger"],"High":COLORS["warning"],"Medium":COLORS["info"],"Low":COLORS["success"]}
CAT_ICONS = {
    "Financial Incentive":"💰","Loyalty Programme":"⭐","Marketing":"📧",
    "Customer Success":"📞","Product":"🚀","Billing":"💳",
    "Education":"🎓","Win-Back":"🔄","Account Management":"🏥","Feedback":"📊",
}


def render(data: dict, load_model):
    df   = data["df"]
    recs = data["recs"]

    st.markdown('<div class="page-title">💡 Retention Recommendations</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">AI-powered personalised retention actions for every at-risk customer.</div>', unsafe_allow_html=True)

    # ── Summary KPIs ──────────────────────────────────────────────────────────
    top1 = recs[recs["recommendation_rank"] == 1]
    k1,k2,k3,k4 = st.columns(4)
    with k1:
        st.markdown(f"""<div class='metric-card'><div class='metric-label'>Customers with Actions</div>
            <div class='metric-value'>{recs["customer_id"].nunique():,}</div></div>""", unsafe_allow_html=True)
    with k2:
        high_urgency = top1[top1["urgency"].isin(["Critical","High"])]
        st.markdown(f"""<div class='metric-card'><div class='metric-label'>Critical/High Priority</div>
            <div class='metric-value' style='color:{COLORS["danger"]};'>{len(high_urgency):,}</div></div>""", unsafe_allow_html=True)
    with k3:
        avg_lift = top1["estimated_lift"].mean() * 100
        st.markdown(f"""<div class='metric-card'><div class='metric-label'>Avg Retention Lift</div>
            <div class='metric-value' style='color:{COLORS["success"]};'>{avg_lift:.0f}%</div></div>""", unsafe_allow_html=True)
    with k4:
        unique_actions = top1["action_title"].nunique()
        st.markdown(f"""<div class='metric-card'><div class='metric-label'>Action Types Used</div>
            <div class='metric-value'>{unique_actions}</div></div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Action Distribution ───────────────────────────────────────────────────
    col_act, col_urg = st.columns(2)

    with col_act:
        st.markdown('<div class="section-header">Top Actions Distribution</div>', unsafe_allow_html=True)
        act_dist = top1["action_title"].value_counts().head(8)
        fig_act = go.Figure(go.Bar(
            x=act_dist.values, y=act_dist.index,
            orientation="h",
            marker=dict(color=act_dist.values,
                        colorscale=[[0,"#1e293b"],[0.5,"#6366f1"],[1,"#818cf8"]]),
            text=act_dist.values, textposition="outside",
            textfont=dict(color=COLORS["text"], size=11),
        ))
        fig_act.update_layout(**PLOT_LAYOUT, height=320,
            xaxis=dict(color=COLORS["muted"],gridcolor="#334155"),
            yaxis=dict(color=COLORS["text"]))
        st.plotly_chart(fig_act, use_container_width=True)

    with col_urg:
        st.markdown('<div class="section-header">Urgency Breakdown</div>', unsafe_allow_html=True)
        urg_dist = top1["urgency"].value_counts().reindex(["Critical","High","Medium","Low"]).fillna(0)
        fig_urg = go.Figure(go.Pie(
            values=urg_dist.values, labels=urg_dist.index, hole=0.5,
            marker_colors=[URGENCY_COLORS.get(u, COLORS["primary"]) for u in urg_dist.index],
            textinfo="percent+label+value",
        ))
        fig_urg.update_layout(**PLOT_LAYOUT, height=320, showlegend=False)
        st.plotly_chart(fig_urg, use_container_width=True)

    # ── Filters ───────────────────────────────────────────────────────────────
    st.markdown('<div class="section-header">🔍 Browse Recommendations</div>', unsafe_allow_html=True)

    f1,f2,f3,f4 = st.columns(4)
    with f1:
        urgency_filter = st.multiselect("Urgency", ["Critical","High","Medium","Low"], default=["Critical","High"])
    with f2:
        risk_filter = st.multiselect("Churn Risk", ["High","Medium","Low"], default=["High"])
    with f3:
        rank_filter = st.selectbox("Recommendation Rank", [1,2,3], index=0)
    with f4:
        min_lift = st.slider("Min Retention Lift", 0, 60, 20)

    filtered = recs[recs["recommendation_rank"] == rank_filter].copy()
    if urgency_filter:
        filtered = filtered[filtered["urgency"].isin(urgency_filter)]
    if risk_filter:
        filtered = filtered[filtered["churn_risk"].isin(risk_filter)]
    filtered = filtered[filtered["estimated_lift"] * 100 >= min_lift]
    filtered = filtered.sort_values("churn_probability", ascending=False)

    st.caption(f"Showing {len(filtered):,} recommendations")

    # Action cards
    for _, rec in filtered.head(15).iterrows():
        uc = URGENCY_COLORS.get(rec["urgency"], COLORS["muted"])
        icon = CAT_ICONS.get(rec.get("category",""), "📌")
        risk_col = {"High":COLORS["danger"],"Medium":COLORS["warning"],"Low":COLORS["success"]}.get(rec["churn_risk"], COLORS["muted"])

        st.markdown(f"""
        <div class="action-card">
            <div style='display:flex; justify-content:space-between; align-items:flex-start;'>
                <div style='flex:1;'>
                    <div class="action-title">{icon} {rec["action_title"]}</div>
                    <div class="action-meta">{rec["action_description"]}</div>
                </div>
                <div style='text-align:right; min-width:120px;'>
                    <div style='font-size:1.3rem; font-weight:800; color:{risk_col};'>{rec["churn_probability"]:.1f}%</div>
                    <div style='font-size:0.75rem; color:#94a3b8;'>churn risk</div>
                </div>
            </div>
            <div style='display:flex; gap:14px; flex-wrap:wrap; margin-top:10px;'>
                <span style='font-size:0.75rem;color:{uc};font-weight:700;'>● {rec["urgency"]}</span>
                <span style='font-size:0.75rem;color:#94a3b8;'>🆔 {rec["customer_id"]}</span>
                <span style='font-size:0.75rem;color:#94a3b8;'>📣 {rec["channel"]}</span>
                <span style='font-size:0.75rem;color:#38bdf8;'>Plan: {rec.get("plan","—")}</span>
                <span style='font-size:0.75rem;color:{COLORS["success"]};'>↑ {rec["estimated_lift"]*100:.0f}% lift</span>
                <span style='font-size:0.75rem;color:#94a3b8;'>MRR: ${rec.get("mrr",0):,.0f}</span>
            </div>
        </div>""", unsafe_allow_html=True)

    # Full table
    with st.expander("📋 Full Recommendations Table"):
        display = filtered[["customer_id","churn_probability","churn_risk","action_title",
                             "urgency","channel","estimated_lift","mrr","segment","plan"]].copy()
        display["churn_probability"] = display["churn_probability"].map(lambda x: f"{x:.1f}%")
        display["estimated_lift"]    = display["estimated_lift"].map(lambda x: f"{x*100:.0f}%")
        display["mrr"]               = display["mrr"].map(lambda x: f"${x:,.0f}")
        display.columns = [c.replace("_"," ").title() for c in display.columns]
        st.dataframe(display.head(200), use_container_width=True, height=400)
