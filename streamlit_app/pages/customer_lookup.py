"""
RetentionX — Customer Lookup Page
360° customer profile with churn score, segment, and actions.
"""
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import sys
sys.path.insert(0, "/home/claude/retentionx/modules")

COLORS = {"primary":"#6366f1","success":"#34d399","warning":"#fb923c","danger":"#f87171",
          "info":"#38bdf8","bg":"#0f172a","card":"#1e293b","border":"#334155",
          "text":"#e2e8f0","muted":"#94a3b8"}
PLOT_LAYOUT = dict(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                   font=dict(family="Inter", color=COLORS["text"]), margin=dict(l=10,r=10,t=30,b=10))


def risk_badge(risk):
    cls = {"High":"risk-high","Medium":"risk-medium","Low":"risk-low"}.get(risk, "risk-low")
    return f'<span class="{cls}">{risk} Risk</span>'


def render(data: dict, load_model):
    df   = data["df"]
    recs = data["recs"]

    st.markdown('<div class="page-title">🔍 Customer 360° Lookup</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Deep-dive into any customer\'s profile, health metrics, and retention actions.</div>', unsafe_allow_html=True)

    col_search, col_random = st.columns([3, 1])
    with col_search:
        search = st.text_input("Search Customer ID", placeholder="e.g. CUST-00042", label_visibility="collapsed")
    with col_random:
        if st.button("🎲 Random High-Risk"):
            hr = df[df["churn_risk"] == "High"]
            search = hr.sample(1)["customer_id"].values[0]
            st.session_state["lookup_id"] = search

    if "lookup_id" in st.session_state and not search:
        search = st.session_state["lookup_id"]

    if not search:
        # Show top 20 high-risk as quick select
        st.markdown('<div class="section-header">🚨 High-Risk Customers — Quick Select</div>', unsafe_allow_html=True)
        hr_preview = df[df["churn_risk"] == "High"][
            ["customer_id","segment","plan","mrr","churn_probability","engagement_score","rfm_segment"]
        ].sort_values("churn_probability", ascending=False).head(20).copy()
        hr_preview["churn_probability"] = hr_preview["churn_probability"].map(lambda x: f"{x:.1f}%")
        hr_preview["mrr"] = hr_preview["mrr"].map(lambda x: f"${x:,.0f}")
        hr_preview.columns = [c.replace("_"," ").title() for c in hr_preview.columns]
        st.dataframe(hr_preview, use_container_width=True, height=380)
        return

    row = df[df["customer_id"].str.upper() == search.upper()]
    if row.empty:
        st.error(f"Customer '{search}' not found. Try CUST-00001 through CUST-05000.")
        return

    cust = row.iloc[0]
    st.session_state["lookup_id"] = cust["customer_id"]

    # ── Header Card ────────────────────────────────────────────────────────
    risk_color = {"High":COLORS["danger"],"Medium":COLORS["warning"],"Low":COLORS["success"]}.get(cust.get("churn_risk","Low"), COLORS["muted"])
    churn_prob = cust.get("churn_probability", 0)

    st.markdown(f"""
    <div style='background:linear-gradient(135deg,#1e293b 0%,#0f172a 100%);
                border:1px solid #334155; border-radius:16px; padding:24px 28px; margin-bottom:20px;
                border-left:5px solid {risk_color};'>
        <div style='display:flex; justify-content:space-between; align-items:flex-start; flex-wrap:wrap; gap:16px;'>
            <div>
                <div style='font-size:1.6rem; font-weight:800; color:#f1f5f9;'>{cust["customer_id"]}</div>
                <div style='color:#94a3b8; margin-top:4px;'>
                    {cust.get("segment","—")} · {cust.get("plan","—")} Plan · {cust.get("industry","—")} · {cust.get("region","—")}
                </div>
                <div style='margin-top:10px;'>{risk_badge(cust.get("churn_risk","Low"))}</div>
            </div>
            <div style='text-align:right;'>
                <div style='font-size:3rem; font-weight:800; color:{risk_color};'>{churn_prob:.0f}%</div>
                <div style='color:#94a3b8; font-size:0.85rem;'>Churn Probability</div>
                <div style='color:#94a3b8; font-size:0.8rem; margin-top:4px;'>Segment: {cust.get("rfm_segment","—")}</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── KPI Row ────────────────────────────────────────────────────────────
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    kpis = [
        ("MRR",          f"${cust.get('mrr',0):,.0f}"),
        ("Tenure",       f"{int(cust.get('tenure_days',0))} days"),
        ("Engagement",   f"{cust.get('engagement_score',0):.0f}/100"),
        ("Purchases",    f"{int(cust.get('purchase_frequency',0))}"),
        ("Tickets",      f"{int(cust.get('ticket_count',0))}"),
        ("Days Inactive",f"{int(cust.get('days_since_last_login',0))} d"),
    ]
    for col, (label, val) in zip([k1,k2,k3,k4,k5,k6], kpis):
        with col:
            st.markdown(f"""
            <div class='metric-card'>
                <div class='metric-label'>{label}</div>
                <div class='metric-value' style='font-size:1.4rem;'>{val}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Gauge + RFM Radar ──────────────────────────────────────────────────
    col_gauge, col_radar = st.columns(2)

    with col_gauge:
        st.markdown('<div class="section-header">Churn Probability Gauge</div>', unsafe_allow_html=True)
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=churn_prob,
            delta={"reference": 30, "valueformat": ".1f",
                   "increasing": {"color": COLORS["danger"]},
                   "decreasing": {"color": COLORS["success"]}},
            gauge={
                "axis": {"range": [0, 100], "tickfont": {"color": COLORS["muted"]}},
                "bar":  {"color": risk_color, "thickness": 0.25},
                "bgcolor": COLORS["card"],
                "steps": [
                    {"range": [0,  30], "color": "#14532d"},
                    {"range": [30, 60], "color": "#713f12"},
                    {"range": [60, 100],"color": "#450a0a"},
                ],
                "threshold": {"line": {"color": "white", "width": 2}, "value": churn_prob},
            },
            number={"suffix": "%", "font": {"size": 32, "color": COLORS["text"]}},
        ))
        fig_gauge.update_layout(**PLOT_LAYOUT, height=260)
        st.plotly_chart(fig_gauge, use_container_width=True)

    with col_radar:
        st.markdown('<div class="section-header">Health Radar</div>', unsafe_allow_html=True)
        max_vals = {
            "Engagement": 100, "Purchase Freq": df["purchase_frequency"].quantile(0.9),
            "Avg CSAT": 5, "Session Duration": df["avg_session_duration"].quantile(0.9),
            "Logins 90d": df["logins_last_90d"].quantile(0.9),
            "Revenue": df["total_revenue"].quantile(0.9),
        }
        actual = {
            "Engagement":        cust.get("engagement_score", 0),
            "Purchase Freq":     cust.get("purchase_frequency", 0),
            "Avg CSAT":          cust.get("avg_csat", 3),
            "Session Duration":  cust.get("avg_session_duration", 0),
            "Logins 90d":        cust.get("logins_last_90d", 0),
            "Revenue":           cust.get("total_revenue", 0),
        }
        radar_vals = [min(actual[k] / max(max_vals[k], 1), 1) * 100 for k in max_vals]
        cats = list(max_vals.keys())
        fig_radar = go.Figure(go.Scatterpolar(
            r=radar_vals + [radar_vals[0]], theta=cats + [cats[0]],
            fill="toself", fillcolor="rgba(99,102,241,0.15)",
            line=dict(color=COLORS["primary"], width=2),
            marker=dict(color=COLORS["primary"]),
        ))
        fig_radar.update_layout(
            **PLOT_LAYOUT, height=260,
            polar=dict(
                bgcolor="rgba(0,0,0,0)",
                radialaxis=dict(showticklabels=False, range=[0,100], gridcolor="#334155"),
                angularaxis=dict(color=COLORS["muted"], gridcolor="#334155"),
            ),
        )
        st.plotly_chart(fig_radar, use_container_width=True)

    # ── Recommendations ────────────────────────────────────────────────────
    st.markdown('<div class="section-header">💡 Recommended Retention Actions</div>', unsafe_allow_html=True)
    cust_recs = recs[recs["customer_id"] == cust["customer_id"]].sort_values("recommendation_rank")

    if cust_recs.empty:
        st.info("No recommendations available for this customer.")
    else:
        urgency_color = {"Critical": COLORS["danger"], "High": COLORS["warning"],
                         "Medium": COLORS["info"], "Low": COLORS["success"]}
        for _, rec in cust_recs.iterrows():
            uc = urgency_color.get(rec["urgency"], COLORS["muted"])
            st.markdown(f"""
            <div class="action-card">
                <div class="action-title">{rec["action_title"]}</div>
                <div class="action-meta">{rec["action_description"]}</div>
                <div style='margin-top:8px; display:flex; gap:12px; flex-wrap:wrap;'>
                    <span style='font-size:0.75rem; color:{uc}; font-weight:600;'>● {rec["urgency"]} Priority</span>
                    <span style='font-size:0.75rem; color:{COLORS["muted"]};'>📣 {rec["channel"]}</span>
                    <span style='font-size:0.75rem; color:{COLORS["success"]};'>↑ {rec["estimated_lift"]*100:.0f}% retention lift</span>
                </div>
            </div>""", unsafe_allow_html=True)
