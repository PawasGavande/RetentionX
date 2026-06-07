"""RetentionX — Revenue Impact Simulator Page (Flagship USP Feature)"""
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import sys
sys.path.insert(0, "/home/claude/retentionx/modules")

COLORS = {"primary":"#6366f1","success":"#34d399","warning":"#fb923c","danger":"#f87171",
          "info":"#38bdf8","bg":"#0f172a","card":"#1e293b","border":"#334155","text":"#e2e8f0","muted":"#94a3b8"}
PLOT_LAYOUT = dict(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
                   font=dict(family="Inter",color=COLORS["text"]),margin=dict(l=10,r=10,t=40,b=10))

STRATEGY_COLORS = {
    "discount_campaign": "#818cf8",
    "loyalty_program":   "#34d399",
    "cs_outreach":       "#38bdf8",
    "feature_adoption":  "#fbbf24",
    "combined_premium":  "#f472b6",
    "custom":            "#a78bfa",
}


def render(data: dict, load_model):
    df     = data["df"]
    scores = data["scores"]
    sim    = data["sim"]

    st.markdown('<div class="page-title">💰 Revenue Impact Simulator</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Model the financial impact of different retention strategies. Compare ROI, revenue saved, and churn reduction side-by-side.</div>', unsafe_allow_html=True)

    from revenue_simulator import STRATEGIES, simulate_strategy, get_custom_simulation

    # ── Pre-computed comparison summary ───────────────────────────────────────
    st.markdown('<div class="section-header">📊 Strategy Comparison Overview</div>', unsafe_allow_html=True)

    col_a, col_b, col_c = st.columns(3)
    best_roi = sim.loc[sim["roi_percent"].idxmax()]
    best_rev = sim.loc[sim["net_revenue"].idxmax()]
    best_ret = sim.loc[sim["customers_retained"].idxmax()]

    for col, label, name, val in [
        (col_a, "Highest ROI Strategy",     best_roi["strategy_name"], f"{best_roi['roi_percent']:.0f}%"),
        (col_b, "Most Revenue Saved",       best_rev["strategy_name"], f"${best_rev['net_revenue']/1e3:.0f}K"),
        (col_c, "Most Customers Retained",  best_ret["strategy_name"], f"{best_ret['customers_retained']:,}"),
    ]:
        with col:
            st.markdown(f"""
            <div class='metric-card'>
                <div class='metric-label'>{label}</div>
                <div class='metric-value' style='font-size:1.5rem;'>{val}</div>
                <div style='color:#94a3b8;font-size:0.78rem;margin-top:4px;'>{name}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Comparison Charts ──────────────────────────────────────────────────────
    col_roi, col_rev = st.columns(2)

    with col_roi:
        st.markdown('<div class="section-header">ROI by Strategy</div>', unsafe_allow_html=True)
        sim_sorted = sim.sort_values("roi_percent", ascending=True)
        bar_colors = [STRATEGY_COLORS.get(sid, COLORS["primary"]) for sid in sim_sorted["strategy_id"]]
        fig_roi = go.Figure(go.Bar(
            x=sim_sorted["roi_percent"], y=sim_sorted["strategy_name"],
            orientation="h", marker_color=bar_colors,
            text=[f"{v:,.0f}%" for v in sim_sorted["roi_percent"]],
            textposition="outside", textfont=dict(color=COLORS["text"], size=12),
        ))
        fig_roi.update_layout(**PLOT_LAYOUT, height=290,
            xaxis=dict(title="ROI (%)", color=COLORS["muted"], gridcolor="#334155", ticksuffix="%"),
            yaxis=dict(color=COLORS["text"]))
        st.plotly_chart(fig_roi, use_container_width=True)

    with col_rev:
        st.markdown('<div class="section-header">Net Revenue Saved</div>', unsafe_allow_html=True)
        sim_rev = sim.sort_values("net_revenue", ascending=True)
        fig_rev_bar = go.Figure(go.Bar(
            x=sim_rev["net_revenue"]/1000, y=sim_rev["strategy_name"],
            orientation="h",
            marker_color=[STRATEGY_COLORS.get(sid, COLORS["primary"]) for sid in sim_rev["strategy_id"]],
            text=[f"${v/1e3:.0f}K" for v in sim_rev["net_revenue"]],
            textposition="outside", textfont=dict(color=COLORS["text"], size=12),
        ))
        fig_rev_bar.update_layout(**PLOT_LAYOUT, height=290,
            xaxis=dict(title="Net Revenue ($K)", color=COLORS["muted"], gridcolor="#334155", ticksuffix="K"),
            yaxis=dict(color=COLORS["text"]))
        st.plotly_chart(fig_rev_bar, use_container_width=True)

    # ── Bubble Chart: Cost vs Revenue vs Retained ──────────────────────────────
    st.markdown('<div class="section-header">Cost vs Revenue vs Customers Retained</div>', unsafe_allow_html=True)
    fig_bubble = px.scatter(
        sim, x="total_cost", y="net_revenue",
        size="customers_retained", color="strategy_name",
        color_discrete_map={s["name"]: STRATEGY_COLORS.get(k, COLORS["primary"]) for k, s in STRATEGIES.items()},
        text="strategy_name", size_max=55,
        hover_data={"roi_percent": ":.1f", "churn_rate_improvement": ":.2f", "customers_retained": True},
    )
    fig_bubble.update_traces(textposition="top center", textfont=dict(size=10))
    fig_bubble.update_layout(**PLOT_LAYOUT, height=360,
        xaxis=dict(title="Total Campaign Cost ($)", color=COLORS["muted"], gridcolor="#334155", tickprefix="$"),
        yaxis=dict(title="Net Revenue Saved ($)", color=COLORS["muted"], gridcolor="#334155", tickprefix="$"),
        showlegend=False)
    st.plotly_chart(fig_bubble, use_container_width=True)

    st.markdown("---")

    # ── Interactive Scenario Builder ──────────────────────────────────────────
    st.markdown('<div class="section-header">⚙️ Interactive Scenario Builder</div>', unsafe_allow_html=True)
    st.markdown("Configure a retention scenario and simulate its financial impact in real-time.")

    col_preset, col_custom = st.columns([1.2, 1])

    with col_preset:
        st.markdown("**Choose a Pre-built Strategy**")
        strategy_names = {k: v.name for k, v in STRATEGIES.items()}
        selected_sid = st.selectbox(
            "Strategy",
            list(strategy_names.keys()),
            format_func=lambda x: f"{STRATEGIES[x].icon} {STRATEGIES[x].name}",
            label_visibility="collapsed",
        )
        selected_strat = STRATEGIES[selected_sid]

        st.markdown(f"""
        <div style='background:#1e293b;border:1px solid #334155;border-radius:10px;padding:14px;margin:8px 0;'>
            <div style='color:#e2e8f0;font-weight:600;'>{selected_strat.icon} {selected_strat.name}</div>
            <div style='color:#94a3b8;font-size:0.82rem;margin-top:6px;'>{selected_strat.description}</div>
            <div style='display:flex;gap:16px;margin-top:10px;flex-wrap:wrap;'>
                <span style='font-size:0.78rem;color:#34d399;'>↑ {selected_strat.base_retention_lift*100:.0f}% lift</span>
                <span style='font-size:0.78rem;color:#94a3b8;'>📣 {selected_strat.campaign_reach*100:.0f}% reach</span>
                <span style='font-size:0.78rem;color:#fb923c;'>💸 {selected_strat.discount_fraction*100:.0f}% discount</span>
            </div>
        </div>""", unsafe_allow_html=True)

        st.markdown("**Simulation Parameters**")
        risk_thresh     = st.slider("Target customers with churn probability ≥", 30, 90, 60, step=5, format="%d%%")
        sim_months      = st.slider("Forecast horizon (months)", 3, 24, 12, step=1)
        mrr_growth      = st.slider("Expected MRR growth per month", 0.0, 5.0, 1.0, step=0.5, format="%.1f%%") / 100

        run_sim = st.button("🚀 Run Simulation", type="primary", use_container_width=True)

    with col_custom:
        st.markdown("**Or Define a Custom Strategy**")
        c_name   = st.text_input("Strategy Name", value="My Custom Strategy")
        c_lift   = st.slider("Retention Lift (%)", 5, 70, 30)
        c_disc   = st.slider("Discount Offered (%)", 0, 40, 15)
        c_cost   = st.number_input("Fixed Cost per Customer ($)", 0.0, 200.0, 20.0, step=5.0)
        c_reach  = st.slider("Campaign Reach (%)", 10, 100, 70)

        run_custom = st.button("⚙️ Run Custom Strategy", use_container_width=True)

    # ── Simulation Results ─────────────────────────────────────────────────────
    if run_sim or "sim_result" in st.session_state:
        if run_sim:
            with st.spinner("Simulating..."):
                result = simulate_strategy(
                    selected_strat, df, scores,
                    risk_threshold=risk_thresh,
                    simulation_months=sim_months,
                    mrr_growth_rate=mrr_growth,
                )
                st.session_state["sim_result"] = result
        else:
            result = st.session_state["sim_result"]

        _render_sim_results(result)

    if run_custom or "custom_result" in st.session_state:
        if run_custom:
            from revenue_simulator import get_custom_simulation
            with st.spinner("Simulating custom strategy..."):
                result2 = get_custom_simulation(
                    df, scores,
                    retention_lift=c_lift, discount_pct=c_disc,
                    fixed_cost=c_cost, campaign_reach=c_reach,
                    strategy_name=c_name,
                    risk_threshold=risk_thresh, simulation_months=sim_months,
                )
                st.session_state["custom_result"] = result2
        else:
            result2 = st.session_state["custom_result"]

        _render_sim_results(result2)


def _render_sim_results(result: dict):
    """Render simulation result cards and charts."""
    st.markdown(f'<div class="section-header">📈 Results: {result["strategy_icon"]} {result["strategy_name"]}</div>', unsafe_allow_html=True)

    r1,r2,r3,r4,r5 = st.columns(5)
    kpis = [
        ("Customers Targeted", f"{result['customers_targeted']:,}", COLORS["info"]),
        ("Customers Retained", f"{result['customers_retained']:,}", COLORS["success"]),
        ("Revenue Saved",      f"${result['cumulative_revenue_saved']/1e3:.0f}K", COLORS["success"]),
        ("Total Cost",         f"${result['total_cost']/1e3:.0f}K", COLORS["warning"]),
        ("ROI",                f"{result['roi_percent']:.0f}%", COLORS["primary"]),
    ]
    for col, (label, val, color) in zip([r1,r2,r3,r4,r5], kpis):
        with col:
            st.markdown(f"""
            <div class='metric-card'>
                <div class='metric-label'>{label}</div>
                <div class='metric-value' style='color:{color};font-size:1.4rem;'>{val}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col_chart1, col_chart2 = st.columns(2)

    with col_chart1:
        # Monthly projection
        mp = pd.DataFrame(result["monthly_projection"])
        fig_monthly = go.Figure()
        fig_monthly.add_trace(go.Bar(
            x=mp["month"], y=mp["revenue_saved"],
            name="Revenue Saved", marker_color=COLORS["success"], opacity=0.7,
        ))
        fig_monthly.add_trace(go.Bar(
            x=mp["month"], y=mp["cost"],
            name="Campaign Cost", marker_color=COLORS["danger"], opacity=0.7,
        ))
        fig_monthly.add_trace(go.Scatter(
            x=mp["month"], y=mp["cumulative_net"],
            name="Cumulative Net", line=dict(color=COLORS["primary"], width=2.5),
            mode="lines+markers", marker=dict(size=5),
        ))
        fig_monthly.update_layout(
            **PLOT_LAYOUT, height=300, barmode="group",
            title="Monthly Revenue Projection",
            xaxis=dict(title="Month", color=COLORS["muted"], gridcolor="#334155"),
            yaxis=dict(title="Revenue ($)", color=COLORS["muted"], gridcolor="#334155", tickprefix="$"),
            legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", y=1.12),
        )
        st.plotly_chart(fig_monthly, use_container_width=True)

    with col_chart2:
        # Churn rate improvement gauge
        fig_churn = go.Figure()
        fig_churn.add_trace(go.Indicator(
            mode="number+delta+gauge",
            value=result["new_churn_rate"],
            delta={"reference": result["baseline_churn_rate"],
                   "valueformat": ".2f", "suffix": "%",
                   "decreasing": {"color": COLORS["success"]},
                   "increasing": {"color": COLORS["danger"]}},
            gauge={
                "axis": {"range": [0, result["baseline_churn_rate"]*1.3], "ticksuffix":"%"},
                "bar":  {"color": COLORS["success"]},
                "bgcolor": COLORS["card"],
                "threshold": {"line":{"color":COLORS["warning"],"width":2},
                              "value": result["baseline_churn_rate"]},
            },
            number={"suffix":"%","font":{"size":28,"color":COLORS["text"]}},
            title={"text":"Churn Rate After Strategy","font":{"color":COLORS["muted"],"size":12}},
        ))
        fig_churn.update_layout(**PLOT_LAYOUT, height=300)
        st.plotly_chart(fig_churn, use_container_width=True)

    # Summary table
    st.markdown(f"""
    <div style='background:#1e293b;border:1px solid #334155;border-radius:12px;padding:18px;'>
        <div style='color:#64748b;font-size:0.72rem;text-transform:uppercase;letter-spacing:.08em;font-weight:600;margin-bottom:12px;'>Detailed Simulation Results</div>
        {"".join([
            f'<div style="display:flex;justify-content:space-between;padding:7px 0;border-bottom:1px solid #334155;">'
            f'<span style="color:#94a3b8;font-size:0.85rem;">{label}</span>'
            f'<span style="color:#e2e8f0;font-weight:700;font-size:0.85rem;">{val}</span>'
            f'</div>'
            for label, val in [
                ("Total At-Risk Customers",    f"{result['at_risk_customers']:,}"),
                ("Customers Targeted",         f"{result['customers_targeted']:,}"),
                ("Customers Retained",         f"{result['customers_retained']:,}"),
                ("Baseline Churn Rate",        f"{result['baseline_churn_rate']:.2f}%"),
                ("New Churn Rate",             f"{result['new_churn_rate']:.2f}%"),
                ("Churn Rate Improvement",     f"{result['churn_rate_improvement']:.2f}pp"),
                ("Cumulative Revenue Saved",   f"${result['cumulative_revenue_saved']:,.0f}"),
                ("Discount Cost",              f"${result['discount_cost']:,.0f}"),
                ("Operational Cost",           f"${result['operational_cost']:,.0f}"),
                ("Total Campaign Cost",        f"${result['total_cost']:,.0f}"),
                ("Net Revenue",                f"${result['net_revenue']:,.0f}"),
                ("Return on Investment",       f"{result['roi_percent']:.1f}%"),
            ]
        ])}
    </div>""", unsafe_allow_html=True)
