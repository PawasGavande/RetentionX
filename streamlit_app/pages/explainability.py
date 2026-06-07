"""RetentionX — Explainable AI Page"""
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import sys
sys.path.insert(0, "/home/claude/retentionx/modules")

COLORS = {"primary":"#6366f1","success":"#34d399","warning":"#fb923c","danger":"#f87171",
          "info":"#38bdf8","bg":"#0f172a","card":"#1e293b","border":"#334155","text":"#e2e8f0","muted":"#94a3b8"}
PLOT_LAYOUT = dict(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
                   font=dict(family="Inter",color=COLORS["text"]),margin=dict(l=10,r=10,t=30,b=10))


def render(data: dict, load_model):
    df    = data["df"]
    shap  = data["shap"]
    scores = data["scores"]

    st.markdown('<div class="page-title">🔬 Explainable AI (SHAP)</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Understand why customers are predicted to churn — globally and at the individual level.</div>', unsafe_allow_html=True)

    tab1, tab2 = st.tabs(["🌐 Global Feature Importance", "👤 Customer-Level Explanation"])

    # ── GLOBAL TAB ────────────────────────────────────────────────────────────
    with tab1:
        st.markdown('<div class="section-header">Top Churn Drivers — Mean |SHAP| Value</div>', unsafe_allow_html=True)
        top = shap.head(15).sort_values("shap_importance", ascending=True)

        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=top["shap_importance"], y=top["display_name"],
            orientation="h",
            marker=dict(
                color=top["shap_importance"],
                colorscale=[[0,"#1e3a5f"],[0.4,"#6366f1"],[0.7,"#f87171"],[1,"#dc2626"]],
                showscale=True,
                colorbar=dict(title="SHAP", tickfont=dict(color=COLORS["muted"])),
            ),
            text=[f"{v:.4f}" for v in top["shap_importance"]],
            textposition="outside",
            textfont=dict(color=COLORS["text"], size=11),
        ))
        fig.update_layout(
            **PLOT_LAYOUT, height=500,
            xaxis=dict(title="Mean |SHAP Value|", color=COLORS["muted"], gridcolor="#334155"),
            yaxis=dict(color=COLORS["text"], tickfont=dict(size=12)),
        )
        st.plotly_chart(fig, use_container_width=True)

        # Feature categories
        st.markdown('<div class="section-header">Feature Importance by Category</div>', unsafe_allow_html=True)
        category_map = {
            "recency_days":"RFM","purchase_frequency":"RFM","total_revenue":"RFM",
            "avg_order_value":"RFM","revenue_last_90d":"RFM","failed_payment_count":"Billing",
            "ticket_count":"Support","high_priority_tickets":"Support","avg_resolution_hours":"Support",
            "negative_sentiment_count":"Support","avg_csat":"Support","tickets_last_90d":"Support",
            "days_since_last_login":"Engagement","total_logins":"Engagement","avg_session_duration":"Engagement",
            "avg_features_used":"Engagement","logins_last_90d":"Engagement","engagement_score":"Engagement",
            "tenure_days":"Profile","mrr":"Profile","plan_tier":"Profile","contract_tier":"Profile",
            "company_size":"Profile","revenue_per_day":"Profile","complaint_rate":"Profile","avg_monthly_logins":"Engagement",
        }
        cat_colors = {"RFM":"#818cf8","Support":"#fb923c","Engagement":"#34d399","Billing":"#f87171","Profile":"#38bdf8"}
        shap_cat = shap.copy()
        shap_cat["category"] = shap_cat["feature"].map(category_map).fillna("Other")
        cat_agg = shap_cat.groupby("category")["shap_importance"].sum().sort_values(ascending=False)

        fig_cat = go.Figure(go.Pie(
            values=cat_agg.values, labels=cat_agg.index, hole=0.5,
            marker_colors=[cat_colors.get(c, COLORS["primary"]) for c in cat_agg.index],
            textinfo="percent+label",
        ))
        fig_cat.update_layout(**PLOT_LAYOUT, height=320, showlegend=False)
        col1, col2 = st.columns([1.5,1])
        with col1:
            st.plotly_chart(fig_cat, use_container_width=True)
        with col2:
            for cat, val in cat_agg.items():
                pct = val / cat_agg.sum() * 100
                color = cat_colors.get(cat, COLORS["primary"])
                st.markdown(f"""
                <div style='display:flex;justify-content:space-between;align-items:center;
                            padding:8px 14px;margin:4px 0;background:#1e293b;
                            border-left:4px solid {color};border-radius:6px;'>
                    <span style='color:#e2e8f0;font-weight:600;font-size:0.9rem;'>{cat}</span>
                    <span style='color:{color};font-weight:700;'>{pct:.1f}%</span>
                </div>""", unsafe_allow_html=True)

    # ── CUSTOMER TAB ──────────────────────────────────────────────────────────
    with tab2:
        st.markdown('<div class="section-header">Explain an Individual Customer\'s Churn Risk</div>', unsafe_allow_html=True)

        col_input, col_btn = st.columns([3, 1])
        with col_input:
            cid = st.text_input("Enter Customer ID", placeholder="e.g. CUST-00042", label_visibility="collapsed")
        with col_btn:
            use_random = st.button("🎲 Random High-Risk Customer")

        if use_random or (not cid and "explained_cid" in st.session_state):
            if use_random:
                cid = df[df["churn_risk"]=="High"].sample(1)["customer_id"].values[0]
                st.session_state["explained_cid"] = cid
            else:
                cid = st.session_state["explained_cid"]

        if not cid:
            st.info("Enter a Customer ID above or click **Random High-Risk Customer** to begin.")
            return

        from explainability import explain_customer, load_model_and_data
        try:
            model, df2, scores2 = load_model_and_data()
            exp = explain_customer(cid, df2, model, scores2, top_n=8)
        except Exception as e:
            st.error(f"Could not generate explanation: {e}")
            return

        if "error" in exp:
            st.error(exp["error"])
            return

        st.session_state["explained_cid"] = cid
        risk_color = {"High":COLORS["danger"],"Medium":COLORS["warning"],"Low":COLORS["success"]}.get(exp["churn_risk"], COLORS["muted"])

        st.markdown(f"""
        <div style='background:linear-gradient(135deg,#1e293b,#0f172a);border:1px solid #334155;
                    border-radius:14px;padding:20px 24px;margin:12px 0 20px 0;
                    border-left:5px solid {risk_color};'>
            <div style='display:flex;justify-content:space-between;align-items:center;'>
                <div>
                    <div style='font-size:1.3rem;font-weight:800;color:#f1f5f9;'>{cid}</div>
                    <div style='color:#94a3b8;margin-top:4px;font-size:0.9rem;'>Base Value: {exp["base_value"]:.4f}</div>
                </div>
                <div style='text-align:right;'>
                    <div style='font-size:2.5rem;font-weight:800;color:{risk_color};'>{exp["churn_probability"]:.1f}%</div>
                    <div style='color:#94a3b8;font-size:0.8rem;'>Churn Probability</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        col_push, col_pull = st.columns(2)

        with col_push:
            st.markdown("**🔴 Top Churn Risk Drivers**")
            drivers = [d for d in exp["drivers"] if d["shap_value"] > 0]
            if drivers:
                fig_d = go.Figure(go.Bar(
                    x=[d["shap_value"] for d in drivers],
                    y=[d["display_name"] for d in drivers],
                    orientation="h",
                    marker_color=COLORS["danger"],
                    text=[f"{d['feature_value']}" for d in drivers],
                    textposition="inside",
                    textfont=dict(color="white", size=10),
                ))
                fig_d.update_layout(**PLOT_LAYOUT, height=300,
                    xaxis=dict(title="SHAP Value (Churn Contribution)", color=COLORS["muted"], gridcolor="#334155"),
                    yaxis=dict(color=COLORS["text"]))
                st.plotly_chart(fig_d, use_container_width=True)

        with col_pull:
            st.markdown("**🟢 Retention Strengths**")
            protectors = [d for d in exp["protectors"] if d["shap_value"] < 0]
            if protectors:
                fig_p = go.Figure(go.Bar(
                    x=[abs(d["shap_value"]) for d in protectors],
                    y=[d["display_name"] for d in protectors],
                    orientation="h",
                    marker_color=COLORS["success"],
                    text=[f"{d['feature_value']}" for d in protectors],
                    textposition="inside",
                    textfont=dict(color="white", size=10),
                ))
                fig_p.update_layout(**PLOT_LAYOUT, height=300,
                    xaxis=dict(title="SHAP Value (Protective Strength)", color=COLORS["muted"], gridcolor="#334155"),
                    yaxis=dict(color=COLORS["text"]))
                st.plotly_chart(fig_p, use_container_width=True)

        # Waterfall
        st.markdown('<div class="section-header">SHAP Waterfall Breakdown</div>', unsafe_allow_html=True)
        all_feats = sorted(exp["all_features"], key=lambda x: abs(x["shap_value"]), reverse=True)[:10]
        wf_feats  = [f["display_name"] for f in all_feats]
        wf_vals   = [f["shap_value"] for f in all_feats]
        wf_colors = [COLORS["danger"] if v > 0 else COLORS["success"] for v in wf_vals]

        fig_wf = go.Figure(go.Bar(
            x=wf_vals, y=wf_feats, orientation="h",
            marker_color=wf_colors,
            text=[f"{v:+.4f}" for v in wf_vals],
            textposition="outside",
            textfont=dict(color=COLORS["text"], size=10),
        ))
        fig_wf.add_vline(x=0, line_color=COLORS["muted"], line_width=1)
        fig_wf.update_layout(**PLOT_LAYOUT, height=380,
            xaxis=dict(title="SHAP Contribution", color=COLORS["muted"], gridcolor="#334155", zeroline=True),
            yaxis=dict(color=COLORS["text"]))
        st.plotly_chart(fig_wf, use_container_width=True)
