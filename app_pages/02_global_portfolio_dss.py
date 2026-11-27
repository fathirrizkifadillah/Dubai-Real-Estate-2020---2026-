"""Page 2: Cross-Border Markowitz Efficient Frontier & Multi-City 2D DSCR Stress Testing DSS."""

from __future__ import annotations
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import analytics_core as core
from utils.ui_helpers import (
    build_investment_memo_markdown,
    cached_global_markowitz,
    convert_m,
    fmt_m,
    get_display_prefs,
    load_global_monthly_index,
    load_sg_rental_yields,
    style_plotly_fig,
)

monthly_idx = load_global_monthly_index()
sg_yields = load_sg_rental_yields()
prefs = get_display_prefs()
curr_label, unit_label = prefs["curr_label"], prefs["unit_label"]
is_m2 = prefs["is_m2"]
sg_med_gross = float(sg_yields["gross_yield_pct"].median()) if not sg_yields.empty else None

st.markdown(
    "Cross-border mean-variance portfolio optimization (`scipy.optimize` SLSQP) across international real estate hubs "
    "and localized mortgage DSCR stress testing calibrated to each city's central bank rate."
)
st.divider()

dss_mode = st.segmented_control(
    "Global DSS Module",
    ["Cross-Border Markowitz Frontier", "Multi-City Buy-to-Let & 2D DSCR Stress"],
    default="Cross-Border Markowitz Frontier",
    key="gdss_mode",
) or "Cross-Border Markowitz Frontier"

if dss_mode == "Cross-Border Markowitz Frontier":
    st.subheader("Cross-Border Markowitz Efficient Frontier (DXB · SGP · LON · NYC)")
    st.caption(
        "Empirical monthly USD return covariance matrix across timestamped international markets combined with post-tax "
        "net rental yields (amortizing upfront entry taxes over your hold horizon)."
    )

    if "gdss_budget_input" not in st.session_state:
        st.session_state["gdss_budget_input"] = float(convert_m(1_000_000.0))

    def _set_g_preset(usd_v: float):
        st.session_state["gdss_budget_input"] = float(convert_m(usd_v))

    c1, c2 = st.columns(2)
    with c1:
        pb1, pb2, pb3, pb4 = st.columns(4)
        pb1.button("$500k", key="gbtn_500k", width="stretch", on_click=_set_g_preset, args=(500_000.0,))
        pb2.button("$1.0M", key="gbtn_1m", width="stretch", on_click=_set_g_preset, args=(1_000_000.0,))
        pb3.button("$2.5M", key="gbtn_2m5", width="stretch", on_click=_set_g_preset, args=(2_500_000.0,))
        pb4.button("$5.0M", key="gbtn_5m", width="stretch", on_click=_set_g_preset, args=(5_000_000.0,))

        cap_in = st.number_input(
            f"Global Portfolio Capital ({curr_label})",
            min_value=float(convert_m(100_000.0)),
            max_value=float(convert_m(100_000_000.0)),
            step=float(convert_m(100_000.0)),
            key="gdss_budget_input",
        )
        cap_usd = cap_in / prefs["fx_mult"]
        g_hold = st.slider("Target Hold Horizon (Years)", min_value=3, max_value=15, value=5, step=1, key="gdss_hold")

    with c2:
        g_res = st.segmented_control(
            "Tax Residency Profile",
            ["Foreign Investor", "Local Resident / Citizen"],
            default="Foreign Investor",
            key="gdss_res",
            width="stretch",
        ) or "Foreign Investor"
        g_opt = st.segmented_control(
            "Target Portfolio",
            ["Max-Sharpe Ratio", "Min-Volatility"],
            default="Max-Sharpe Ratio",
            key="gdss_target",
            width="stretch",
        ) or "Max-Sharpe Ratio"
        g_rf = st.slider("Risk-Free Rate (%)", min_value=1.0, max_value=6.5, value=4.0, step=0.25, key="gdss_rf")
        g_cap = st.slider("Max Single-City Allocation Cap (%)", min_value=30, max_value=80, value=50, step=5, key="gdss_cap")

    gmk = cached_global_markowitz(
        monthly_idx,
        total_capital_usd=cap_usd,
        risk_free_rate_pct=g_rf,
        max_weight=g_cap / 100.0,
        target_hold_years=g_hold,
        buyer_residency=g_res,
        sg_yield_override=sg_med_gross,
    )

    if "error" in gmk:
        st.error(gmk["error"])
    else:
        sol = gmk["max_sharpe"] if "Sharpe" in g_opt else gmk["min_volatility"]
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            with st.container(border=True):
                st.metric("Expected Net Return", f"{sol['expected_return_pct']:.2f}%/yr", f"{g_res}", delta_color="normal")
        with k2:
            with st.container(border=True):
                st.metric("Annualized Volatility", f"{sol['volatility_pct']:.2f}%", f"{gmk['n_months']} monthly obs", delta_color="off")
        with k3:
            with st.container(border=True):
                st.metric("Portfolio Sharpe Ratio", f"{sol['sharpe_ratio']:.2f}", f"Rf = {g_rf:.2f}%", delta_color="normal")
        with k4:
            with st.container(border=True):
                st.metric(f"Projected Wealth ({g_hold}yr)", fmt_m(sol["terminal_wealth_usd"]), "Compounded Net USD", delta_color="normal")

        vc1, vc2 = st.columns([1.3, 1.0])
        with vc1:
            fig_ef = go.Figure()
            fig_ef.add_trace(go.Scatter(
                x=gmk["frontier"]["volatility_pct"], y=gmk["frontier"]["return_pct"],
                mode="lines", name="Global Efficient Frontier", line=dict(color="#c5a880", width=3),
            ))
            fig_ef.add_trace(go.Scatter(
                x=gmk["assets"]["Volatility (%)"], y=gmk["assets"]["Expected Return (%)"],
                mode="markers+text", text=gmk["assets"]["City"], textposition="top center",
                name="Individual Global Hubs", marker=dict(size=12, color="#38bdf8"),
            ))
            fig_ef.add_trace(go.Scatter(
                x=[gmk["max_sharpe"]["volatility_pct"]], y=[gmk["max_sharpe"]["expected_return_pct"]],
                mode="markers", name="Max Sharpe", marker=dict(size=16, symbol="star", color="#10b981", line=dict(width=1, color="#fff")),
            ))
            fig_ef.add_trace(go.Scatter(
                x=[gmk["min_volatility"]["volatility_pct"]], y=[gmk["min_volatility"]["expected_return_pct"]],
                mode="markers", name="Min Volatility", marker=dict(size=13, symbol="diamond", color="#f59e0b", line=dict(width=1, color="#fff")),
            ))
            style_plotly_fig(fig_ef, height=380, title="Cross-Border Markowitz Efficient Frontier", margin_t=38)
            fig_ef.update_layout(
                xaxis_title="Annualized USD Return Volatility (%)",
                yaxis_title="Expected Annual Net Return (%)",
                legend=dict(orientation="h", y=1.12, x=0.01),
            )
            st.plotly_chart(fig_ef, width="stretch")

        with vc2:
            corr = gmk["correlation_matrix"]
            fig_corr = go.Figure(data=go.Heatmap(
                z=corr.values, x=corr.columns.tolist(), y=corr.index.tolist(),
                zmin=-1, zmax=1, colorscale="RdBu",
                text=np.round(corr.values, 2), texttemplate="%{text:.2f}",
                textfont={"size": 12},
            ))
            style_plotly_fig(fig_corr, height=380, title="Cross-City Return Correlation Matrix", margin_t=38)
            st.plotly_chart(fig_corr, width="stretch")

        st.markdown(f"**Optimal Cross-Border Capital Allocation ({g_opt})**")
        alloc_df = sol["allocation_df"].copy()
        alloc_df[f"Capital Allocated ({curr_label})"] = alloc_df["Capital Allocated (USD)"].apply(lambda x: fmt_m(x))
        st.dataframe(alloc_df.drop(columns=["Capital Allocated (USD)"]), hide_index=True, width="stretch")

elif dss_mode == "Multi-City Buy-to-Let & 2D DSCR Stress":
    st.subheader("Localized Buy-to-Let Underwriting & 2D DSCR Stress Matrix")
    st.caption("Select any of the 5 global hubs to auto-load its central bank mortgage benchmark and run rate + rental shocks.")

    city_map = {f"{v['city']} ({k}) — {v['central_bank']}": k for k, v in core.GLOBAL_CITY_PROFILES.items()}
    sel_lbl = st.selectbox("Select City Financing Regime", list(city_map.keys()), index=0, key="gstress_city")
    code = city_map[sel_lbl]
    prof = core.GLOBAL_CITY_PROFILES[code]

    st.info(
        f"**{prof['city']} Financing Profile**: Central Bank = **{prof['central_bank']}** · "
        f"Typical Mortgage = **{prof['typical_mortgage_rate_pct']:.2f}%** · "
        f"Local Entry Tax = **{prof['local_entry_tax_pct']:.1f}%** · Rental Tax = **{prof['rental_income_tax_pct']:.0f}%**. "
        f"_{prof['regulatory_note']}_"
    )

    c1, c2 = st.columns(2)
    with c1:
        p_in = st.number_input(
            f"Property Purchase Price ({curr_label})",
            min_value=float(convert_m(50_000.0)), max_value=float(convert_m(30_000_000.0)),
            value=float(convert_m(500_000.0)), step=float(convert_m(25_000.0)),
            key=f"gs_price_{code}",
        )
        p_usd = p_in / prefs["fx_mult"]
        def_gross = sg_med_gross if (code == "SGP" and sg_med_gross) else prof["default_gross_yield_pct"]
        r_in = st.number_input(
            f"Baseline Annual Gross Rent ({curr_label}/yr)",
            min_value=float(convert_m(2_000.0)), max_value=float(convert_m(3_000_000.0)),
            value=float(convert_m(p_usd * (def_gross / 100.0))), step=float(convert_m(2_500.0)),
            key=f"gs_rent_{code}",
        )
        r_usd = r_in / prefs["fx_mult"]

        def_sz = int(1000 * core.SQFT_TO_M2) if is_m2 else 1000
        sz_in = st.number_input(f"Property Area ({unit_label})", min_value=20, max_value=20_000, value=def_sz, step=50, key=f"gs_sz_{code}")
        sz_sqft = float(sz_in * core.M2_TO_SQFT) if is_m2 else float(sz_in)

    with c2:
        base_rate = st.slider(
            f"Base Mortgage Rate (% · {prof['central_bank']})",
            min_value=1.0, max_value=13.0, value=float(prof["typical_mortgage_rate_pct"]), step=0.25, key=f"gs_rate_{code}",
        )
        down_pct = st.slider("Down Payment (%)", min_value=15, max_value=100, value=25, step=5, key=f"gs_dp_{code}")
        rate_shock = st.slider("Interest Rate Hike Shock (+bps)", min_value=0, max_value=300, value=150, step=25, key=f"gs_bps_{code}")
        rent_drop = st.slider("Rental Market Drop (-%)", min_value=0, max_value=30, value=10, step=5, key=f"gs_drop_{code}")

    sc_usd_sqft = (p_usd * (prof["annual_opex_drag_pct"] / 100.0)) / max(sz_sqft, 1.0)
    stress = core.stress_test_cashflow(
        purchase_price_usd=p_usd,
        annual_rent_usd=r_usd,
        property_size_sqft=sz_sqft,
        base_mortgage_rate_pct=base_rate,
        rate_shock_bps=float(rate_shock),
        rental_correction_pct=float(rent_drop),
        down_payment_pct=float(down_pct),
        service_charge_usd_per_sqft=sc_usd_sqft,
    )

    dscr_txt = "Debt-Free" if stress["loan_amount_usd"] <= 0 else f"{stress['stressed_dscr']:.2f}x"
    st.html(
        f"""
        <div style="background: rgba(0,0,0,0.3); border-left: 4px solid {stress['verdict_color']}; border-radius: 6px; padding: 14px 18px; margin: 12px 0;">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap;">
                <div>
                    <span style="font-size:11px; font-weight:700; color:{stress['verdict_color']}; text-transform:uppercase;">
                        {prof['city']} DEBT SERVICE STRESS INDICATOR (DSCR)
                    </span>
                    <div style="font-size:20px; font-weight:800; color:#f8fafc;">{stress['risk_verdict']}</div>
                </div>
                <div style="text-align:right;">
                    <div style="font-size:11px; color:#94a3b8;">Stressed DSCR</div>
                    <div style="font-size:22px; font-weight:800; color:{stress['verdict_color']};">{dscr_txt}</div>
                </div>
            </div>
            <div style="font-size:12px; color:#cbd5e1; margin-top:4px;"><b>Guideline</b>: {stress['action_directive']}</div>
        </div>
        """
    )

    sc1, sc2 = st.columns(2)
    with sc1:
        labels = ["Net Operating Income", "Annual Debt Service", "Net Annual Cash Flow"]
        b_vals = [float(convert_m(v)) for v in [stress["base_noi_usd"], stress["base_annual_mortgage_usd"], stress["base_annual_cashflow_usd"]]]
        s_vals = [float(convert_m(v)) for v in [stress["stressed_noi_usd"], stress["stressed_annual_mortgage_usd"], stress["stressed_annual_cashflow_usd"]]]
        fig_bar = go.Figure()
        fig_bar.add_trace(go.Bar(x=labels, y=b_vals, name="Base Case", marker_color="#38bdf8"))
        fig_bar.add_trace(go.Bar(x=labels, y=s_vals, name=f"Stressed (+{rate_shock}bps, -{rent_drop}%)", marker_color="#f87171"))
        style_plotly_fig(fig_bar, height=350, title=f"{prof['city']} Base vs Stressed Cash Flow ({curr_label})", margin_t=36)
        fig_bar.update_layout(barmode="group", yaxis_title=f"Annual ({curr_label})", legend=dict(orientation="h", y=1.12, x=0.01))
        st.plotly_chart(fig_bar, width="stretch")

    with sc2:
        mat = core.compute_dscr_stress_matrix(
            purchase_price_usd=p_usd, annual_rent_usd=r_usd, property_size_sqft=sz_sqft,
            base_mortgage_rate_pct=base_rate, down_payment_pct=float(down_pct),
            service_charge_usd_per_sqft=sc_usd_sqft,
        )
        fig_hm = go.Figure(data=go.Heatmap(
            z=mat.values, x=mat.columns.tolist(), y=mat.index.tolist(),
            colorscale=[[0.0, "#ef4444"], [0.4, "#f59e0b"], [0.65, "#10b981"], [1.0, "#059669"]],
            zmin=0.5, zmax=1.8, text=np.round(mat.values, 2), texttemplate="%{text:.2f}x",
            textfont={"size": 11, "color": "#f8fafc"}, colorbar=dict(title="DSCR"),
        ))
        style_plotly_fig(fig_hm, height=350, title=f"{prof['city']} 2D DSCR Resilience Matrix", margin_t=36)
        st.plotly_chart(fig_hm, width="stretch")

    memo = build_investment_memo_markdown(
        f"Stress Test & Debt Underwriting Memo — {prof['city']}",
        {
            "Financing Parameters": {
                "City / Central Bank": f"{prof['city']} ({prof['central_bank']})",
                "Purchase Price": fmt_m(p_usd),
                "Base vs Stressed Rate": f"{base_rate:.2f}% -> {stress['stressed_rate_pct']:.2f}% (+{rate_shock} bps)",
                "Down Payment": f"{down_pct}%",
            },
            "Stress Outcomes": {
                "Base vs Stressed DSCR": f"{stress['base_dscr']:.2f}x -> {dscr_txt}",
                "Stressed Monthly EMI": fmt_m(stress["stressed_monthly_emi_usd"]),
                "Stressed Net Cash Flow": f"{fmt_m(stress['stressed_annual_cashflow_usd'])}/yr",
                "Max Rent Drop Breakeven": f"-{stress['breakeven_drop_pct']:.1f}%",
                "Verdict": str(stress["risk_verdict"]),
            },
        },
    )
    st.download_button("Download Stress Test Memo (.md)", data=memo, file_name=f"khor_global_stress_{code.lower()}.md", mime="text/markdown")
