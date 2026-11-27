"""Page 5: Decision Support System — Buy-to-Let Underwriting, Markowitz Efficient Frontier & 2D DSCR Stress Testing."""

from __future__ import annotations
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import analytics_core as core
from utils.ui_helpers import (
    build_investment_memo_markdown,
    cached_markowitz,
    convert_m,
    convert_r,
    fmt_m,
    get_display_prefs,
    load_market_data,
    style_plotly_fig,
)

area_prices, _, _, _, _ = load_market_data()
prefs = get_display_prefs()
is_aed, is_m2 = prefs["is_aed"], prefs["is_m2"]
curr_label, unit_label = prefs["curr_label"], prefs["unit_label"]

st.markdown(
    "Integrated real estate decision support: buy-to-let amortization underwriting, "
    "empirical Markowitz efficient frontier optimization, and 2D macroeconomic DSCR stress testing."
)
st.divider()

active_dss = st.segmented_control(
    "Decision Support Module",
    [
        "Buy-to-Let Underwriter",
        "Markowitz Portfolio Optimizer",
        "Macro DSCR Stress Testing",
    ],
    default="Buy-to-Let Underwriter",
    key="dss_active_module",
) or "Buy-to-Let Underwriter"

# ==============================================================================
# MODULE 1: BUY-TO-LET SINGLE ASSET UNDERWRITER
# ==============================================================================
if active_dss == "Buy-to-Let Underwriter":
    st.subheader("Buy-to-Let Cash-Flow & Amortization Underwriter")
    st.caption("Models net operating income, 4% DLD transfer fee, service charges, vacancy allowance, and mortgage amortization.")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Acquisition & Financing Terms**")
        prop_price_input = st.number_input(
            f"Purchase Price ({curr_label})",
            min_value=float(convert_m(10_000.0)), max_value=float(convert_m(50_000_000.0)),
            value=float(convert_m(600_000.0)),
            step=float(convert_m(25_000.0)), key="b2l_price",
        )
        prop_price_usd = prop_price_input / prefs["fx_mult"]
        down_pct = st.slider("Down Payment (%)", min_value=15, max_value=100, value=25, step=5, key="b2l_down")
        mortgage_rate = st.slider("Mortgage Interest Rate (%)", min_value=0.0, max_value=9.0, value=5.25, step=0.25, key="b2l_rate")
        loan_years = st.slider("Loan Tenor (Years)", min_value=5, max_value=30, value=25, step=5, key="b2l_tenor")

    with c2:
        st.markdown("**Rental Yield & Operational Assumptions**")
        annual_rent_input = st.number_input(
            f"Expected Annual Gross Rent ({curr_label})",
            min_value=float(convert_m(5_000.0)), max_value=float(convert_m(5_000_000.0)),
            value=float(convert_m(prop_price_usd * 0.075)),
            step=float(convert_m(5_000.0)), key="b2l_rent",
        )
        annual_rent_usd = annual_rent_input / prefs["fx_mult"]

        sc_input = st.slider(
            f"Annual Service Charge ({curr_label}/{unit_label})",
            min_value=float(round(convert_r(1.0), 1)), max_value=float(round(convert_r(20.0), 1)),
            value=float(round(convert_r(4.0), 1)), step=float(max(0.5, round(convert_r(0.5), 1))), key="b2l_sc",
        )
        service_charge_usd_per_sqft = sc_input / prefs["fx_mult"] / (core.M2_TO_SQFT if is_m2 else 1.0)

        default_size = 1100 if not is_m2 else int(1100 * core.SQFT_TO_M2)
        prop_size_input = st.number_input(f"Property Size ({unit_label})", min_value=20, max_value=20_000, value=default_size, step=50, key="b2l_size")
        prop_size_sqft = prop_size_input if not is_m2 else (prop_size_input * core.M2_TO_SQFT)
        vacancy_pct = st.slider("Vacancy & Maintenance Allowance (%)", min_value=0, max_value=15, value=5, step=1, key="b2l_vac")

    fin = core.simulate_buy_to_let_cashflow(
        purchase_price_usd=prop_price_usd,
        annual_rent_usd=annual_rent_usd,
        property_size_sqft=prop_size_sqft,
        down_payment_pct=down_pct,
        mortgage_rate_pct=mortgage_rate,
        loan_tenor_years=loan_years,
        service_charge_usd_per_sqft=service_charge_usd_per_sqft,
        vacancy_maintenance_pct=vacancy_pct,
    )

    st.divider()
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        with st.container(border=True):
            st.metric("Net Rental Yield", f"{fin['net_yield_pct']:.2f}%", f"Gross: {fin['gross_yield_pct']:.2f}%", delta_color="normal")
    with m2:
        with st.container(border=True):
            st.metric("Monthly Mortgage EMI", fmt_m(fin["monthly_emi_usd"]), f"{loan_years} yr @ {mortgage_rate:.2f}%", delta_color="off")
    with m3:
        with st.container(border=True):
            st.metric(
                "Net Annual Cash Flow",
                f"{fmt_m(fin['net_annual_cashflow_usd'])}/yr",
                "After debt & charges",
                delta_color="normal" if fin["net_annual_cashflow_usd"] >= 0 else "inverse",
            )
    with m4:
        with st.container(border=True):
            payback_str = f"{fin['payback_years']:.1f} yrs" if fin["payback_years"] is not None else "N/A"
            st.metric("Cash-on-Cash Return", f"{fin['cash_on_cash_pct']:.1f}%", f"Payback: {payback_str}", delta_color="normal")

    # Visual Waterfall Chart (properly converted to active currency!)
    wf_labels = ["Gross Rent", "Vacancy Allowance", "Service Charges", "NOI", "Annual Debt Service", "Net Cash Flow"]
    wf_vals_usd = [
        annual_rent_usd,
        -(annual_rent_usd - fin["effective_rent_usd"]),
        -fin["annual_service_charge_usd"],
        fin["net_operating_income_usd"],
        -fin["annual_mortgage_usd"],
        fin["net_annual_cashflow_usd"],
    ]
    wf_vals_disp = [float(convert_m(v)) for v in wf_vals_usd]

    fig_b2l = go.Figure(go.Waterfall(
        orientation="v",
        measure=["absolute", "relative", "relative", "total", "relative", "total"],
        x=wf_labels,
        y=wf_vals_disp,
        increasing={"marker": {"color": "#10b981"}},
        decreasing={"marker": {"color": "#ef4444"}},
        totals={"marker": {"color": "#c5a880"}},
    ))
    style_plotly_fig(fig_b2l, height=340, title=f"Annual Cash-Flow Waterfall ({curr_label})", margin_t=36)
    fig_b2l.update_yaxes(title=f"Annual Amount ({curr_label})", showgrid=True, gridcolor="rgba(255,255,255,0.06)")
    st.plotly_chart(fig_b2l, width="stretch")

    memo = build_investment_memo_markdown(
        "Buy-to-Let Underwriting Memo",
        {
            "Deal Parameters": {
                "Purchase Price": fmt_m(prop_price_usd),
                "Initial Cash Required (DP + 4% DLD)": fmt_m(fin["initial_equity_usd"]),
                "Loan Amount / Terms": f"{fmt_m(fin['loan_amount_usd'])} ({loan_years} yrs @ {mortgage_rate:.2f}%)",
                "Property Area": f"{prop_size_input:,} {unit_label}",
            },
            "Annual Cash-Flow Summary": {
                "Gross Annual Rent": fmt_m(annual_rent_usd),
                "Net Operating Income (NOI)": fmt_m(fin["net_operating_income_usd"]),
                "Annual Debt Service (EMI x 12)": fmt_m(fin["annual_mortgage_usd"]),
                "Net Discretionary Cash Flow": fmt_m(fin["net_annual_cashflow_usd"]),
                "Gross / Net Rental Yield": f"{fin['gross_yield_pct']:.2f}% / {fin['net_yield_pct']:.2f}%",
                "Cash-on-Cash Return": f"{fin['cash_on_cash_pct']:.2f}%",
            },
        },
    )
    st.download_button("Download Underwriting Memo (.md)", data=memo, file_name="khor_dxb_buy_to_let_memo.md", mime="text/markdown")

# ==============================================================================
# MODULE 2: MARKOWITZ EFFICIENT FRONTIER OPTIMIZER + SCENARIO COMPARISON
# ==============================================================================
elif active_dss == "Markowitz Portfolio Optimizer":
    st.subheader("Empirical Markowitz Efficient Frontier & Capital Allocator")
    st.caption(
        "Mean-variance quadratic optimization (SLSQP) computed directly on monthly historical district returns + empirical "
        "net rental yields from `area_prices_monthly.csv`, alongside rule-based archetype scenario benchmarks."
    )

    # FIXED Preset Buttons via on_click callbacks directly updating widget session state!
    if "dss_budget_input" not in st.session_state:
        st.session_state["dss_budget_input"] = float(convert_m(1_000_000.0))

    def _set_budget_preset(usd_val: float):
        st.session_state["dss_budget_input"] = float(convert_m(usd_val))

    p_col1, p_col2 = st.columns(2)
    with p_col1:
        st.markdown("**Deployable Portfolio Capital**")
        pb1, pb2, pb3, pb4 = st.columns(4)
        pb1.button("$250k", key="btn_250k", width="stretch", on_click=_set_budget_preset, args=(250_000.0,))
        pb2.button("$500k", key="btn_500k", width="stretch", on_click=_set_budget_preset, args=(500_000.0,))
        pb3.button("$1.0M", key="btn_1m", width="stretch", on_click=_set_budget_preset, args=(1_000_000.0,))
        pb4.button("$2.5M", key="btn_2m5", width="stretch", on_click=_set_budget_preset, args=(2_500_000.0,))

        budget_input = st.number_input(
            f"Total Investment Equity ({curr_label})",
            min_value=float(convert_m(50_000.0)), max_value=float(convert_m(100_000_000.0)),
            step=float(convert_m(50_000.0)), key="dss_budget_input",
        )
        budget_usd = budget_input / prefs["fx_mult"]
        horizon_yrs = st.slider("Target Hold Horizon (Years)", min_value=3, max_value=10, value=5, step=1, key="dss_horizon")

    with p_col2:
        st.markdown("**Optimization Constraints & Mode**")
        opt_mode = st.segmented_control(
            "Allocation Engine",
            ["Markowitz Max-Sharpe", "Markowitz Min-Volatility", "Rule-Based Archetypes"],
            default="Markowitz Max-Sharpe",
            key="dss_opt_mode",
        ) or "Markowitz Max-Sharpe"
        rf_rate = st.slider("Risk-Free Rate Benchmark (%)", min_value=1.0, max_value=7.0, value=4.0, step=0.25, key="dss_rf")
        max_w_pct = st.slider("Max Single-District Cap (%)", min_value=20, max_value=60, value=35, step=5, key="dss_max_w")

    # Golden Visa Indicative Threshold Banner
    is_gv = budget_usd >= core.GOLDEN_VISA_THRESHOLD_USD
    if is_gv:
        st.html(
            f"""
            <div style="background: rgba(16, 185, 129, 0.12); border: 1px solid rgba(16, 185, 129, 0.4); border-radius: 8px;
                        padding: 12px 18px; margin: 12px 0; display: flex; justify-content: space-between; align-items: center;">
                <div>
                    <span style="font-size: 12px; font-weight: 700; color: #10b981; letter-spacing: 0.05em;">✓ INDICATIVE UAE 10-YEAR GOLDEN VISA THRESHOLD MET</span>
                    <div style="font-size: 12px; color: #cbd5e1; margin-top: 2px;">Nominal capital of <b>{fmt_m(budget_usd)}</b> meets the AED 2,000,000 (~$544,500) statutory guideline. <i>(Indicative threshold check only; official approval requires verified DLD title deed &amp; immigration clearance).</i></div>
                </div>
                <div style="font-size: 18px; color: #10b981; font-weight: 800;">AED 2M+</div>
            </div>
            """
        )
    else:
        deficit_usd = core.GOLDEN_VISA_THRESHOLD_USD - budget_usd
        st.html(
            f"""
            <div style="background: rgba(56, 189, 248, 0.08); border: 1px solid rgba(56, 189, 248, 0.3); border-radius: 8px;
                        padding: 12px 18px; margin: 12px 0;">
                <span style="font-size: 12px; font-weight: 700; color: #38bdf8; letter-spacing: 0.05em;">ⓘ UAE GOLDEN VISA THRESHOLD INDICATOR</span>
                <div style="font-size: 12px; color: #cbd5e1; margin-top: 2px;">AED 2,000,000 ($544,500) nominal property value is the statutory guideline threshold. Additional equity needed: <b>{fmt_m(deficit_usd)}</b>.</div>
            </div>
            """
        )

    if opt_mode.startswith("Markowitz"):
        mk = cached_markowitz(
            area_prices,
            total_capital_usd=budget_usd,
            risk_free_rate_pct=rf_rate,
            max_weight=max_w_pct / 100.0,
            top_n_zones=10,
            target_hold_years=horizon_yrs,
        )
        if "error" in mk:
            st.error(mk["error"])
        else:
            sel_key = "max_sharpe" if "Sharpe" in opt_mode else "min_volatility"
            sol = mk[sel_key]

            pk1, pk2, pk3, pk4 = st.columns(4)
            with pk1:
                with st.container(border=True):
                    st.metric("Expected Total Return", f"{sol['expected_return_pct']:.2f}%/yr", f"Net Yield: {sol['blended_net_yield_pct']:.2f}%", delta_color="normal")
            with pk2:
                with st.container(border=True):
                    st.metric("Annualized Volatility", f"{sol['volatility_pct']:.2f}%", f"{mk['n_months_history']} mos history", delta_color="off")
            with pk3:
                with st.container(border=True):
                    st.metric("Sharpe Ratio", f"{sol['sharpe_ratio']:.2f}", f"Rf = {rf_rate:.2f}%", delta_color="normal")
            with pk4:
                with st.container(border=True):
                    st.metric(f"Projected Wealth ({horizon_yrs}yr)", fmt_m(sol["terminal_wealth_usd"]), "Compounded Total Return", delta_color="normal")

            # Efficient Frontier Plotly Visualization
            fig_ef = go.Figure()
            fig_ef.add_trace(go.Scatter(
                x=mk["frontier"]["volatility_pct"], y=mk["frontier"]["return_pct"],
                mode="lines", name="Efficient Frontier (SLSQP)", line=dict(color="#c5a880", width=3),
            ))
            fig_ef.add_trace(go.Scatter(
                x=mk["assets"]["Volatility (%)"], y=mk["assets"]["Expected Return (%)"],
                mode="markers+text", text=mk["assets"]["Zone"], textposition="top center", textfont=dict(size=10, color="#94a3b8"),
                name="Individual Dubai Districts", marker=dict(size=9, color="#38bdf8", opacity=0.8),
            ))
            fig_ef.add_trace(go.Scatter(
                x=[mk["max_sharpe"]["volatility_pct"]], y=[mk["max_sharpe"]["expected_return_pct"]],
                mode="markers", name="Max Sharpe Portfolio", marker=dict(size=15, symbol="star", color="#10b981", line=dict(width=1, color="#ffffff")),
            ))
            fig_ef.add_trace(go.Scatter(
                x=[mk["min_volatility"]["volatility_pct"]], y=[mk["min_volatility"]["expected_return_pct"]],
                mode="markers", name="Min Volatility Portfolio", marker=dict(size=13, symbol="diamond", color="#f59e0b", line=dict(width=1, color="#ffffff")),
            ))
            style_plotly_fig(fig_ef, height=400, title="Empirical Markowitz Efficient Frontier (Dubai Districts, 2020–2026)", margin_t=38)
            fig_ef.update_layout(
                xaxis=dict(title="Annualized Portfolio Volatility (%)", showgrid=True, gridcolor="rgba(255,255,255,0.06)"),
                yaxis=dict(title="Expected Annual Total Return: Appreciation + Net Yield (%)", showgrid=True, gridcolor="rgba(255,255,255,0.06)"),
                legend=dict(bgcolor="rgba(12, 16, 28, 0.85)", orientation="h", y=1.1, x=0.01),
            )
            st.plotly_chart(fig_ef, width="stretch")

            st.markdown(f"**Optimal District Allocation Table ({opt_mode})**")
            alloc_disp = sol["allocation_df"].copy()
            alloc_disp[f"Capital Allocated ({curr_label})"] = alloc_disp["Capital Allocated (USD)"].apply(lambda x: fmt_m(x))
            alloc_disp = alloc_disp.drop(columns=["Capital Allocated (USD)"])
            st.dataframe(alloc_disp, hide_index=True, width="stretch")
            st.caption(
                "Methodological Note: Historical capital appreciation is winsorized to [-5%, +12%]/yr and regularized with "
                "covariance ridge stability to prevent corner-solution extrapolation from post-2021 boom cycles."
            )
    else:
        risk_arch = st.selectbox(
            "Strategic Scenario Archetype",
            ["Balanced Strategic Barbell (50/50)", "Cash-Flow Maximizer (High Yield)", "Capital Growth & Prestige (Prime Core)"],
            index=0, key="dss_arch",
        )
        port = core.simulate_portfolio_allocation(budget_usd, risk_arch, target_hold_years=horizon_yrs)
        st.markdown(f"**Scenario Focus**: {port['description']}")

        pk1, pk2, pk3, pk4 = st.columns(4)
        with pk1:
            with st.container(border=True):
                st.metric("Blended Net Yield", f"{port['net_yield_pct']:.2f}%", f"Gross: {port['gross_yield_pct']:.2f}%", delta_color="normal")
        with pk2:
            with st.container(border=True):
                st.metric("Annual Net Cash", f"{fmt_m(port['annual_net_rental_usd'])}/yr", "Scenario Assumption", delta_color="normal")
        with pk3:
            with st.container(border=True):
                st.metric(f"Terminal Value ({horizon_yrs}yr)", fmt_m(port["terminal_asset_value_usd"]), f"+{port['annual_appreciation_pct']:.1f}%/yr", delta_color="normal")
        with pk4:
            with st.container(border=True):
                st.metric("Total Projected ROI", f"{port['total_roi_pct']:.1f}%", f"CAGR: {port['annualized_irr_pct']:.2f}%/yr", delta_color="normal")

        st.dataframe(pd.DataFrame(port["recommended_assets"]), hide_index=True, width="stretch")

        # FIXED Currency Conversion on Portfolio Equity Growth Chart!
        years_arr = list(range(0, horizon_yrs + 1))
        eq_arr = [float(convert_m(port["total_capital_usd"] * ((1.0 + port["annual_appreciation_pct"] / 100.0) ** y))) for y in years_arr]
        cum_cf_arr = [float(convert_m(port["annual_net_rental_usd"] * y)) for y in years_arr]
        tot_wealth_arr = [eq_arr[i] + cum_cf_arr[i] for i in range(len(years_arr))]

        fig_eq = go.Figure()
        fig_eq.add_trace(go.Bar(x=years_arr, y=cum_cf_arr, name="Cumulative Net Rental Cash", marker_color="#38bdf8"))
        fig_eq.add_trace(go.Bar(x=years_arr, y=eq_arr, name="Asset Equity Value", marker_color="#c5a880"))
        fig_eq.add_trace(go.Scatter(x=years_arr, y=tot_wealth_arr, name="Total Cumulative Wealth", line=dict(color="#10b981", width=3, dash="dot")))
        style_plotly_fig(fig_eq, height=350, margin_t=30)
        fig_eq.update_layout(
            barmode="stack",
            xaxis=dict(title="Hold Horizon (Years)", dtick=1, showgrid=True, gridcolor="rgba(255,255,255,0.06)"),
            yaxis=dict(title=f"Portfolio Wealth ({curr_label})", showgrid=True, gridcolor="rgba(255,255,255,0.06)"),
            legend=dict(bgcolor="rgba(12, 16, 28, 0.8)", orientation="h", y=1.1, x=0.01),
        )
        st.plotly_chart(fig_eq, width="stretch")

# ==============================================================================
# MODULE 3: MACROECONOMIC DSCR STRESS TESTING + 2D SENSITIVITY HEATMAP
# ==============================================================================
elif active_dss == "Macro DSCR Stress Testing":
    st.subheader("Macroeconomic 'What-If' Stress Testing & 2D DSCR Heatmap")
    st.caption(
        "Stress test leveraged buy-to-let holdings against CBUAE interest rate hikes and rental contractions "
        "against standard commercial banking Debt Service Coverage Ratio (DSCR) guidelines."
    )

    st_c1, st_c2 = st.columns(2)
    with st_c1:
        st.markdown("**Property & Baseline Financing**")
        st_price_input = st.number_input(
            f"Asset Valuation ({curr_label})",
            min_value=float(convert_m(50_000.0)), max_value=float(convert_m(20_000_000.0)),
            value=float(convert_m(600_000.0)),
            step=float(convert_m(25_000.0)), key="st_p_in",
        )
        st_prop_usd = st_price_input / prefs["fx_mult"]

        st_rent_input = st.number_input(
            f"Baseline Gross Rent ({curr_label}/yr)",
            min_value=float(convert_m(5_000.0)), max_value=float(convert_m(2_000_000.0)),
            value=float(convert_m(st_prop_usd * 0.075)),
            step=float(convert_m(5_000.0)), key="st_r_in",
        )
        st_annual_rent_usd = st_rent_input / prefs["fx_mult"]

        # FIXED: User-configurable property size (no longer hardcoded 1100 sqft!)
        default_st_size = 1100 if not is_m2 else int(1100 * core.SQFT_TO_M2)
        st_size_input = st.number_input(
            f"Property Area ({unit_label})",
            min_value=20, max_value=20_000, value=default_st_size, step=50, key="st_size_in",
        )
        st_size_sqft = st_size_input if not is_m2 else (st_size_input * core.M2_TO_SQFT)

        st_base_rate = st.slider("Base Mortgage Rate (%)", min_value=2.0, max_value=8.0, value=5.25, step=0.25, key="st_br")
        st_down_pct = st.slider("Equity Down Payment (%)", min_value=15, max_value=100, value=25, step=5, key="st_dp")

    with st_c2:
        st.markdown("**Macroeconomic Shock Scenarios**")
        st_rate_shock = st.slider("Interest Rate Hike Shock (+bps)", min_value=0, max_value=300, value=150, step=25, key="st_shock_bps")
        st_rent_drop = st.slider("Rental Market Contraction (-%)", min_value=0, max_value=30, value=10, step=5, key="st_rent_drop")
        st_sc_rate = st.slider(
            f"Service Charge ({curr_label}/{unit_label})",
            min_value=float(round(convert_r(1.0), 1)), max_value=float(round(convert_r(15.0), 1)),
            value=float(round(convert_r(4.0), 1)), step=float(max(0.5, round(convert_r(0.5), 1))), key="st_sc_rate",
        )
        st_sc_usd_sqft = st_sc_rate / prefs["fx_mult"] / (core.M2_TO_SQFT if is_m2 else 1.0)

    stress = core.stress_test_cashflow(
        purchase_price_usd=st_prop_usd,
        annual_rent_usd=st_annual_rent_usd,
        property_size_sqft=st_size_sqft,
        base_mortgage_rate_pct=st_base_rate,
        rate_shock_bps=float(st_rate_shock),
        rental_correction_pct=float(st_rent_drop),
        down_payment_pct=float(st_down_pct),
        service_charge_usd_per_sqft=st_sc_usd_sqft,
    )

    st.divider()
    dscr_disp = "Debt-Free" if stress["loan_amount_usd"] <= 0 else f"{stress['stressed_dscr']:.2f}x"
    st.html(
        f"""
        <div style="background: rgba(0,0,0,0.3); border-left: 4px solid {stress['verdict_color']}; border-radius: 6px; padding: 14px 18px; margin-bottom: 14px;">
            <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap;">
                <div>
                    <span style="font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; font-weight: 700; color: {stress['verdict_color']};">
                        DEBT SERVICE STRESS TEST INDICATOR (DSCR)
                    </span>
                    <div style="font-size: 20px; font-weight: 800; color: #f8fafc; margin-top: 2px;">{stress['risk_verdict']}</div>
                </div>
                <div style="text-align: right;">
                    <div style="font-size: 11px; color: #94a3b8;">Stressed DSCR Coverage</div>
                    <div style="font-size: 22px; font-weight: 800; color: {stress['verdict_color']};">{dscr_disp}</div>
                </div>
            </div>
            <div style="font-size: 13px; color: #cbd5e1; margin-top: 6px;"><b>Guideline</b>: {stress['action_directive']}</div>
        </div>
        """
    )

    sm1, sm2, sm3, sm4 = st.columns(4)
    with sm1:
        with st.container(border=True):
            st.metric("Stressed DSCR", dscr_disp, f"Base: {stress['base_dscr']:.2f}x" if stress["loan_amount_usd"] > 0 else "Unlevered", delta_color="off")
    with sm2:
        with st.container(border=True):
            emi_delta = stress["stressed_monthly_emi_usd"] - stress["base_monthly_emi_usd"]
            st.metric("Stressed Monthly EMI", fmt_m(stress["stressed_monthly_emi_usd"]), f"+{fmt_m(emi_delta)}/mo ({stress['stressed_rate_pct']:.2f}%)", delta_color="inverse")
    with sm3:
        with st.container(border=True):
            st.metric(
                "Stressed Net Cash Flow",
                f"{fmt_m(stress['stressed_annual_cashflow_usd'])}/yr",
                f"{fmt_m(stress['cashflow_gap_usd'])}/yr delta",
                delta_color="normal" if stress["stressed_annual_cashflow_usd"] >= 0 else "inverse",
            )
    with sm4:
        with st.container(border=True):
            st.metric("Max Rent Drop Breakeven", f"-{stress['breakeven_drop_pct']:.1f}%", "Zero cash-flow threshold", delta_color="off")

    chart_c1, chart_c2 = st.columns(2)
    with chart_c1:
        # FIXED Currency Conversion on Stress Bar Chart!
        metrics_labels = ["Net Operating Income", "Annual Debt Service", "Net Annual Cash Flow"]
        base_vals = [float(convert_m(v)) for v in [stress["base_noi_usd"], stress["base_annual_mortgage_usd"], stress["base_annual_cashflow_usd"]]]
        stressed_vals = [float(convert_m(v)) for v in [stress["stressed_noi_usd"], stress["stressed_annual_mortgage_usd"], stress["stressed_annual_cashflow_usd"]]]

        fig_sc = go.Figure()
        fig_sc.add_trace(go.Bar(x=metrics_labels, y=base_vals, name="Base Case", marker_color="#38bdf8"))
        fig_sc.add_trace(go.Bar(x=metrics_labels, y=stressed_vals, name=f"Stressed (+{st_rate_shock}bps, -{st_rent_drop}%)", marker_color="#f87171"))
        style_plotly_fig(fig_sc, height=360, title=f"Base vs Stressed Cash Flow ({curr_label})", margin_t=36)
        fig_sc.update_layout(
            barmode="group",
            yaxis=dict(title=f"Annual Amount ({curr_label})", showgrid=True, gridcolor="rgba(255,255,255,0.06)"),
            legend=dict(bgcolor="rgba(12, 16, 28, 0.8)", orientation="h", y=1.12, x=0.01),
        )
        st.plotly_chart(fig_sc, width="stretch")

    with chart_c2:
        # NEW Phase 3 Upgrade: 2D DSCR Sensitivity Heatmap!
        dscr_mat = core.compute_dscr_stress_matrix(
            purchase_price_usd=st_prop_usd,
            annual_rent_usd=st_annual_rent_usd,
            property_size_sqft=st_size_sqft,
            base_mortgage_rate_pct=st_base_rate,
            down_payment_pct=float(st_down_pct),
            service_charge_usd_per_sqft=st_sc_usd_sqft,
        )
        fig_hm = go.Figure(data=go.Heatmap(
            z=dscr_mat.values,
            x=dscr_mat.columns.tolist(),
            y=dscr_mat.index.tolist(),
            colorscale=[[0.0, "#ef4444"], [0.4, "#f59e0b"], [0.65, "#10b981"], [1.0, "#059669"]],
            zmin=0.5, zmax=1.8,
            text=np.round(dscr_mat.values, 2),
            texttemplate="%{text:.2f}x",
            textfont={"size": 11, "color": "#f8fafc"},
            colorbar=dict(title="DSCR"),
        ))
        style_plotly_fig(fig_hm, height=360, title="2D DSCR Resilience Matrix (Rate Hike × Rent Drop)", margin_t=36)
        fig_hm.update_layout(xaxis_title="Rental Contraction Scenario", yaxis_title="Interest Rate Shock")
        st.plotly_chart(fig_hm, width="stretch")
