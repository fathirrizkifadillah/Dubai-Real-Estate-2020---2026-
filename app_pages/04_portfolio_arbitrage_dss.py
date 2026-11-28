"""Page 4: Cross-Border Tax Arbitrage & Portfolio DSS (Global Markowitz + Dubai Buy-to-Let & DSCR)."""

from __future__ import annotations
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import analytics_core as core
from utils.i18n import tr
from utils.ui_helpers import (
    CITY_COLORS,
    cached_global_markowitz,
    cached_markowitz,
    fmt_money,
    get_display_prefs,
    load_market_data,
    load_sg_rental_yields,
    render_csv_download,
    render_page_header,
    render_verdict_banner,
    style_plotly,
)

prefs = get_display_prefs()
sg_yields = load_sg_rental_yields()

render_page_header(
    title=tr("Cross-Border Tax Arbitrage & Portfolio DSS", "Arbitrase Pajak Lintas Negara & Portofolio DSS"),
    subtitle=tr(
        "Scenario simulation comparing identical capital across five statutory tax regimes (Foreign Investor vs. Local Resident), empirical Markowitz SLSQP optimization, and leveraged DSCR mortgage stress testing.",
        "Simulasi skenario yang membandingkan modal identik di lima rezim pajak (Investor Asing vs. Residen Lokal), optimasi Markowitz SLSQP berbasis kovarians empiris, dan stress test KPR DSCR 2D.",
    ),
    context_note=tr(
        "Tax rates, net yields, and residency thresholds (such as UAE Golden Visa AED 2M) are indicative analytical proxies for scenario modeling and do not constitute legal, tax, or credit advice.",
        "Tarif pajak, net yield, dan ambang batas residensi (seperti UAE Golden Visa AED 2M) adalah proksi indikatif untuk simulasi skenario dan bukan nasihat hukum, pajak, atau keputusan kredit.",
    ),
)

tab_arb, tab_mark, tab_btl = st.tabs([
    tr("5-City Tax Arbitrage Simulator", "Simulator Arbitrase Pajak 5 Kota"),
    tr("Global & Dubai Markowitz Optimizer", "Optimasi Markowitz Global & Dubai"),
    tr("Leveraged Buy-to-Let & 2D DSCR Stress", "Simulasi KPR Buy-to-Let & Stress DSCR 2D"),
])

with tab_arb:
    @st.fragment
    def _tax_arbitrage_panel() -> None:
        c1, c2, c3 = st.columns(3)
        cap_disp = c1.number_input(
            tr(f"Deployable capital ({prefs['currency']})", f"Modal yang diinvestasikan ({prefs['currency']})"),
            min_value=float(50_000 * prefs["fx_mult"]),
            max_value=float(25_000_000 * prefs["fx_mult"]),
            value=float(round(500_000 * prefs["fx_mult"], -2)),
            step=float(round(50_000 * prefs["fx_mult"], -2)),
            key="arb_cap",
        )
        cap_usd = float(cap_disp / prefs["fx_mult"])
        res_labels = {"Foreign Investor": tr("Foreign Investor", "Investor Asing"), "Local Resident": tr("Local Resident", "Residen Lokal")}
        residency = c2.segmented_control(
            tr("Buyer residency profile", "Status residensi pembeli"),
            ["Foreign Investor", "Local Resident"],
            format_func=lambda x: res_labels[x],
            default="Foreign Investor",
            key="arb_res",
        ) or "Foreign Investor"
        hold_yrs = c3.slider(tr("Holding horizon (years)", "Durasi kepemilikan (tahun)"), 3, 15, 5, key="arb_hold")

        emp_yields = {}
        if not sg_yields.empty:
            emp_yields["SGP"] = float(sg_yields["gross_yield_pct"].median())
        try:
            area_p, _, _, _, _ = load_market_data()
            rec = area_p[area_p["date"] >= "2024-01-01"]
            emp_yields["DXB"] = float((rec["rental_price_per_sqft_annual_usd"] / rec["secondary_price_per_sqft_usd"] * 100.0).median())
        except Exception:
            pass

        arb_df = core.simulate_cross_border_arbitrage(cap_usd, residency, hold_yrs, empirical_yields=emp_yields)
        top_row = arb_df.iloc[0]
        render_verdict_banner(
            label=tr(f"Highest Indicative Net CAGR ({residency}, {hold_yrs}-Year Hold)", f"Net CAGR Indikatif Tertinggi ({res_labels[residency]}, {hold_yrs} Tahun)"),
            headline=f"{top_row['City']} — {top_row['Net CAGR (%/yr)']:.2f}% / {tr('yr net CAGR', 'thn net CAGR')}",
            detail=tr(
                f"Upfront entry friction: <b>{top_row['Upfront Tax Friction (%)']:.1f}%</b> ({fmt_money(top_row['Upfront Tax Cost (USD)'], prefs)}) | "
                f"Net asset acquired: <b>{fmt_money(top_row['Net Asset Purchased (USD)'], prefs)}</b> | "
                f"Projected terminal wealth: <b>{fmt_money(top_row[f'{hold_yrs}yr Total Net Wealth (USD)'], prefs)}</b>.",
                f"Friksi pajak awal: <b>{top_row['Upfront Tax Friction (%)']:.1f}%</b> ({fmt_money(top_row['Upfront Tax Cost (USD)'], prefs)}) | "
                f"Nilai aset bersih terbeli: <b>{fmt_money(top_row['Net Asset Purchased (USD)'], prefs)}</b> | "
                f"Proyeksi nilai akhir: <b>{fmt_money(top_row[f'{hold_yrs}yr Total Net Wealth (USD)'], prefs)}</b>.",
            ),
            tone="positive",
        )

        col_l, col_r = st.columns(2)
        with col_l:
            fig_cagr = px.bar(
                arb_df, x="City Code", y="Net CAGR (%/yr)", color="City Code",
                text=arb_df["Net CAGR (%/yr)"].map(lambda v: f"{v:.2f}%"),
                color_discrete_map=CITY_COLORS,
                title=tr(f"{hold_yrs}-Year Post-Tax Net CAGR ({residency})", f"Net CAGR Pasca-Pajak {hold_yrs} Tahun ({res_labels[residency]})"),
            )
            fig_cagr.update_traces(textposition="outside")
            fig_cagr.update_layout(showlegend=False)
            st.plotly_chart(style_plotly(fig_cagr, height=340), width="stretch")

        with col_r:
            fig_tax = px.bar(
                arb_df, x="City Code", y="Upfront Tax Friction (%)", color="City Code",
                text=arb_df["Upfront Tax Friction (%)"].map(lambda v: f"{v:.1f}%"),
                color_discrete_map=CITY_COLORS,
                title=tr(f"Upfront Statutory Entry Tax Friction ({residency})", f"Beban Pajak Masuk Awal ({res_labels[residency]})"),
            )
            fig_tax.update_traces(textposition="outside")
            fig_tax.update_layout(showlegend=False)
            st.plotly_chart(style_plotly(fig_tax, height=340), width="stretch")

        disp_arb = arb_df.copy()
        disp_arb[f"Upfront Tax ({prefs['currency']})"] = disp_arb["Upfront Tax Cost (USD)"].apply(lambda v: fmt_money(v, prefs))
        disp_arb[f"Net Asset ({prefs['currency']})"] = disp_arb["Net Asset Purchased (USD)"].apply(lambda v: fmt_money(v, prefs))
        disp_arb[f"{hold_yrs}yr Wealth ({prefs['currency']})"] = disp_arb[f"{hold_yrs}yr Total Net Wealth (USD)"].apply(lambda v: fmt_money(v, prefs))
        cols_show = [
            "City Code", "City", "Upfront Tax Friction (%)", f"Upfront Tax ({prefs['currency']})",
            f"Net Asset ({prefs['currency']})", "Gross Yield (%)", "Post-Tax Net Yield (%)",
            "Tax Friction Breakeven (Yrs)", f"{hold_yrs}yr Wealth ({prefs['currency']})", "Net CAGR (%/yr)",
        ]
        st.dataframe(disp_arb[cols_show], width="stretch", hide_index=True)
        render_csv_download(arb_df, f"khor_tax_arbitrage_{residency.lower().replace(' ', '_')}.csv", tr("Export arbitrage table CSV", "Unduh tabel arbitrase (CSV)"))

    _tax_arbitrage_panel()

with tab_mark:
    @st.fragment
    def _markowitz_panel() -> None:
        scope_map = {
            "global": tr("Cross-Border Global (4 Timed Hubs)", "Lintas Negara Global (4 Kota Bertanggal)"),
            "dubai": tr("Dubai Intra-City (Top 10 Zones)", "Intra-Kota Dubai (10 Zona Utama)"),
        }
        scope = st.segmented_control(
            tr("Optimization universe", "Cakupan optimasi"),
            ["global", "dubai"],
            format_func=lambda k: scope_map[k],
            default="global",
            key="mk_scope",
        ) or "global"

        c1, c2, c3, c4 = st.columns(4)
        cap_m = float(c1.number_input(tr(f"Portfolio capital ({prefs['currency']})", f"Modal portofolio ({prefs['currency']})"), min_value=float(100_000 * prefs["fx_mult"]), max_value=float(50_000_000 * prefs["fx_mult"]), value=float(round(1_000_000 * prefs["fx_mult"], -2)), step=float(round(100_000 * prefs["fx_mult"], -2)), key="mk_cap") / prefs["fx_mult"])
        rf_pct = c2.slider(tr("Risk-free rate (%)", "Suku bunga bebas risiko (%)"), 1.0, 7.0, 4.0, 0.25, key="mk_rf")
        max_w = c3.slider(tr("Max single-market weight (%)", "Bobot maks per pasar (%)"), 30, 80, 50, 5, key="mk_maxw") / 100.0
        hold_m = c4.slider(tr("Horizon (years)", "Horizon (tahun)"), 3, 10, 5, key="mk_hold")

        if scope == "global":
            res_mk = st.radio(tr("Tax regime applied to net yields", "Rezim pajak yang diterapkan"), ["Foreign Investor", "Local Resident"], horizontal=True, key="mk_res")
            mk = cached_global_markowitz(cap_m, rf_pct, max_w, hold_m, res_mk)
        else:
            mk = cached_markowitz(cap_m, rf_pct, max_w, hold_m)

        if "error" in mk:
            st.error(mk["error"])
            return

        ms, mv = mk["max_sharpe"], mk["min_volatility"]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric(tr("Max-Sharpe Expected Return", "Imbal Hasil Max-Sharpe"), f"{ms['expected_return_pct']:.2f}% / {tr('yr', 'thn')}", f"Sharpe {ms['sharpe_ratio']:.2f}")
        k2.metric(tr("Max-Sharpe Volatility", "Volatilitas Max-Sharpe"), f"{ms['volatility_pct']:.2f}%", f"Min-Vol {mv['volatility_pct']:.2f}%")
        k3.metric(tr(f"{hold_m}yr Projected Wealth", f"Proyeksi Nilai {hold_m} Thn"), fmt_money(ms["terminal_wealth_usd"], prefs, compact=True), tr("Compounded scenario", "Skenario majemuk"))
        if "is_golden_visa" in mk:
            k4.metric(tr("UAE Golden Visa Threshold", "Ambang Golden Visa UEA"), tr("Meets AED 2M", "Memenuhi AED 2M") if mk["is_golden_visa"] else tr("Below AED 2M", "Di bawah AED 2M"), tr("Indicative check only", "Indikatif saja"))
        else:
            k4.metric(tr("Covariance Window", "Jendela Kovarians"), f"{mk.get('n_months', 0)} {tr('mos', 'bln')}", tr("USD monthly returns", "Return bulanan USD"))

        col_ef, col_alloc = st.columns([1.2, 1.0])
        with col_ef:
            fig_ef = go.Figure()
            fig_ef.add_trace(go.Scatter(x=mk["frontier"]["volatility_pct"], y=mk["frontier"]["return_pct"], mode="lines", name="Efficient Frontier (SLSQP)", line=dict(color="#2563EB", width=2.5)))
            label_col = "City" if "City" in mk["assets"].columns else "Zone"
            fig_ef.add_trace(go.Scatter(x=mk["assets"]["Volatility (%)"], y=mk["assets"]["Expected Return (%)"], mode="markers+text", text=mk["assets"][label_col], textposition="top center", name=tr("Individual Markets", "Pasar Individual"), marker=dict(size=9, color="#64748B")))
            fig_ef.add_trace(go.Scatter(x=[ms["volatility_pct"]], y=[ms["expected_return_pct"]], mode="markers", name="Max Sharpe", marker=dict(size=15, symbol="star", color="#D97706")))
            fig_ef.add_trace(go.Scatter(x=[mv["volatility_pct"]], y=[mv["expected_return_pct"]], mode="markers", name="Min Volatility", marker=dict(size=12, symbol="diamond", color="#0D9488")))
            fig_ef.update_layout(title=tr("Markowitz Mean-Variance Efficient Frontier", "Kurva Efficient Frontier Markowitz"), xaxis_title=tr("Annualized Volatility (%)", "Volatilitas Tahunan (%)"), yaxis_title=tr("Expected Net Annual Return (%)", "Ekspektasi Return Tahunan (%)"))
            st.plotly_chart(style_plotly(fig_ef, height=390, legend_top=True), width="stretch")

        with col_alloc:
            st.subheader(tr("Max-Sharpe optimal weights", "Bobot optimal Max-Sharpe"))
            alloc_df = ms["allocation_df"].copy()
            alloc_df[f"{tr('Allocated', 'Alokasi')} ({prefs['currency']})"] = alloc_df["Capital Allocated (USD)"].apply(lambda v: fmt_money(v, prefs, compact=True))
            st.dataframe(alloc_df.drop(columns=["Capital Allocated (USD)"]), width="stretch", hide_index=True)

            if "correlation_matrix" in mk:
                fig_corr = px.imshow(mk["correlation_matrix"].round(2), text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title=tr("Empirical USD return correlation matrix", "Matriks korelasi return bulanan USD"))
                st.plotly_chart(style_plotly(fig_corr, height=270), width="stretch")

    _markowitz_panel()

with tab_btl:
    @st.fragment
    def _dscr_stress_panel() -> None:
        c1, c2, c3, c4 = st.columns(4)
        p_disp = c1.number_input(tr(f"Purchase price ({prefs['currency']})", f"Harga beli ({prefs['currency']})"), min_value=float(100_000 * prefs["fx_mult"]), max_value=float(20_000_000 * prefs["fx_mult"]), value=float(round(600_000 * prefs["fx_mult"], -2)), step=float(round(25_000 * prefs["fx_mult"], -2)), key="btl_p")
        r_disp = c2.number_input(tr(f"Gross annual rent ({prefs['currency']})", f"Sewa tahunan bruto ({prefs['currency']})"), min_value=float(5_000 * prefs["fx_mult"]), max_value=float(2_000_000 * prefs["fx_mult"]), value=float(round(48_000 * prefs["fx_mult"], -2)), step=float(round(2_000 * prefs["fx_mult"], -2)), key="btl_r")
        dp_pct = c3.slider(tr("Down payment (%)", "Uang muka / DP (%)"), 20, 100, 25, 5, key="btl_dp")
        rate_pct = c4.slider(tr("Base mortgage rate (%)", "Bunga KPR dasar (%)"), 2.0, 10.0, 5.25, 0.25, key="btl_rate")

        s1, s2, s3 = st.columns(3)
        shock_bps = s1.slider(tr("Interest rate shock (+bps)", "Kenaikan suku bunga (+bps)"), 0, 300, 150, 25, key="btl_shock")
        rent_drop = s2.slider(tr("Rental correction (-%)", "Koreksi harga sewa (-%)"), 0, 30, 10, 5, key="btl_rdrop")
        size_sqft = s3.number_input(tr("Unit area (sqft)", "Luas unit (sqft)"), 300.0, 10000.0, 1100.0, 50.0, key="btl_area")

        p_usd, r_usd = float(p_disp / prefs["fx_mult"]), float(r_disp / prefs["fx_mult"])
        st_res = core.stress_test_cashflow(p_usd, r_usd, size_sqft, rate_pct, shock_bps, 5.0, rent_drop, dp_pct, 25, 4.0)
        tone = "positive" if st_res["stressed_dscr"] >= 1.25 else ("warning" if st_res["stressed_dscr"] >= 1.0 else "danger")

        render_verdict_banner(
            label=tr("Leveraged Debt Service Resilience Verdict", "Status Ketahanan Arus Kas & Cicilan (DSCR)"),
            headline=f"{st_res['risk_verdict']}  (Stressed DSCR: {st_res['stressed_dscr']:.2f}x)",
            detail=tr(
                f"{st_res['action_directive']} Base DSCR: {st_res['base_dscr']:.2f}x | Stressed annual cash flow: <b>{fmt_money(st_res['stressed_annual_cashflow_usd'], prefs)}</b> | Breakeven rent drop buffer: <b>{st_res['breakeven_drop_pct']:.1f}%</b>.",
                f"DSCR Dasar: {st_res['base_dscr']:.2f}x | Arus kas tahunan pasca-stress: <b>{fmt_money(st_res['stressed_annual_cashflow_usd'], prefs)}</b> | Ruang toleransi penurunan sewa (breakeven): <b>{st_res['breakeven_drop_pct']:.1f}%</b>.",
            ),
            tone=tone,
        )

        mat = core.compute_dscr_stress_matrix(p_usd, r_usd, size_sqft, rate_pct, dp_pct, 25, 4.0, 5.0)
        fig_hm = px.imshow(
            mat.round(2), text_auto=".2f", color_continuous_scale="RdYlGn", zmin=0.75, zmax=1.60,
            labels=dict(x=tr("Rental Correction", "Koreksi Sewa"), y=tr("Mortgage Rate Shock", "Kenaikan Bunga"), color="DSCR (x)"),
            title=tr("2D Debt Service Coverage Ratio (DSCR) Stress Matrix — Banking Resilience >= 1.25x", "Matriks Heatmap Stress DSCR 2D — Batas Aman Perbankan >= 1.25x"),
        )
        st.plotly_chart(style_plotly(fig_hm, height=390), width="stretch")

    _dscr_stress_panel()
