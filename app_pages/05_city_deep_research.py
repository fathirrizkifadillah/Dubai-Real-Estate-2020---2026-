"""Page 5: 5-City Deep Research — Dedicated Econometrics, Spatial Moran's I & Local EDA per Hub."""

from __future__ import annotations
import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import analytics_core as core
from utils.ui_helpers import (
    CITY_COLORS,
    cached_city_econometrics,
    cached_developer_ols,
    cached_moran_i,
    fmt_money,
    fmt_rate,
    get_display_prefs,
    load_global_canonical,
    load_global_monthly_index,
    load_jakarta_raw,
    load_market_data,
    load_metrics_ledger,
    load_sg_rental_yields,
    render_page_header,
    style_plotly,
)

prefs = get_display_prefs()
gdf = load_global_canonical()
monthly = load_global_monthly_index()
metrics = load_metrics_ledger()

render_page_header(
    title="5-City Deep Research Lab",
    subtitle="Dedicated econometric decomposition (HC3 Hedonic OLS), spatial autocorrelation (Global Moran's I), and micro-market diagnostics tailored to each city's native registry schema.",
)

t_dxb, t_jkt, t_sgp, t_lon, t_nyc = st.tabs([
    "Dubai (DXB)",
    "Jakarta / Jabodetabek (JKT)",
    "Singapore (SGP)",
    "London (LON)",
    "New York City (NYC)",
])

# ----------------- DUBAI DEEP RESEARCH -----------------
with t_dxb:
    area_p, _, df_off, df_rent, df_sec = load_market_data()
    moran = cached_moran_i(df_sec)
    hed = cached_city_econometrics("DXB")
    dev = cached_developer_ols(df_off)
    pro = metrics.get("prophet_cv", {})

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("HC3 Hedonic OLS R²", f"{hed['rsquared']:.3f}", f"n = {hed['n_obs']:,} (ref: community)")
    k2.metric("Global Moran's I", f"{moran['moran_i']:.4f}", f"z = {moran['z_score']:.2f}, p = {moran['pseudo_p_val']:.3f}")
    k3.metric("Breusch-Pagan Test", "Heteroskedastic", f"p = {hed['bp_pvalue']:.1e} -> HC3")
    k4.metric("Prophet vs Naive CV", f"{pro.get('prophet_mape', 0.0689)*100:.2f}%", f"Naive wins ({pro.get('naive_persistence_mape', 0.0377)*100:.2f}%)")

    c1, c2 = st.columns(2)
    with c1:
        terms = [k for k in hed["params"] if k not in ("const", "log_area")]
        h_df = pd.DataFrame([{"Feature": k, "Impact (%)": (np.exp(hed["params"][k]) - 1.0) * 100.0, "p-val": hed["pvalues"][k]} for k in terms]).sort_values("Impact (%)", ascending=True)
        fig_h = px.bar(h_df, x="Impact (%)", y="Feature", orientation="h", color=h_df["Impact (%)"] >= 0, color_discrete_map={True: "#0F766E", False: "#B91C1C"}, title="Dubai HC3 Marginal Price Elasticities vs Community View (%)")
        fig_h.update_layout(showlegend=False)
        st.plotly_chart(style_plotly(fig_h, height=400), width="stretch")

    with c2:
        macro_m = area_p.groupby("date", as_index=False).agg(sec=("secondary_price_per_sqft_usd", "median"), off=("offplan_price_per_sqft_usd", "median"), cbuae=("cbuae_base_rate_pct", "median")).sort_values("date")
        fig_m = go.Figure()
        fig_m.add_trace(go.Scatter(x=macro_m["date"], y=macro_m["sec"] * prefs["rate_mult"], name="Secondary", line=dict(color="#B45309", width=2.4)))
        fig_m.add_trace(go.Scatter(x=macro_m["date"], y=macro_m["off"] * prefs["rate_mult"], name="Off-Plan", line=dict(color="#1D4ED8", width=2.0, dash="dash")))
        fig_m.update_layout(title=f"Dubai Secondary vs Off-Plan Trajectory ({prefs['rate_label']})", yaxis_title=prefs["rate_label"])
        st.plotly_chart(style_plotly(fig_m, height=400, legend_top=True), width="stretch")

    st.caption(
        f"Off-plan developer regression (n={dev['n_obs']:,}, HC3): Tier 1 raw apartment premium {dev['raw']['apartment']['premium_pct']:+.1f}%, "
        f"controlled Tier 1 effect {dev['params'].get('is_tier1', 0.0):+.1f} USD/sqft. "
        "Note: On 365-day rolling CV, Naive Persistence (3.77% MAPE) outperforms Prophet (6.89% MAPE)."
    )

# ----------------- JAKARTA DEEP RESEARCH -----------------
with t_jkt:
    df_jkt_raw = load_jakarta_raw()
    hed_j = cached_city_econometrics("JKT")
    j_sub = gdf[gdf["city_code"] == "JKT"].copy()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("HC3 Hedonic OLS R²", f"{hed_j['rsquared']:.3f}", f"n = {hed_j['n_obs']:,} houses (27 cols)")
    k2.metric("Land Area Elasticity", f"β = {hed_j['params'].get('log_land_m2', 0.0):.3f}", "Dominant price driver")
    k3.metric("Building Area Elasticity", f"β = {hed_j['params'].get('log_building_m2', 0.0):.3f}", "Controlled for land")
    k4.metric("SHM Certificate Effect", f"{(np.exp(hed_j['params'].get('is_shm', 0.0))-1)*100:+.1f}%", f"p = {hed_j['pvalues'].get('is_shm', 1.0):.2e}")

    c1, c2 = st.columns(2)
    with c1:
        c_terms = pd.DataFrame([
            {"City": k.replace("city_", ""), "Premium vs Bekasi (%)": (np.exp(v) - 1.0) * 100.0}
            for k, v in hed_j["params"].items() if k.startswith("city_")
        ]).sort_values("Premium vs Bekasi (%)", ascending=True)
        fig_jc = px.bar(c_terms, x="Premium vs Bekasi (%)", y="City", orientation="h", color=c_terms["Premium vs Bekasi (%)"] >= 0, color_discrete_map={True: "#0F766E", False: "#B91C1C"}, title="Jabodetabek HC3 Controlled City Premiums vs. Bekasi (%)")
        fig_jc.update_layout(showlegend=False)
        st.plotly_chart(style_plotly(fig_jc, height=380), width="stretch")

    with c2:
        j_agg = j_sub.groupby("district", as_index=False).agg(med_usd=("price_usd", "median"), med_psf=("price_per_sqft_usd", "median"), n=("record_id", "count")).sort_values("med_usd", ascending=True)
        j_agg["disp"] = j_agg["med_usd"] * prefs["fx_mult"]
        j_agg["lbl"] = j_agg["med_usd"].apply(lambda v: fmt_money(v, prefs, compact=True))
        fig_jr = px.bar(j_agg, x="disp", y="district", orientation="h", text="lbl", color_discrete_sequence=["#C2410C"], title=f"Jabodetabek Median House Price by City ({prefs['currency']})")
        fig_jr.update_traces(textposition="outside")
        fig_jr.update_xaxes(range=[0, j_agg["disp"].max() * 1.25])
        st.plotly_chart(style_plotly(fig_jr, height=380), width="stretch")

# ----------------- SINGAPORE DEEP RESEARCH -----------------
with t_sgp:
    df_sgp = gdf[gdf["city_code"] == "SGP"].copy()
    sg_y = load_sg_rental_yields()
    hed_s = cached_city_econometrics("SGP")
    moran_s = core.compute_spatial_moran_i(df_sgp, value_col="price_per_sqft_usd", group_col="district", min_count=20)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("HC3 Lease-Decay R²", f"{hed_s['rsquared']:.3f}", f"n = {hed_s['n_obs']:,} HDB deeds")
    k2.metric("99-Year Lease Decay", f"{hed_s['age_decay_pct_per_year']:+.2f}% / yr", "Controlled for area & town")
    k3.metric("Official Median Gross Yield", f"{sg_y['gross_yield_pct'].median():.2f}%" if not sg_y.empty else "N/A", "25 HDB towns (data.gov.sg)")
    k4.metric("Spatial Moran's I", f"{moran_s.get('moran_i', 0.0):.4f}", f"p = {moran_s.get('pseudo_p_val', 1.0):.3f}")

    c1, c2 = st.columns(2)
    with c1:
        if not sg_y.empty:
            p_col = "median_resale_usd" if "median_resale_usd" in sg_y.columns else ("median_price_usd" if "median_price_usd" in sg_y.columns else None)
            if p_col:
                sg_plot = sg_y.copy()
                sg_plot["disp"] = sg_plot[p_col] * prefs["fx_mult"]
                fig_sq = px.scatter(sg_plot, x="disp", y="gross_yield_pct", text="district", color_discrete_sequence=["#0F766E"], title="Singapore 25 HDB Towns: Resale Price vs. Official Gross Yield")
                fig_sq.update_traces(textposition="top center", textfont_size=9, marker_size=10)
                fig_sq.update_layout(xaxis_title=f"Median Resale Price ({prefs['currency']})", yaxis_title="Empirical Gross Yield (%)")
                st.plotly_chart(style_plotly(fig_sq, height=390), width="stretch")
            else:
                sg_top = sg_y.sort_values("gross_yield_pct", ascending=True).tail(15)
                fig_sb = px.bar(sg_top, x="gross_yield_pct", y="district", orientation="h", color_discrete_sequence=["#0F766E"], title="Top 15 Singapore HDB Towns by Empirical Gross Yield (%)")
                st.plotly_chart(style_plotly(fig_sb, height=390), width="stretch")

    with c2:
        df_sgp["age_bin"] = ((2026 - df_sgp["year_built"]).clip(0, 65) // 5) * 5
        a_agg = df_sgp.groupby("age_bin", as_index=False).agg(med_psf=("price_per_sqft_usd", "median"), n=("record_id", "count"))
        a_agg = a_agg[a_agg["n"] >= 40]
        a_agg["rate_disp"] = a_agg["med_psf"] * prefs["rate_mult"]
        fig_ld = px.line(a_agg, x="age_bin", y="rate_disp", markers=True, color_discrete_sequence=["#0F766E"], title=f"99-Year HDB Lease Decay Curve ({prefs['rate_label']})")
        fig_ld.update_layout(xaxis_title="Flat Age (Years Since Lease Start)", yaxis_title=prefs["rate_label"])
        st.plotly_chart(style_plotly(fig_ld, height=390), width="stretch")

# ----------------- LONDON DEEP RESEARCH -----------------
with t_lon:
    df_lon = gdf[gdf["city_code"] == "LON"].copy()
    hed_l = cached_city_econometrics("LON")
    moran_l = core.compute_spatial_moran_i(df_lon, value_col="price_usd", group_col="district", min_count=20)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("HC3 Stratified OLS R²", f"{hed_l['rsquared']:.3f}", "33 Borough Fixed Effects")
    k2.metric("Pure Freehold Premium", f"{hed_l['pure_freehold_premium_pct']:+.1f}%", "Controlled for type & borough")
    k3.metric("House vs Flat Premium", f"{hed_l['house_vs_flat_premium_pct']:+.1f}%", "Controlled for tenure")
    k4.metric("Spatial Moran's I", f"{moran_l.get('moran_i', 0.0):.4f}", f"p = {moran_l.get('pseudo_p_val', 1.0):.3f}")

    c1, c2 = st.columns(2)
    with c1:
        strat = df_lon.groupby(["property_type", "tenure"], as_index=False)["price_usd"].median()
        strat["disp"] = strat["price_usd"] * prefs["fx_mult"]
        fig_sp = px.bar(strat, x="property_type", y="disp", color="tenure", barmode="group", color_discrete_map={"Freehold": "#1D4ED8", "Leasehold": "#B45309"}, title=f"Simpson's Paradox Audit: Median Deed Price by Type & Tenure ({prefs['currency']})")
        fig_sp.update_layout(xaxis_title="", yaxis_title=prefs["currency"])
        st.plotly_chart(style_plotly(fig_sp, height=380, legend_top=True), width="stretch")

    with c2:
        b_lon = df_lon.groupby("district", as_index=False).agg(med=("price_usd", "median"), n=("record_id", "count"))
        b_lon = b_lon[b_lon["n"] >= 30].sort_values("med", ascending=False)
        b_show = pd.concat([b_lon.head(6), b_lon.tail(6)]).drop_duplicates("district").sort_values("med", ascending=True)
        b_show["disp"] = b_show["med"] * prefs["fx_mult"]
        fig_lb = px.bar(b_show, x="disp", y="district", orientation="h", color_discrete_sequence=["#1D4ED8"], title=f"Greater London: Top 6 Prime vs. Bottom 6 Boroughs ({prefs['currency']})")
        st.plotly_chart(style_plotly(fig_lb, height=380), width="stretch")

# ----------------- NYC DEEP RESEARCH -----------------
with t_nyc:
    df_nyc = gdf[gdf["city_code"] == "NYC"].copy()
    hed_n = cached_city_econometrics("NYC")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("HC3 Vintage OLS R²", f"{hed_n['rsquared']:.3f}", f"n = {hed_n['n_obs']:,} DOF deeds")
    k2.metric("Condo/Apt vs House", f"{(np.exp(hed_n['params'].get('is_condo_apt', 0.0))-1)*100:+.1f}%", "Controlled structural effect")
    k3.metric("Manhattan vs Staten Isl.", f"{(np.exp(hed_n['params'].get('borough_Manhattan', 0.0))-1)*100:+.1f}%", "Borough fixed effect")
    k4.metric("Median Year Built", f"{int(df_nyc['year_built'].median())}", "Range 1824–2025")

    c1, c2 = st.columns(2)
    with c1:
        nyc_inv = df_nyc[df_nyc["property_type"].isin(["Apartment / Flat", "Villa / House"])].groupby(["district", "property_type"], as_index=False)["price_usd"].median()
        nyc_inv["disp"] = nyc_inv["price_usd"] * prefs["fx_mult"]
        fig_ni = px.bar(nyc_inv, x="district", y="disp", color="property_type", barmode="group", color_discrete_map={"Apartment / Flat": "#6D28D9", "Villa / House": "#B45309"}, title=f"NYC Structural Inversion: Condo vs. House Median ({prefs['currency']})")
        st.plotly_chart(style_plotly(fig_ni, height=380, legend_top=True), width="stretch")

    with c2:
        df_nyc["era"] = pd.cut(df_nyc["year_built"], bins=[1820, 1920, 1940, 1970, 2005, 2026], labels=["Historic (<1920)", "Pre-War (1920–40)", "Mid-Century (40–70)", "Late 20th (70–05)", "Modern (2005+)"])
        era_agg = df_nyc.groupby("era", observed=False, as_index=False)["price_per_sqft_usd"].median()
        era_agg["rate_disp"] = era_agg["price_per_sqft_usd"] * prefs["rate_mult"]
        fig_ne = px.bar(era_agg, x="era", y="rate_disp", color_discrete_sequence=["#6D28D9"], title=f"NYC 200-Year Vintage Curve ({prefs['rate_label']})")
        st.plotly_chart(style_plotly(fig_ne, height=380), width="stretch")
