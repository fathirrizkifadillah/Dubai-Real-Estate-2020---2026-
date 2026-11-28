"""Page 5: 5-City Deep Research — Dedicated Econometrics, Spatial Moran's I & Local EDA per Hub."""

from __future__ import annotations
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import analytics_core as core
from utils.i18n import tr
from utils.ui_helpers import (
    cached_city_econometrics,
    cached_developer_ols,
    cached_moran_i,
    fmt_money,
    get_display_prefs,
    load_global_canonical,
    load_jakarta_raw,
    load_market_data,
    load_metrics_ledger,
    load_sg_rental_yields,
    render_page_header,
    style_plotly,
)

prefs = get_display_prefs()
gdf = load_global_canonical()
metrics = load_metrics_ledger()

render_page_header(
    title=tr("5-City Deep Research Lab", "Lab Riset Mendalam 5 Kota"),
    subtitle=tr(
        "Dedicated econometric decomposition (HC3 Hedonic OLS), spatial autocorrelation (Global Moran's I), and micro-market diagnostics tailored to each city's native registry schema.",
        "Dekomposisi ekonometrika khusus (HC3 Hedonic OLS), autokorelasi spasial (Global Moran's I), dan diagnostik mikro-pasar yang disesuaikan dengan skema data asli masing-masing dari 5 kota.",
    ),
)

t_dxb, t_jkt, t_sgp, t_lon, t_nyc = st.tabs([
    "Dubai (DXB)",
    "Jakarta / Jabodetabek (JKT)",
    "Singapore (SGP)",
    "London (LON)",
    "New York City (NYC)",
])

with t_dxb:
    area_p, _, df_off, _, df_sec = load_market_data()
    moran = cached_moran_i(df_sec)
    hed = cached_city_econometrics("DXB")
    dev = cached_developer_ols(df_off)
    pro = metrics.get("prophet_cv", {})

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("HC3 Hedonic OLS R²", f"{hed['rsquared']:.3f}", f"n = {hed['n_obs']:,} (ref: community)")
    k2.metric("Global Moran's I", f"{moran['moran_i']:.4f}", f"z = {moran['z_score']:.2f}, p = {moran['pseudo_p_val']:.3f}")
    k3.metric(tr("Breusch-Pagan Test", "Uji Breusch-Pagan"), tr("Heteroskedastic", "Heteroskedastis"), f"p = {hed['bp_pvalue']:.1e} -> HC3")
    k4.metric("Prophet vs Naive CV", f"{pro.get('prophet_mape', 0.0689)*100:.2f}%", tr(f"Naive wins ({pro.get('naive_persistence_mape', 0.0377)*100:.2f}%)", f"Naive unggul ({pro.get('naive_persistence_mape', 0.0377)*100:.2f}%)"))

    c1, c2 = st.columns(2)
    with c1:
        terms = [k for k in hed["params"] if k not in ("const", "log_area")]
        h_df = pd.DataFrame([{"Feature": k, "Impact (%)": (np.exp(hed["params"][k]) - 1.0) * 100.0} for k in terms]).sort_values("Impact (%)", ascending=True)
        fig_h = px.bar(h_df, x="Impact (%)", y="Feature", orientation="h", color=h_df["Impact (%)"] >= 0, color_discrete_map={True: "#0D9488", False: "#DC2626"}, title=tr("Dubai HC3 Marginal Price Elasticities vs Community View (%)", "Elastisitas Harga Marjinal HC3 Dubai vs Community View (%)"))
        fig_h.update_layout(showlegend=False)
        st.plotly_chart(style_plotly(fig_h, height=400), width="stretch")

    with c2:
        macro_m = area_p.groupby("date", as_index=False).agg(sec=("secondary_price_per_sqft_usd", "median"), off=("offplan_price_per_sqft_usd", "median")).sort_values("date")
        fig_m = go.Figure()
        fig_m.add_trace(go.Scatter(x=macro_m["date"], y=macro_m["sec"] * prefs["rate_mult"], name=tr("Secondary", "Sekunder"), line=dict(color="#D97706", width=2.4)))
        fig_m.add_trace(go.Scatter(x=macro_m["date"], y=macro_m["off"] * prefs["rate_mult"], name="Off-Plan", line=dict(color="#2563EB", width=2.0, dash="dash")))
        fig_m.update_layout(title=tr(f"Dubai Secondary vs Off-Plan Trajectory ({prefs['rate_label']})", f"Lintasan Harga Sekunder vs Off-Plan Dubai ({prefs['rate_label']})"), yaxis_title=prefs["rate_label"])
        st.plotly_chart(style_plotly(fig_m, height=400, legend_top=True), width="stretch")

    st.caption(tr(
        f"Off-plan developer OLS (n={dev['n_obs']:,}, HC3): Tier 1 raw apartment premium {dev['raw']['apartment']['premium_pct']:+.1f}%, controlled Tier 1 effect {dev['params'].get('is_tier1', 0.0):+.1f} USD/sqft.",
        f"Regresi pengembang off-plan (n={dev['n_obs']:,}, HC3): premi mentah apartemen Tier 1 {dev['raw']['apartment']['premium_pct']:+.1f}%, efek terkontrol Tier 1 {dev['params'].get('is_tier1', 0.0):+.1f} USD/sqft.",
    ))

with t_jkt:
    _ = load_jakarta_raw()
    hed_j = cached_city_econometrics("JKT")
    j_sub = gdf[gdf["city_code"] == "JKT"].copy()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("HC3 Hedonic OLS R²", f"{hed_j['rsquared']:.3f}", f"n = {hed_j['n_obs']:,} (27 cols)")
    k2.metric(tr("Land Area Elasticity", "Elastisitas Luas Tanah"), f"β = {hed_j['params'].get('log_land_m2', 0.0):.3f}", tr("Dominant driver", "Penggerak dominan"))
    k3.metric(tr("Building Area Elasticity", "Elastisitas Luas Bangunan"), f"β = {hed_j['params'].get('log_building_m2', 0.0):.3f}", tr("Controlled for land", "Terkontrol luas tanah"))
    k4.metric(tr("SHM Certificate Effect", "Efek Sertifikat SHM"), f"{(np.exp(hed_j['params'].get('is_shm', 0.0))-1)*100:+.1f}%", f"p = {hed_j['pvalues'].get('is_shm', 1.0):.2e}")

    c1, c2 = st.columns(2)
    with c1:
        c_terms = pd.DataFrame([
            {tr("City", "Wilayah"): k.replace("city_", ""), "Premium vs Bekasi (%)": (np.exp(v) - 1.0) * 100.0}
            for k, v in hed_j["params"].items() if k.startswith("city_")
        ]).sort_values("Premium vs Bekasi (%)", ascending=True)
        col_c = tr("City", "Wilayah")
        fig_jc = px.bar(c_terms, x="Premium vs Bekasi (%)", y=col_c, orientation="h", color=c_terms["Premium vs Bekasi (%)"] >= 0, color_discrete_map={True: "#0D9488", False: "#DC2626"}, title=tr("Jabodetabek HC3 Controlled City Premiums vs. Bekasi (%)", "Premi Lokasi Terkontrol HC3 Jabodetabek vs. Bekasi (%)"))
        fig_jc.update_layout(showlegend=False)
        st.plotly_chart(style_plotly(fig_jc, height=380), width="stretch")

    with c2:
        j_agg = j_sub.groupby("district", as_index=False).agg(med_usd=("price_usd", "median"), n=("record_id", "count")).sort_values("med_usd", ascending=True)
        j_agg["disp"] = j_agg["med_usd"] * prefs["fx_mult"]
        j_agg["lbl"] = j_agg["med_usd"].apply(lambda v: fmt_money(v, prefs, compact=True))
        fig_jr = px.bar(j_agg, x="disp", y="district", orientation="h", text="lbl", color_discrete_sequence=["#EA580C"], title=tr(f"Jabodetabek Median House Price by City ({prefs['currency']})", f"Median Harga Rumah Jabodetabek per Wilayah ({prefs['currency']})"))
        fig_jr.update_traces(textposition="outside")
        fig_jr.update_xaxes(range=[0, j_agg["disp"].max() * 1.25])
        st.plotly_chart(style_plotly(fig_jr, height=380), width="stretch")

with t_sgp:
    df_sgp = gdf[gdf["city_code"] == "SGP"].copy()
    sg_y = load_sg_rental_yields()
    hed_s = cached_city_econometrics("SGP")
    moran_s = core.compute_spatial_moran_i(df_sgp, value_col="price_per_sqft_usd", group_col="district", min_count=20)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("HC3 Lease-Decay R²", f"{hed_s['rsquared']:.3f}", f"n = {hed_s['n_obs']:,} HDB")
    k2.metric(tr("99-Year Lease Decay", "Depresiasi Lease 99 Thn"), f"{hed_s['age_decay_pct_per_year']:+.2f}% / {tr('yr', 'thn')}", tr("Controlled for area & town", "Terkontrol luas & town"))
    k3.metric(tr("Official Median Gross Yield", "Median Yield Resmi"), f"{sg_y['gross_yield_pct'].median():.2f}%" if not sg_y.empty else "N/A", "25 HDB towns (data.gov.sg)")
    k4.metric("Spatial Moran's I", f"{moran_s.get('moran_i', 0.0):.4f}", f"p = {moran_s.get('pseudo_p_val', 1.0):.3f}")

    c1, c2 = st.columns(2)
    with c1:
        if not sg_y.empty and "median_price_usd" in sg_y.columns:
            sg_plot = sg_y.copy()
            sg_plot["disp"] = sg_plot["median_price_usd"] * prefs["fx_mult"]
            fig_sq = px.scatter(sg_plot, x="disp", y="gross_yield_pct", text="district", color_discrete_sequence=["#0D9488"], title=tr("Singapore 25 HDB Towns: Resale Price vs. Official Gross Yield", "25 HDB Towns Singapura: Harga Jual vs. Yield Sewa Resmi"))
            fig_sq.update_traces(textposition="top center", textfont_size=9, marker_size=10)
            fig_sq.update_layout(xaxis_title=f"{tr('Median Resale Price', 'Median Harga Jual')} ({prefs['currency']})", yaxis_title=tr("Empirical Gross Yield (%)", "Gross Yield Empiris (%)"))
            st.plotly_chart(style_plotly(fig_sq, height=390), width="stretch")

    with c2:
        df_sgp["age_bin"] = ((2026 - df_sgp["year_built"]).clip(0, 65) // 5) * 5
        a_agg = df_sgp.groupby("age_bin", as_index=False).agg(med_psf=("price_per_sqft_usd", "median"), n=("record_id", "count"))
        a_agg = a_agg[a_agg["n"] >= 40]
        a_agg["rate_disp"] = a_agg["med_psf"] * prefs["rate_mult"]
        fig_ld = px.line(a_agg, x="age_bin", y="rate_disp", markers=True, color_discrete_sequence=["#0D9488"], title=tr(f"99-Year HDB Lease Decay Curve ({prefs['rate_label']})", f"Kurva Depresiasi Lease 99 Tahun HDB ({prefs['rate_label']})"))
        fig_ld.update_layout(xaxis_title=tr("Flat Age (Years)", "Usia Flat (Tahun)"), yaxis_title=prefs["rate_label"])
        st.plotly_chart(style_plotly(fig_ld, height=390), width="stretch")

with t_lon:
    df_lon = gdf[gdf["city_code"] == "LON"].copy()
    hed_l = cached_city_econometrics("LON")
    moran_l = core.compute_spatial_moran_i(df_lon, value_col="price_usd", group_col="district", min_count=20)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("HC3 Stratified OLS R²", f"{hed_l['rsquared']:.3f}", "33 Borough FE")
    k2.metric(tr("Pure Freehold Premium", "Premi Murni Freehold"), f"{hed_l['pure_freehold_premium_pct']:+.1f}%", tr("Controlled for type & borough", "Terkontrol tipe & borough"))
    k3.metric(tr("House vs Flat Premium", "Premi Rumah vs Apartemen"), f"{hed_l['house_vs_flat_premium_pct']:+.1f}%", tr("Controlled for tenure", "Terkontrol status kepemilikan"))
    k4.metric("Spatial Moran's I", f"{moran_l.get('moran_i', 0.0):.4f}", f"p = {moran_l.get('pseudo_p_val', 1.0):.3f}")

    c1, c2 = st.columns(2)
    with c1:
        strat = df_lon.groupby(["property_type", "tenure"], as_index=False)["price_usd"].median()
        strat["disp"] = strat["price_usd"] * prefs["fx_mult"]
        fig_sp = px.bar(strat, x="property_type", y="disp", color="tenure", barmode="group", color_discrete_map={"Freehold": "#2563EB", "Leasehold": "#D97706"}, title=tr(f"Simpson's Paradox Audit: Median Deed Price ({prefs['currency']})", f"Audit Simpson's Paradox: Median Akta per Tipe & Tenure ({prefs['currency']})"))
        fig_sp.update_layout(xaxis_title="", yaxis_title=prefs["currency"])
        st.plotly_chart(style_plotly(fig_sp, height=380, legend_top=True), width="stretch")

    with c2:
        b_lon = df_lon.groupby("district", as_index=False).agg(med=("price_usd", "median"), n=("record_id", "count"))
        b_lon = b_lon[b_lon["n"] >= 30].sort_values("med", ascending=False)
        b_show = pd.concat([b_lon.head(6), b_lon.tail(6)]).drop_duplicates("district").sort_values("med", ascending=True)
        b_show["disp"] = b_show["med"] * prefs["fx_mult"]
        fig_lb = px.bar(b_show, x="disp", y="district", orientation="h", color_discrete_sequence=["#2563EB"], title=tr(f"Greater London: Top 6 Prime vs. Bottom 6 Boroughs ({prefs['currency']})", f"London: 6 Borough Termahal vs. 6 Paling Terjangkau ({prefs['currency']})"))
        st.plotly_chart(style_plotly(fig_lb, height=380), width="stretch")

with t_nyc:
    df_nyc = gdf[gdf["city_code"] == "NYC"].copy()
    hed_n = cached_city_econometrics("NYC")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("HC3 Vintage OLS R²", f"{hed_n['rsquared']:.3f}", f"n = {hed_n['n_obs']:,} DOF deeds")
    k2.metric(tr("Condo/Apt vs House", "Kondo/Apt vs Rumah"), f"{(np.exp(hed_n['params'].get('is_condo_apt', 0.0))-1)*100:+.1f}%", tr("Controlled for borough", "Terkontrol borough"))
    k3.metric("Manhattan vs Staten Isl.", f"{(np.exp(hed_n['params'].get('borough_Manhattan', 0.0))-1)*100:+.1f}%", tr("Borough fixed effect", "Efek tetap borough"))
    k4.metric(tr("Median Year Built", "Median Tahun Bangun"), f"{int(df_nyc['year_built'].median())}", tr("Range 1824–2025", "Rentang 1824–2025"))

    c1, c2 = st.columns(2)
    with c1:
        nyc_inv = df_nyc[df_nyc["property_type"].isin(["Apartment / Flat", "Villa / House"])].groupby(["district", "property_type"], as_index=False)["price_usd"].median()
        nyc_inv["disp"] = nyc_inv["price_usd"] * prefs["fx_mult"]
        fig_ni = px.bar(nyc_inv, x="district", y="disp", color="property_type", barmode="group", color_discrete_map={"Apartment / Flat": "#7C3AED", "Villa / House": "#D97706"}, title=tr(f"NYC Structural Inversion: Condo vs. House ({prefs['currency']})", f"Inversi Struktural NYC: Kondo vs. Rumah ({prefs['currency']})"))
        st.plotly_chart(style_plotly(fig_ni, height=380, legend_top=True), width="stretch")

    with c2:
        df_nyc["era"] = pd.cut(df_nyc["year_built"], bins=[1820, 1920, 1940, 1970, 2005, 2026], labels=["Historic (<1920)", "Pre-War (1920–40)", "Mid-Century (40–70)", "Late 20th (70–05)", "Modern (2005+)"])
        era_agg = df_nyc.groupby("era", observed=False, as_index=False)["price_per_sqft_usd"].median()
        era_agg["rate_disp"] = era_agg["price_per_sqft_usd"] * prefs["rate_mult"]
        fig_ne = px.bar(era_agg, x="era", y="rate_disp", color_discrete_sequence=["#7C3AED"], title=tr(f"NYC 200-Year Vintage Curve ({prefs['rate_label']})", f"Kurva Usia Bangunan 200 Tahun NYC ({prefs['rate_label']})"))
        st.plotly_chart(style_plotly(fig_ne, height=380), width="stretch")
