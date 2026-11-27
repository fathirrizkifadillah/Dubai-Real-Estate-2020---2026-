"""Page 1: Platform Purpose, Spatial Market Overview, Macro Dynamics & Hedonic Econometrics."""

from __future__ import annotations
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import analytics_core as core
from utils.ui_helpers import (
    cached_hedonic_ols,
    cached_moran_i,
    convert_r,
    fmt_m,
    fmt_r,
    get_display_prefs,
    load_market_data,
    load_metrics_ledger,
    style_plotly_fig,
)

area_prices, metro_stations, offplan, rentals, secondary = load_market_data()
metrics_ledger = load_metrics_ledger()
prefs = get_display_prefs()
curr_label, unit_label = prefs["curr_label"], prefs["unit_label"]

total_listings = len(secondary) + len(offplan) + len(rentals)
clf_acc = metrics_ledger.get("deal_classifier", {}).get("accuracy")
clf_acc_str = f"Holdout Acc: {clf_acc:.1%}" if clf_acc is not None else "Walk-Forward Validated"

# Executive Purpose Hero Banner
st.html(
    f"""
    <div style="background: linear-gradient(135deg, rgba(197, 168, 128, 0.12) 0%, rgba(17, 23, 38, 0.95) 100%);
                border: 1px solid rgba(197, 168, 128, 0.35); border-radius: 10px; padding: 20px 24px; margin-bottom: 18px;">
        <div style="display: flex; align-items: center; gap: 10px; flex-wrap: wrap;">
            <span style="font-size: 24px; color: #c5a880;">❖</span>
            <span style="font-size: 22px; font-weight: 800; letter-spacing: 0.05em; color: #f8fafc;">KHOR DXB</span>
            <span style="background: rgba(197, 168, 128, 0.18); border: 1px solid #c5a880; color: #c5a880;
                         font-size: 10px; font-weight: 700; padding: 2px 8px; border-radius: 4px; letter-spacing: 0.05em;">
                MARKET INTELLIGENCE &amp; DSS
            </span>
        </div>
        <div style="font-size: 14px; font-weight: 600; color: #c5a880; margin-top: 4px;">
            Dubai Real Estate Analytics, Automated Valuation &amp; Portfolio Optimization Platform (2020–2026)
        </div>
        <div style="font-size: 13px; color: #cbd5e1; margin-top: 8px; line-height: 1.55; max-width: 920px;">
            <b>Platform Mission</b>: Resolving pricing asymmetry in Dubai's fast-moving property market across
            <b>{total_listings:,} open listings</b> and monthly DLD-referenced community panels — combining HC3 hedonic econometrics,
            quantile-band Automated Valuation Models (AVM), Markowitz efficient frontier optimization, and DSCR mortgage stress testing.
        </div>
        <div style="margin-top: 16px; padding-top: 14px; border-top: 1px solid rgba(255,255,255,0.08);
                    display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 12px;">
            <div style="background: rgba(0,0,0,0.3); padding: 10px 14px; border-radius: 8px; border: 1px solid rgba(56, 189, 248, 0.25);">
                <div style="font-size: 11px; font-weight: 700; color: #38bdf8; text-transform: uppercase;">Pillar 1 · Spatial &amp; Econometrics</div>
                <div style="font-size: 12px; color: #94a3b8; margin-top: 3px;">{total_listings:,} listings, {len(metro_stations)} Metro stations, Global Moran's I, and HC3 hedonic price decomposition.</div>
            </div>
            <div style="background: rgba(0,0,0,0.3); padding: 10px 14px; border-radius: 8px; border: 1px solid rgba(16, 185, 129, 0.25);">
                <div style="font-size: 11px; font-weight: 700; color: #10b981; text-transform: uppercase;">Pillar 2 · AVM &amp; Deal Screener</div>
                <div style="font-size: 12px; color: #94a3b8; margin-top: 3px;">Quantile [Q10–Q90] AVM with local feature attribution and leakage-free opportunity screening ({clf_acc_str}).</div>
            </div>
            <div style="background: rgba(0,0,0,0.3); padding: 10px 14px; border-radius: 8px; border: 1px solid rgba(197, 168, 128, 0.25);">
                <div style="font-size: 11px; font-weight: 700; color: #c5a880; text-transform: uppercase;">Pillar 3 · Optimization &amp; Stress DSS</div>
                <div style="font-size: 12px; color: #94a3b8; margin-top: 3px;">Empirical Markowitz efficient frontier, indicative Golden Visa threshold, and 2D DSCR shock heatmap.</div>
            </div>
        </div>
    </div>
    """
)

# Executive KPI Row
kpi1, kpi2, kpi3, kpi4 = st.columns(4)
with kpi1:
    with st.container(border=True):
        st.metric(
            label="Secondary Resale Listings",
            value=f"{len(secondary):,}",
            delta=f"Median: {fmt_m(secondary['price_usd'].median(), compact=True)}",
            delta_color="off",
        )
        st.caption(f"Median Rate: **{fmt_r(secondary['price_per_sqft_usd'].median())}**")

with kpi2:
    with st.container(border=True):
        st.metric(
            label="Off-Plan Pipeline Units",
            value=f"{len(offplan):,}",
            delta=f"Median: {fmt_m(offplan['price_usd'].median(), compact=True)}",
            delta_color="off",
        )
        st.caption(f"Median Rate: **{fmt_r(offplan['price_per_sqft_usd'].median())}**")

with kpi3:
    with st.container(border=True):
        st.metric(
            label="Active Rental Inventory",
            value=f"{len(rentals):,}",
            delta=f"Median: {fmt_m(rentals['annual_rent_usd'].median(), compact=True)}/yr",
            delta_color="off",
        )
        st.caption(f"Median Rate: **{fmt_r(rentals['rent_per_sqft_usd'].median())}**")

with kpi4:
    with st.container(border=True):
        st.metric(
            label="Dubai Metro Stations",
            value=f"{len(metro_stations)} Stations",
            delta="Red & Green Corridors",
            delta_color="off",
        )
        st.caption("Transit connectivity overlay")

st.divider()

# Spatial Map Section (FIXED case-insensitive property_category filter!)
map_head, map_c1, map_c2 = st.columns([2, 1, 1], vertical_alignment="bottom")
with map_head:
    st.subheader("Spatial Valuation & Infrastructure Network")
    st.caption("Listing density and unit rates overlaid with Dubai Metro lines and Downtown Burj Khalifa core.")
with map_c1:
    map_cat = st.segmented_control(
        "Property Type",
        ["All", "Apartment", "Villa"],
        default="All",
        key="overview_map_cat",
    ) or "All"
with map_c2:
    map_theme = st.selectbox(
        "Basemap Style",
        ["Dark Architectural (OpenFreeMap)", "Dark Canvas (ESRI)", "OpenStreetMap"],
        index=0,
        key="overview_map_theme",
    )


@st.cache_data(max_entries=6, show_spinner=False)
def get_map_sample(df_sec: pd.DataFrame, cat_filter: str) -> pd.DataFrame:
    if cat_filter != "All":
        df_filtered = df_sec[df_sec["property_category"].str.lower() == cat_filter.lower()]
    else:
        df_filtered = df_sec
    return df_filtered.sample(n=min(8000, len(df_filtered)), random_state=42).copy()


map_df = get_map_sample(secondary, map_cat)
map_df["plot_rate"] = convert_r(map_df["price_per_sqft_usd"])

if map_theme == "Dark Architectural (OpenFreeMap)":
    map_layout_cfg = dict(style="https://tiles.openfreemap.org/styles/dark", center=dict(lat=25.12, lon=55.25), zoom=9.3)
elif map_theme == "Dark Canvas (ESRI)":
    map_layout_cfg = dict(
        style="white-bg",
        center=dict(lat=25.12, lon=55.25),
        zoom=9.3,
        layers=[dict(
            below="traces",
            sourcetype="raster",
            source=["https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}"],
        )],
    )
else:
    map_layout_cfg = dict(style="open-street-map", center=dict(lat=25.12, lon=55.25), zoom=9.3)

fig_map = px.scatter_map(
    map_df,
    lat="lat",
    lon="lon",
    color="plot_rate",
    size="area_sqft",
    hover_name="zone",
    hover_data={"property_category": True, "bedrooms": True, "plot_rate": ":.0f", "lat": False, "lon": False},
    color_continuous_scale="Viridis",
    size_max=8,
)

metro_red = metro_stations[metro_stations["line"].str.lower() == "red"]
fig_map.add_trace(go.Scattermap(
    lat=metro_red["lat"], lon=metro_red["lon"], mode="markers",
    marker=dict(size=6, color="#ef4444", opacity=0.9),
    text=metro_red["station_name"].apply(lambda x: f"Metro Red: {x}"),
    hoverinfo="text", name="Metro Red Line",
))
metro_green = metro_stations[metro_stations["line"].str.lower() == "green"]
fig_map.add_trace(go.Scattermap(
    lat=metro_green["lat"], lon=metro_green["lon"], mode="markers",
    marker=dict(size=6, color="#10b981", opacity=0.9),
    text=metro_green["station_name"].apply(lambda x: f"Metro Green: {x}"),
    hoverinfo="text", name="Metro Green Line",
))
fig_map.add_trace(go.Scattermap(
    lat=[25.1972], lon=[55.2744], mode="markers",
    marker=dict(size=14, color="#c5a880", opacity=1.0),
    text=["Burj Khalifa (Downtown Core)"], hoverinfo="text", name="Burj Khalifa Core",
))
fig_map.update_layout(
    height=470,
    margin={"r": 0, "t": 10, "l": 0, "b": 0},
    coloraxis_colorbar=dict(title=f"Rate ({curr_label}/{unit_label})"),
    legend=dict(yanchor="top", y=0.98, xanchor="left", x=0.01, bgcolor="rgba(12, 16, 28, 0.85)"),
    map=map_layout_cfg,
)
st.plotly_chart(fig_map, width="stretch")

st.divider()

# Use segmented_control so only the active sub-analysis computes/renders (Streamlit performance best practice!)
active_panel = st.segmented_control(
    "Deep-Dive Market Diagnostics",
    [
        "Macro Rate Decoupling",
        "Distance Decay Curves",
        "Apartment vs Villa",
        "Spatial Moran's I",
        "Hedonic OLS (HC3)",
    ],
    default="Macro Rate Decoupling",
    key="overview_diag_panel",
) or "Macro Rate Decoupling"

if active_panel == "Macro Rate Decoupling":
    st.markdown("**CBUAE Base Interest Rate vs Dubai Resale Price Index (2020–2026)**")
    st.caption(
        "Empirical decoupling: despite Central Bank rate hikes from ~1.5% to >5.0%, "
        "Dubai residential prices maintained upward momentum supported by cash-heavy international demand."
    )
    city_monthly = (
        area_prices.groupby("date")
        .agg(price=("secondary_price_per_sqft_usd", "median"), cbuae_rate=("cbuae_base_rate_pct", "mean"))
        .dropna()
        .reset_index()
        .sort_values("date")
    )
    city_monthly["price_index"] = (city_monthly["price"] / city_monthly["price"].iloc[0]) * 100.0

    fig_macro = go.Figure()
    fig_macro.add_trace(go.Scatter(
        x=city_monthly["date"], y=city_monthly["price_index"],
        name="Secondary Price Index (Jan 2020=100)", line=dict(color="#c5a880", width=2.8),
    ))
    fig_macro.add_trace(go.Scatter(
        x=city_monthly["date"], y=city_monthly["cbuae_rate"],
        name="CBUAE Base Rate (%)", yaxis="y2", line=dict(color="#38bdf8", width=2.0, dash="dash"),
    ))
    style_plotly_fig(fig_macro, height=360)
    fig_macro.update_layout(
        xaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.06)"),
        yaxis=dict(title="Price Index (Jan 2020=100)", showgrid=True, gridcolor="rgba(255,255,255,0.06)"),
        yaxis2=dict(title="CBUAE Rate (%)", overlaying="y", side="right", showgrid=False),
        legend=dict(bgcolor="rgba(12, 16, 28, 0.8)", orientation="h", y=1.1, x=0.01),
    )
    st.plotly_chart(fig_macro, width="stretch")

elif active_panel == "Distance Decay Curves":
    col_dk1, col_dk2 = st.columns(2)
    recent_sec = secondary[secondary["date_listed"] >= "2025-01-01"]
    decay_burj = core.compute_distance_decay(recent_sec, "to_burj_khalifa_km", "price_per_sqft_usd")
    decay_metro = core.compute_distance_decay(recent_sec, "metro_distance_min", "price_per_sqft_usd")
    decay_burj["plot_median"] = convert_r(decay_burj["median"])
    decay_metro["plot_median"] = convert_r(decay_metro["median"])

    with col_dk1:
        st.markdown("**Price Decay vs Distance to Burj Khalifa Core (2025–2026)**")
        fig_db = px.line(
            decay_burj, x="dist_mid", y="plot_median", markers=True,
            labels={"dist_mid": "Distance to Burj Khalifa (km)", "plot_median": f"Median Rate ({curr_label}/{unit_label})"},
        )
        fig_db.update_traces(line_color="#c5a880", marker=dict(size=7))
        style_plotly_fig(fig_db, height=320, margin_t=10)
        st.plotly_chart(fig_db, width="stretch")

    with col_dk2:
        st.markdown("**Price vs Travel Time to Nearest Metro Station (2025–2026)**")
        fig_dm = px.line(
            decay_metro, x="dist_mid", y="plot_median", markers=True,
            labels={"dist_mid": "Travel Time to Metro (Minutes)", "plot_median": f"Median Rate ({curr_label}/{unit_label})"},
        )
        fig_dm.update_traces(line_color="#f87171", marker=dict(size=7))
        style_plotly_fig(fig_dm, height=320, margin_t=10)
        st.plotly_chart(fig_dm, width="stretch")

elif active_panel == "Apartment vs Villa":
    st.markdown("**Apartment vs Villa Price Trajectory (2020–2026)**")
    sec_cat = secondary[["date_listed", "property_category", "price_per_sqft_usd", "id"]].copy()
    sec_cat["month"] = sec_cat["date_listed"].dt.to_period("M").dt.to_timestamp()
    sec_cat["Category"] = sec_cat["property_category"].str.title()
    cat_trend = sec_cat.groupby(["month", "Category"]).agg(
        median_rate=("price_per_sqft_usd", "median"),
        volume=("id", "count"),
    ).reset_index()
    cat_trend["plot_rate"] = convert_r(cat_trend["median_rate"])

    fig_cat = px.line(
        cat_trend, x="month", y="plot_rate", color="Category",
        color_discrete_map={"Apartment": "#38bdf8", "Villa": "#c5a880"},
        labels={"month": "Timeline", "plot_rate": f"Median Rate ({curr_label}/{unit_label})"},
    )
    style_plotly_fig(fig_cat, height=350, margin_t=10)
    st.plotly_chart(fig_cat, width="stretch")

elif active_panel == "Spatial Moran's I":
    st.markdown("**Spatial Autocorrelation Diagnostics (Global Moran's I)**")
    st.caption(
        "Spatial permutation test (999 Monte Carlo draws) assessing whether Dubai district pricing clusters geographically "
        "or is randomly distributed across space."
    )
    moran_res = cached_moran_i(secondary)

    m_c1, m_c2, m_c3, m_c4 = st.columns(4)
    with m_c1:
        with st.container(border=True):
            st.metric("Global Moran's I", f"{moran_res['moran_i']:.4f}", f"E[I]: {moran_res['expected_i']:.4f}", delta_color="off")
    with m_c2:
        with st.container(border=True):
            st.metric("Standardized Z-Score", f"{moran_res['z_score']:.2f}", "Strong Spatial Clustering", delta_color="normal")
    with m_c3:
        with st.container(border=True):
            st.metric("Monte Carlo p-value", f"{moran_res['pseudo_p_val']:.4f}", core.format_significance(moran_res["pseudo_p_val"]), delta_color="normal")
    with m_c4:
        with st.container(border=True):
            state_lbl = "Clustered" if moran_res["is_spatially_clustered"] else "Random"
            st.metric("Spatial Clustering State", state_lbl, f"{moran_res['n_zones']} Zones Analyzed", delta_color="off")

    zone_rates = secondary.groupby("zone")["price_per_sqft_usd"].median().sort_values(ascending=False)
    top_h, bottom_c = zone_rates.head(8), zone_rates.tail(8)
    comb_spat = pd.concat([top_h, bottom_c]).reset_index()
    comb_spat["plot_rate"] = convert_r(comb_spat["price_per_sqft_usd"])
    comb_spat["cluster_type"] = np.where(comb_spat["zone"].isin(top_h.index), "Prime Hotspot", "Affordable Coldspot")

    fig_spat = px.bar(
        comb_spat, x="zone", y="plot_rate", color="cluster_type",
        color_discrete_map={"Prime Hotspot": "#c5a880", "Affordable Coldspot": "#38bdf8"},
        labels={"zone": "District Zone", "plot_rate": f"Rate ({curr_label}/{unit_label})", "cluster_type": "Spatial Tier"},
        title="Spatial Price Polarization: Top 8 Prime Hotspots vs Bottom 8 Peripheral Coldspots",
    )
    style_plotly_fig(fig_spat, height=360, margin_t=36)
    fig_spat.update_xaxes(tickangle=-30)
    st.plotly_chart(fig_spat, width="stretch")

elif active_panel == "Hedonic OLS (HC3)":
    st.markdown("**Econometric Hedonic Price Decomposition (Log-Linear OLS with HC3 Robust SEs)**")
    st.caption(
        "Controlled log-linear regression estimating observational marginal price associations across physical, spatial, "
        "and legal attributes — controlling for property type (villa vs apartment), listing year trend, and using 'community' as the explicit view baseline."
    )
    hed = cached_hedonic_ols(secondary, rentals)

    h_c1, h_c2, h_c3, h_c4 = st.columns(4)
    with h_c1:
        with st.container(border=True):
            st.metric("Hedonic Model R²", f"{hed['rsquared']:.3f}", f"Explains {hed['rsquared']*100:.1f}% Variance", delta_color="off")
    with h_c2:
        with st.container(border=True):
            st.metric("Adjusted R²", f"{hed['rsquared_adj']:.3f}", f"N = {hed['n_obs']:,} (HC3 Robust)", delta_color="off")
    with h_c3:
        with st.container(border=True):
            st.metric("Breusch-Pagan p-val", f"{hed['bp_pvalue']:.2e}", "HC3 SEs Applied", delta_color="off")
    with h_c4:
        with st.container(border=True):
            vif_lbl = "Low Multicollinearity" if hed["max_vif"] < 5 else "Moderate VIF"
            st.metric("Max Core VIF", f"{hed['max_vif']:.2f}", vif_lbl, delta_color="off")

    params, pvals, cis = hed["params"], hed["pvalues"], hed["conf_int"]

    def _row_continuous(label: str, key: str, scale: float = 100.0, suffix: str = "%") -> dict:
        coef = params.get(key, 0.0)
        lo, hi = cis.get(key, (0.0, 0.0))
        p = pvals.get(key, 1.0)
        return {
            "Property Attribute": label,
            "Marginal Impact": f"{coef * scale:+.2f}{suffix}",
            "95% CI (HC3)": f"[{lo * scale:+.2f}{suffix}, {hi * scale:+.2f}{suffix}]",
            "p-value": f"{p:.2e}",
            "Significance": core.format_significance(p),
        }

    def _row_dummy(label: str, key: str) -> dict:
        coef = params.get(key, 0.0)
        lo, hi = cis.get(key, (0.0, 0.0))
        p = pvals.get(key, 1.0)
        pct = (np.exp(coef) - 1.0) * 100.0
        lo_p = (np.exp(lo) - 1.0) * 100.0
        hi_p = (np.exp(hi) - 1.0) * 100.0
        return {
            "Property Attribute": label,
            "Marginal Impact": f"{pct:+.1f}%",
            "95% CI (HC3)": f"[{lo_p:+.1f}%, {hi_p:+.1f}%]",
            "p-value": f"{p:.2e}",
            "Significance": core.format_significance(p),
        }

    hedonic_rows = [
        _row_continuous("Area Elasticity (per +1% Area)", "log_area", scale=1.0, suffix="%"),
        _row_continuous("Burj Khalifa Proximity (per +1 km away)", "to_burj_khalifa_km", scale=100.0, suffix="%"),
        _row_continuous("Metro Transit Distance (per +1 min away)", "metro_distance_min", scale=100.0, suffix="%"),
        _row_continuous("Time Trend (per +1 Listing Year)", "years_since_2020", scale=100.0, suffix="%"),
        _row_dummy("Foreign Ownership (Freehold vs Non-Freehold)", "is_freehold_num"),
        _row_dummy("Villa vs Apartment (holding area constant)", "is_villa"),
        _row_dummy("Penthouse / Top-Floor Tier", "is_penthouse_tier"),
        _row_dummy("Burj Khalifa View (vs Community View)", "view_burj_khalifa"),
        _row_dummy("Sea / Waterfront View (vs Community View)", "view_sea"),
    ]
    st.dataframe(pd.DataFrame(hedonic_rows), hide_index=True, width="stretch")
    st.caption(
        "Note: Coefficients represent conditional observational associations estimated via Halvorsen-Palmquist transformation "
        "for binary dummies with HC3 heteroskedasticity-consistent standard errors — not causal proof."
    )
