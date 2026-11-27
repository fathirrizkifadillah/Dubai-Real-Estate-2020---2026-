"""Page 0 (Default Home): KHOR GLOBAL — 5-City Real Estate Market Arena (DXB · SGP · LON · NYC · JKT)."""

from __future__ import annotations
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import analytics_core as core
from utils.ui_helpers import (
    convert_m,
    fmt_m,
    fmt_r,
    get_display_prefs,
    load_fx_rates,
    load_global_canonical,
    load_global_monthly_index,
    load_sg_rental_yields,
    style_plotly_fig,
)

gdf = load_global_canonical()
monthly_idx = load_global_monthly_index()
sg_yields = load_sg_rental_yields()
fx_meta = load_fx_rates()
prefs = get_display_prefs()
curr_label, unit_label = prefs["curr_label"], prefs["unit_label"]

sg_median_gross = float(sg_yields["gross_yield_pct"].median()) if not sg_yields.empty else 6.0

# Hero Banner
st.html(
    f"""
    <div style="background: linear-gradient(135deg, rgba(197, 168, 128, 0.14) 0%, rgba(17, 23, 38, 0.96) 100%);
                border: 1px solid rgba(197, 168, 128, 0.35); border-radius: 10px; padding: 20px 24px; margin-bottom: 18px;">
        <div style="display: flex; align-items: center; gap: 10px; flex-wrap: wrap;">
            <span style="font-size: 24px; color: #c5a880;">❖</span>
            <span style="font-size: 22px; font-weight: 800; letter-spacing: 0.05em; color: #f8fafc;">KHOR GLOBAL</span>
            <span style="background: rgba(197, 168, 128, 0.18); border: 1px solid #c5a880; color: #c5a880;
                         font-size: 10px; font-weight: 700; padding: 2px 8px; border-radius: 4px; letter-spacing: 0.05em;">
                5-CITY CROSS-BORDER REAL ESTATE INTELLIGENCE
            </span>
        </div>
        <div style="font-size: 14px; font-weight: 600; color: #c5a880; margin-top: 4px;">
            Dubai (DXB) · Singapore (SGP) · London (LON) · New York City (NYC) · Jakarta (JKT)
        </div>
        <div style="font-size: 13px; color: #cbd5e1; margin-top: 8px; line-height: 1.55; max-width: 960px;">
            Harmonizing <b>{len(gdf):,} unified property records</b> across live government registries
            (<b>Singapore data.gov.sg</b>, <b>NYC Open Data</b>, <b>UK HM Land Registry</b>) and open-market hubs
            (<b>Dubai</b>, <b>Jakarta</b>) with live ECB FX rates ({fx_meta.get('as_of', 'live')}).
            Compare cross-border tax friction, post-tax net yields, quantile AVM valuations, and international Markowitz frontiers in one unified platform.
        </div>
    </div>
    """
)

# 5-City Executive KPI Strip
city_order = ["DXB", "SGP", "LON", "NYC", "JKT"]
cols_5 = st.columns(5)
for col_ui, code in zip(cols_5, city_order):
    sub = gdf[gdf["city_code"] == code]
    if sub.empty:
        continue
    med_usd = float(sub["price_usd"].median())
    med_psf = float(sub["price_per_sqft_usd"].median()) if sub["price_per_sqft_usd"].notna().any() else None
    src_short = "Gov Deed" if "Official" in str(sub["source_type"].iloc[0]) else "Open Listings"
    with col_ui:
        with st.container(border=True):
            st.metric(
                label=f"{sub['city'].iloc[0]} ({code})",
                value=fmt_m(med_usd, compact=True),
                delta=f"{len(sub):,} rows · {src_short}",
                delta_color="off",
            )
            psf_txt = f"Median: **{fmt_r(med_psf)}**" if med_psf is not None else "Area N/A (UK PPD)"
            st.caption(psf_txt)

st.divider()

# ==============================================================================
# SECTION 1: CROSS-BORDER TAX & NET YIELD ARBITRAGE ENGINE
# ==============================================================================
st.subheader("Cross-Border Tax Friction & Net Yield Arbitrage Simulator")
st.caption(
    "Deploy identical capital across all 5 cities to quantify upfront acquisition taxes (DLD 4% vs Singapore 60% Foreigner ABSD "
    "vs UK SDLT vs NYC Transfer/Mansion vs Indonesia 5% BPHTB), rental income taxes, and tax-recovery break-even horizon."
)

ac1, ac2, ac3 = st.columns([1.4, 1.4, 1.0])
with ac1:
    arb_cap_input = st.number_input(
        f"Deployable Capital ({curr_label})",
        min_value=float(convert_m(50_000.0)),
        max_value=float(convert_m(50_000_000.0)),
        value=float(convert_m(500_000.0)),
        step=float(convert_m(50_000.0)),
        key="arb_capital",
    )
    arb_cap_usd = arb_cap_input / prefs["fx_mult"]
with ac2:
    residency = st.segmented_control(
        "Buyer Tax Residency Profile",
        ["Foreign Investor", "Local Resident / Citizen"],
        default="Foreign Investor",
        key="arb_residency",
        width="stretch",
    ) or "Foreign Investor"
with ac3:
    arb_horizon = st.slider("Hold Horizon (Years)", min_value=3, max_value=15, value=5, step=1, key="arb_hold")

arb_df = core.simulate_cross_border_arbitrage(
    total_capital_usd=arb_cap_usd,
    buyer_residency=residency,
    hold_years=arb_horizon,
    empirical_yields={"SGP": sg_median_gross},
)

ch1, ch2 = st.columns(2)
with ch1:
    fig_tax = go.Figure()
    fig_tax.add_trace(go.Bar(
        x=arb_df["City"], y=arb_df["Upfront Tax Friction (%)"],
        name="Upfront Entry Tax (%)", marker_color="#ef4444", text=arb_df["Upfront Tax Friction (%)"].map(lambda x: f"{x:.1f}%"),
        textposition="outside",
    ))
    fig_tax.add_trace(go.Bar(
        x=arb_df["City"], y=arb_df["Post-Tax Net Yield (%)"],
        name="Post-Tax Net Yield (%/yr)", marker_color="#10b981", text=arb_df["Post-Tax Net Yield (%)"].map(lambda x: f"{x:.2f}%"),
        textposition="outside",
    ))
    style_plotly_fig(fig_tax, height=360, title=f"Upfront Entry Tax vs Post-Tax Net Yield ({residency})", margin_t=38)
    fig_tax.update_layout(barmode="group", yaxis_title="Percentage (%)", legend=dict(orientation="h", y=1.12, x=0.01))
    st.plotly_chart(fig_tax, width="stretch")

with ch2:
    wealth_col = f"{arb_horizon}yr Total Net Wealth (USD)"
    arb_df["disp_wealth"] = convert_m(arb_df[wealth_col].values)
    fig_w = px.bar(
        arb_df, x="City", y="disp_wealth", color="Net CAGR (%/yr)",
        color_continuous_scale="Tealgrn",
        text=arb_df["Net CAGR (%/yr)"].map(lambda x: f"{x:.1f}% CAGR"),
        labels={"disp_wealth": f"{arb_horizon}-Year Net Wealth ({curr_label})"},
        title=f"Projected {arb_horizon}-Year Net Terminal Wealth ({curr_label})",
    )
    fig_w.update_traces(textposition="outside")
    style_plotly_fig(fig_w, height=360, margin_t=38)
    fig_w.update_layout(coloraxis_showscale=False)
    st.plotly_chart(fig_w, width="stretch")

disp_arb = arb_df[[
    "City", "Upfront Tax Friction (%)", "Gross Yield (%)", "Post-Tax Net Yield (%)",
    "Tax Friction Breakeven (Yrs)", f"{arb_horizon}yr Net ROI (%)", "Net CAGR (%/yr)",
    "Typical Mortgage Rate (%)", "Regulatory Notes",
]].copy()
st.dataframe(disp_arb, hide_index=True, width="stretch")
st.caption(
    "Methodology Notice: Tax rates represent indicative statutory baseline schedules (Foreign vs Local). "
    "Singapore gross yield is dynamically anchored to empirical HDB median resale vs rental yields from `data.gov.sg`."
)

st.divider()

# ==============================================================================
# SECTION 2: INTERACTIVE 5-CITY SPATIAL MAP & GLOBAL INDEX / SINGAPORE LIVE YIELDS
# ==============================================================================
sub_panel = st.segmented_control(
    "Global Market Explorer",
    ["5-City Spatial Map", "Global Price Momentum Index", "Singapore Live HDB Yields (data.gov.sg)"],
    default="5-City Spatial Map",
    key="global_explorer_panel",
) or "5-City Spatial Map"

CITY_VIEWPORTS = {
    "All 5 Cities (World View)": (dict(lat=25.0, lon=35.0), 1.3),
    "Dubai": (dict(lat=25.12, lon=55.25), 9.5),
    "Singapore": (dict(lat=1.3521, lon=103.8198), 10.6),
    "London": (dict(lat=51.5074, lon=-0.1278), 9.5),
    "New York City": (dict(lat=40.7128, lon=-73.95), 9.7),
    "Jakarta (Jabodetabek)": (dict(lat=-6.25, lon=106.82), 9.5),
}

if sub_panel == "5-City Spatial Map":
    mc1, mc2 = st.columns([1.5, 1.5])
    with mc1:
        focus_city = st.selectbox("Focus Hub Viewport", list(CITY_VIEWPORTS.keys()), index=0, key="global_map_city")
    with mc2:
        map_style = st.selectbox(
            "Basemap Style",
            ["Dark Architectural (OpenFreeMap)", "Dark Canvas (ESRI)", "OpenStreetMap"],
            index=0, key="global_map_style",
        )

    map_sub = gdf if focus_city == "All 5 Cities (World View)" else gdf[gdf["city"] == focus_city]
    map_sub = map_sub.dropna(subset=["lat", "lon", "price_usd"])
    map_sub = map_sub.sample(n=min(6000, len(map_sub)), random_state=42).copy()
    map_sub["plot_price"] = convert_m(map_sub["price_usd"])
    map_sub["log_price"] = np.log10(map_sub["price_usd"].clip(lower=10_000))

    center_cfg, zoom_val = CITY_VIEWPORTS[focus_city]
    if map_style == "Dark Architectural (OpenFreeMap)":
        mlayout = dict(style="https://tiles.openfreemap.org/styles/dark", center=center_cfg, zoom=zoom_val)
    elif map_style == "Dark Canvas (ESRI)":
        mlayout = dict(
            style="white-bg", center=center_cfg, zoom=zoom_val,
            layers=[dict(below="traces", sourcetype="raster", source=["https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}"])],
        )
    else:
        mlayout = dict(style="open-street-map", center=center_cfg, zoom=zoom_val)

    fig_gmap = px.scatter_map(
        map_sub, lat="lat", lon="lon",
        color="city" if focus_city == "All 5 Cities (World View)" else "log_price",
        hover_name="district",
        hover_data={"city": True, "property_type": True, "tenure": True, "price_usd": ":$,.0f", "lat": False, "lon": False, "log_price": False},
        color_discrete_sequence=["#c5a880", "#10b981", "#38bdf8", "#f87171", "#a78bfa"],
        color_continuous_scale="Viridis",
    )
    fig_gmap.update_traces(marker=dict(size=7, opacity=0.8))
    fig_gmap.update_layout(height=470, margin=dict(l=0, r=0, t=8, b=0), map=mlayout)
    st.plotly_chart(fig_gmap, width="stretch")

elif sub_panel == "Global Price Momentum Index":
    st.markdown("**Normalized USD Price Index Across Global Real Estate Hubs (Base = 100 at First Observed Month)**")
    st.caption(
        "Compares USD-denominated monthly median valuation trajectories across Dubai, Singapore, London, and NYC "
        "(Jakarta is a cross-sectional snapshot and therefore excluded from the time-series panel)."
    )
    if not monthly_idx.empty:
        idx_df = monthly_idx[monthly_idx["date"] >= "2021-01-01"].copy().sort_values(["city", "date"])
        idx_df["index_100"] = idx_df.groupby("city")["median_metric_usd"].transform(lambda s: (s / s.iloc[0]) * 100.0)
        fig_idx = px.line(
            idx_df, x="date", y="index_100", color="city", markers=False,
            color_discrete_map={"Dubai": "#c5a880", "Singapore": "#10b981", "London": "#38bdf8", "New York City": "#f87171"},
            labels={"date": "Timeline", "index_100": "Indexed USD Price (Base = 100)", "city": "Global Hub"},
        )
        style_plotly_fig(fig_idx, height=380, margin_t=15)
        st.plotly_chart(fig_idx, width="stretch")
    else:
        st.info("Global monthly index not yet built. Run `python -m data_connectors.global_etl`.")

elif sub_panel == "Singapore Live HDB Yields (data.gov.sg)":
    st.markdown("**Official Singapore HDB Gross Rental Yields by Town (Live `data.gov.sg` Resale vs Rental APIs)**")
    st.caption("Computed directly by joining 15,000 official HDB resale deeds with 10,000 official HDB rental approvals.")
    if not sg_yields.empty:
        sg_sorted = sg_yields.sort_values("gross_yield_pct", ascending=False).head(15)
        fig_sg = px.bar(
            sg_sorted, y="district", x="gross_yield_pct", orientation="h",
            color="gross_yield_pct", color_continuous_scale="Tealgrn",
            hover_data={"median_price_sgd": ":,.0f", "median_monthly_rent_sgd": ":,.0f", "n_sales": True, "n_rentals": True},
            labels={"district": "Singapore HDB Town", "gross_yield_pct": "Empirical Gross Yield (%)"},
        )
        style_plotly_fig(fig_sg, height=430, margin_t=12)
        fig_sg.update_layout(yaxis=dict(categoryorder="total ascending"), coloraxis_showscale=False)
        st.plotly_chart(fig_sg, width="stretch")
    else:
        st.info("Singapore yield summary not found. Run `python -m data_connectors.global_etl`.")
