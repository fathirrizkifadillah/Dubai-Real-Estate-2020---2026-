"""Page 2: District Rental Yields, Freehold Statistical Parity, Seasonality & K-Means Clusters."""

from __future__ import annotations
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import analytics_core as core
from utils.ui_helpers import (
    convert_r,
    fmt_r,
    get_display_prefs,
    load_market_data,
    load_metrics_ledger,
    load_zone_clusters,
    style_plotly_fig,
)

area_prices, metro_stations, offplan, rentals, secondary = load_market_data()
metrics_ledger = load_metrics_ledger()
prefs = get_display_prefs()
curr_label, unit_label = prefs["curr_label"], prefs["unit_label"]

st.markdown(
    "Assess gross cash-flow yields vs net yield proxies (accounting for operational service charges and vacancy), "
    "off-plan launch premiums, seasonal leasing swings, and K-Means investor district archetypes."
)
st.divider()

col1, col2 = st.columns(2)
with col1:
    st.subheader("Top High-Yield Rental Zones (2025–2026)")
    st.caption("Gross yield proxy vs simulated net yield (deducting $4/sqft service charge and 5% vacancy allowance).")

    df_a = area_prices.copy()
    df_a["gross_yield_pct"] = (df_a["rental_price_per_sqft_annual_usd"] / df_a["secondary_price_per_sqft_usd"]) * 100.0
    df_a["net_yield_pct"] = np.maximum(
        0,
        ((df_a["rental_price_per_sqft_annual_usd"] * 0.95 - 4.0) / df_a["secondary_price_per_sqft_usd"]) * 100.0,
    )
    recent_a = df_a[df_a["date"] >= "2025-01-01"]
    yield_summary = (
        recent_a.groupby("zone")
        .agg(Gross=("gross_yield_pct", "mean"), Net=("net_yield_pct", "mean"))
        .dropna()
        .sort_values("Gross", ascending=False)
        .head(12)
        .reset_index()
    )

    fig_y = go.Figure()
    fig_y.add_trace(go.Bar(y=yield_summary["zone"], x=yield_summary["Gross"], name="Gross Yield (%)", orientation="h", marker_color="#c5a880"))
    fig_y.add_trace(go.Bar(y=yield_summary["zone"], x=yield_summary["Net"], name="Estimated Net Yield (%)", orientation="h", marker_color="#38bdf8"))
    style_plotly_fig(fig_y, height=400, margin_t=10)
    fig_y.update_layout(
        barmode="group",
        xaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.06)", title="Yield (%)"),
        yaxis=dict(categoryorder="total ascending"),
        legend=dict(bgcolor="rgba(12, 16, 28, 0.8)"),
    )
    st.plotly_chart(fig_y, width="stretch")

with col2:
    st.subheader("Off-Plan Launch Premium vs Ready Resale")
    st.caption("Percentage price per unit area gap between off-plan launches and ready resale stock in the same district.")

    df_a["gap_pct"] = (
        (df_a["offplan_price_per_sqft_usd"] - df_a["secondary_price_per_sqft_usd"])
        / df_a["secondary_price_per_sqft_usd"]
    ) * 100.0
    gap_zone = (
        df_a[df_a["date"] >= "2025-01-01"]
        .groupby("zone")["gap_pct"]
        .mean()
        .dropna()
        .sort_values(ascending=False)
        .reset_index()
    )
    top_bottom = pd.concat([gap_zone.head(6), gap_zone.tail(6)]).sort_values("gap_pct", ascending=False)

    fig_g = px.bar(
        top_bottom, x="gap_pct", y="zone", orientation="h",
        color="gap_pct", color_continuous_scale="curl",
        labels={"gap_pct": "Off-Plan Premium (%)", "zone": "Zone"},
    )
    style_plotly_fig(fig_g, height=400, margin_t=10)
    fig_g.update_layout(yaxis=dict(categoryorder="total ascending"), coloraxis_showscale=False)
    st.plotly_chart(fig_g, width="stretch")

st.divider()

sub_view = st.segmented_control(
    "Analytical Deep Dive",
    ["Freehold Hypothesis Test", "Rental Seasonality", "Investor Clusters (K-Means & PCA)"],
    default="Freehold Hypothesis Test",
    key="yields_sub_view",
) or "Freehold Hypothesis Test"

if sub_view == "Freehold Hypothesis Test":
    st.markdown("**Freehold vs Non-Freehold Community Pricing Analysis**")
    st.caption("Cross-sectional community-median testing to avoid repeated-measures panel autocorrelation bias.")

    fh_stats = core.compute_community_freehold_test(area_prices)
    f1, f2, f3, f4 = st.columns(4)
    with f1:
        with st.container(border=True):
            st.metric("Freehold Median", fmt_r(fh_stats["fh_median"]), f"N = {fh_stats['n_freehold']} communities", delta_color="off")
    with f2:
        with st.container(border=True):
            st.metric("Non-Freehold Median", fmt_r(fh_stats["nfh_median"]), f"N = {fh_stats['n_non_freehold']} communities", delta_color="off")
    with f3:
        with st.container(border=True):
            st.metric("Welch's t-test", f"t = {fh_stats['welch_t_stat']:.2f}", core.format_significance(fh_stats["welch_p_val"]), delta_color="normal")
    with f4:
        with st.container(border=True):
            st.metric("Mann-Whitney U p-val", f"{fh_stats['mann_whitney_p_val']:.2e}", core.format_significance(fh_stats["mann_whitney_p_val"]), delta_color="normal")

    st.info(
        f"Freehold communities exhibit a statistically significant price differential (Welch p = {fh_stats['welch_p_val']:.3e}). "
        "However, this observational difference is confounded by master-planned amenities, newer build vintages, "
        "and prime coastal/downtown proximity rather than foreign legal title alone.",
        title="Econometric Context",
    )

elif sub_view == "Rental Seasonality":
    st.markdown("**Rental Contract Seasonality: Short-Term vs Yearly Leases**")
    st.caption("Empirical monthly median rate comparison capturing winter tourism markups vs summer softening.")

    comp_rent, rent_stats = core.compute_rental_contract_seasonality(rentals)
    comp_rent["short_rate_plot"] = convert_r(comp_rent["short_term_rate"])
    comp_rent["yearly_rate_plot"] = convert_r(comp_rent["yearly_rate"])

    rs1, rs2, rs3 = st.columns(3)
    with rs1:
        with st.container(border=True):
            st.metric("Average Overall Premium", f"{rent_stats['mean_premium_pct']:+.1f}%", "Full observation period", delta_color="off")
    with rs2:
        with st.container(border=True):
            st.metric("Peak Winter Markup", f"{rent_stats['max_premium_pct']:+.1f}%", "High tourism season", delta_color="normal")
    with rs3:
        with st.container(border=True):
            st.metric("Lowest Monthly Spread", f"{rent_stats['min_premium_pct']:+.1f}%", "Summer trough", delta_color="inverse")

    fig_rs = go.Figure()
    fig_rs.add_trace(go.Scatter(x=comp_rent["month_dt"], y=comp_rent["short_rate_plot"], name="Short-Term Median", line=dict(color="#38bdf8", width=2.5)))
    fig_rs.add_trace(go.Scatter(x=comp_rent["month_dt"], y=comp_rent["yearly_rate_plot"], name="Yearly Lease Median", line=dict(color="#c5a880", width=2.5)))
    style_plotly_fig(fig_rs, height=330, margin_t=10)
    fig_rs.update_layout(
        yaxis=dict(title=f"Rate ({curr_label}/{unit_label})", showgrid=True, gridcolor="rgba(255,255,255,0.06)"),
        legend=dict(bgcolor="rgba(12, 16, 28, 0.8)", orientation="h", y=1.1),
    )
    st.plotly_chart(fig_rs, width="stretch")

elif sub_view == "Investor Clusters (K-Means & PCA)":
    clusters_df = load_zone_clusters()
    clust_m = metrics_ledger.get("clustering", {})
    if clust_m:
        cm1, cm2, cm3 = st.columns(3)
        with cm1:
            with st.container(border=True):
                st.metric("Districts Clustered", f"{clust_m.get('n_zones', 0)} Zones", f"K-Means (k={clust_m.get('k', 4)})", delta_color="off")
        with cm2:
            with st.container(border=True):
                st.metric("Silhouette Score", f"{clust_m.get('silhouette_score', 0):.3f}", "Cluster Cohesion", delta_color="off")
        with cm3:
            with st.container(border=True):
                st.metric("Davies-Bouldin Index", f"{clust_m.get('davies_bouldin_index', 0):.3f}", "Lower = Better Separation", delta_color="off")

    if clusters_df is not None:
        clusters_df = clusters_df.copy()
        clusters_df["plot_price_sqft"] = convert_r(clusters_df["median_price_sqft"])
        fig_clust = px.scatter(
            clusters_df, x="pca1", y="pca2", color="cluster_label", hover_name="zone",
            hover_data={"plot_price_sqft": ":.0f", "gross_yield_pct": ":.1f", "annual_volume": ":.0f", "pca1": False, "pca2": False},
            color_discrete_sequence=["#c5a880", "#38bdf8", "#34d399", "#f87171"],
            labels={"pca1": "PCA 1 (Capital Value & Centrality)", "pca2": "PCA 2 (Rental Yield & Foreign Access)"},
        )
        fig_clust.update_traces(marker=dict(size=12, line=dict(width=1, color="#f8fafc")))
        style_plotly_fig(fig_clust, height=390, margin_t=10)
        fig_clust.update_layout(legend=dict(title="Investor Archetype", bgcolor="rgba(12, 16, 28, 0.8)"))
        st.plotly_chart(fig_clust, width="stretch")
    else:
        st.warning("District clusters file (`models/zone_clusters.csv`) not found. Run `python train_models.py`.")
