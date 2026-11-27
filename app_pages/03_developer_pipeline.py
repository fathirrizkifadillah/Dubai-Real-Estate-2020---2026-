"""Page 3: Developer Brand Equity (Live HC3 OLS) & Off-Plan Supply Pipeline."""

from __future__ import annotations
import pandas as pd
import plotly.express as px
import streamlit as st

import analytics_core as core
from utils.ui_helpers import (
    cached_developer_ols,
    convert_r,
    fmt_r,
    get_display_prefs,
    load_market_data,
    style_plotly_fig,
)

_, _, offplan, _, _ = load_market_data()
prefs = get_display_prefs()
curr_label, unit_label = prefs["curr_label"], prefs["unit_label"]

st.markdown("Isolating Tier 1 developer pricing power from unit size, location, property category, and launch vintage using live HC3 OLS.")
st.divider()

dev_ols = cached_developer_ols(offplan)
apt = dev_ols["raw"]["apartment"]
vil = dev_ols["raw"]["villa"]

col_d1, col_d2 = st.columns(2)
with col_d1:
    with st.container(border=True):
        st.metric(
            label="Apartment Tier 1 Observed Premium",
            value=f"+{apt['premium_pct']:.1f}%",
            delta=f"+{fmt_r(apt['diff_usd_sqft'])} raw mean differential",
            delta_color="normal",
        )
        st.caption(
            f"Mean Tier 1: **{fmt_r(apt['tier1_mean'])}** (n={apt['n_tier1']:,}) | "
            f"Mean Tier 2: **{fmt_r(apt['tier2_mean'])}** (n={apt['n_tier2']:,})"
        )

with col_d2:
    with st.container(border=True):
        st.metric(
            label="Villa Tier 1 Observed Premium",
            value=f"+{vil['premium_pct']:.1f}%",
            delta=f"+{fmt_r(vil['diff_usd_sqft'])} raw mean differential",
            delta_color="normal",
        )
        st.caption(
            f"Mean Tier 1: **{fmt_r(vil['tier1_mean'])}** (n={vil['n_tier1']:,}) | "
            f"Mean Tier 2: **{fmt_r(vil['tier2_mean'])}** (n={vil['n_tier2']:,})"
        )

st.subheader("Multivariate Hedonic OLS Model (Live HC3 Robust SEs)")
st.markdown(
    r"Raw mean comparisons are confounded by location and unit mix. This live HC3 OLS regression controls for "
    r"$\ln(\text{area})$, distance to Burj Khalifa, property category, and launch year ($N = "
    + f"{dev_ols['n_obs']:,}$, $R^2 = {dev_ols['rsquared']:.3f}$)."
)

params, pvals, cis = dev_ols["params"], dev_ols["pvalues"], dev_ols["conf_int"]
var_labels = [
    ("Tier 1 Developer Brand (is_tier1)", "is_tier1"),
    ("Unit Size (log area_sqft)", "log_area"),
    ("Distance to Burj Khalifa (km)", "to_burj_khalifa_km"),
    ("Category: Villa vs Apartment", "is_villa"),
    ("Launch Year Trend (per +1 yr)", "launch_offset"),
]

ols_rows = []
for lbl, key in var_labels:
    if key in params:
        coef = convert_r(params[key])
        lo, hi = convert_r(cis[key][0]), convert_r(cis[key][1])
        sym = "AED " if prefs["is_aed"] else "$"
        ols_rows.append({
            "Independent Variable": lbl,
            f"Estimated Effect ({curr_label}/{unit_label})": f"{coef:+,.2f} {sym.strip()}/{unit_label}",
            "95% Confidence Interval (HC3)": f"[{lo:+,.2f}, {hi:+,.2f}]",
            "p-value": f"{pvals[key]:.2e}",
            "Significance": core.format_significance(pvals[key]),
        })

st.dataframe(pd.DataFrame(ols_rows), hide_index=True, width="stretch")
t1_net = fmt_r(params.get("is_tier1", 0.0))
st.caption(
    f"Econometric Takeaway: Controlling for size, distance, category, and launch year, Tier 1 developers maintain "
    f"an estimated conditional pricing differential of **{t1_net}** ({core.format_significance(pvals.get('is_tier1', 1.0))})."
)

st.divider()
st.subheader("Off-Plan Handover Risk & Future Supply Pipeline (2024–2028+)")
st.caption("Distribution of active off-plan project handovers by delivery year and top supply concentration communities.")

off_enrich = core.engineer_offplan_features(offplan)
pipe_yr, comm_pipe = core.compute_supply_pipeline_analysis(off_enrich)

p_c1, p_c2 = st.columns(2)
with p_c1:
    fig_pipe = px.bar(
        pipe_yr, x="handover_year", y="listings_count",
        labels={"handover_year": "Scheduled Handover Year", "listings_count": "Active Project Listings"},
        title="Scheduled Handover Volume by Delivery Horizon",
        color_discrete_sequence=["#38bdf8"],
    )
    style_plotly_fig(fig_pipe, height=340, margin_t=36)
    fig_pipe.update_xaxes(dtick=1)
    st.plotly_chart(fig_pipe, width="stretch")

with p_c2:
    fig_comm_p = px.bar(
        comm_pipe, y="community", x="total_listings", orientation="h",
        labels={"community": "Community", "total_listings": "Off-Plan Listings"},
        title="Top 10 Communities by Pipeline Concentration",
        color_discrete_sequence=["#c5a880"],
    )
    style_plotly_fig(fig_comm_p, height=340, margin_t=36)
    fig_comm_p.update_layout(yaxis=dict(categoryorder="total ascending"))
    st.plotly_chart(fig_comm_p, width="stretch")
