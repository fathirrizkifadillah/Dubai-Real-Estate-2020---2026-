"""Page 7: Global 5-City & Dubai Data Governance, Live FX Ledger & Automated Quality Scorecard."""

from __future__ import annotations
import pandas as pd
import streamlit as st

from utils.ui_helpers import (
    cached_data_quality_scorecard,
    cached_global_quality_scorecard,
    load_fx_rates,
    load_global_canonical,
    load_market_data,
    load_metrics_ledger,
)

gdf = load_global_canonical()
fx_meta = load_fx_rates()
area_prices, metro_stations, offplan, rentals, secondary = load_market_data()
metrics_ledger = load_metrics_ledger()

st.markdown(
    "Full provenance transparency across all 5 global real estate data pipelines, live ECB FX normalization ledger, "
    "automated data quality contract checks (`data_validation.py`), and research guardrails."
)
st.divider()

# 1. Global 5-City Provenance Manifest
st.subheader("1. Global 5-City Canonical Ingestion Manifest")
city_rows = []
for code in ["DXB", "SGP", "LON", "NYC", "JKT"]:
    sub = gdf[gdf["city_code"] == code]
    if sub.empty:
        continue
    d_valid = sub["date"].dropna()
    span = f"{d_valid.min()} to {d_valid.max()}" if len(d_valid) > 0 else "Cross-sectional snapshot"
    city_rows.append({
        "City Hub": f"{sub['city'].iloc[0]} ({code})",
        "Records": f"{len(sub):,}",
        "Districts": int(sub["district"].nunique()),
        "Currency": str(sub["currency"].iloc[0]),
        "Temporal Span": span,
        "Data Provenance Tier": str(sub["source_type"].iloc[0]),
        "Upstream Source": str(sub["source_name"].iloc[0]),
    })
st.dataframe(pd.DataFrame(city_rows), hide_index=True, width="stretch")

# 2. Global Canonical Quality Scorecard
st.subheader("2. Automated Global 5-City Quality Contract Scorecard")
gdq = cached_global_quality_scorecard()
g_pass = int(gdq["Status"].str.startswith("PASS").sum())
g_warn = int((gdq["Status"] == "WARN").sum())
g_fail = int((gdq["Status"] == "FAIL").sum())

q1, q2, q3 = st.columns(3)
with q1:
    with st.container(border=True):
        st.metric("Passed Global Checks", f"{g_pass}", "Schema, USD bounds & geo", delta_color="normal")
with q2:
    with st.container(border=True):
        st.metric("Documented Warnings", f"{g_warn}", "Non-blocking notes", delta_color="off")
with q3:
    with st.container(border=True):
        st.metric("Critical Failures", f"{g_fail}", "0 blocking violations" if g_fail == 0 else "Action required", delta_color="normal" if g_fail == 0 else "inverse")

st.dataframe(gdq, hide_index=True, width="stretch")

st.divider()

# 3. Live FX Ledger
st.subheader("3. Currency Normalization Ledger (FX Rates)")
fx_rows = [
    {"Currency": k, "Rate per 1 USD": f"{v:,.4f}" if k != "IDR" else f"{v:,.0f}", "Source": fx_meta.get("source", "ECB"), "As Of": fx_meta.get("as_of", "N/A")}
    for k, v in fx_meta.get("rates", {}).items()
]
st.dataframe(pd.DataFrame(fx_rows), hide_index=True, width="stretch")

st.divider()

# 4. Dubai Deep-Dive 5-Table Contract Scorecard
with st.expander("Dubai Flagship Deep-Dive — 5-Table Relational Audit Scorecard"):
    ddq = cached_data_quality_scorecard()
    st.dataframe(ddq, hide_index=True, width="stretch")

st.divider()
st.subheader("4. Methodological Guardrails & Disclaimers")
st.markdown(
    """
    - **Official Deeds vs Asking Listings**: Singapore (`data.gov.sg`), New York City (`data.cityofnewyork.us`), and London
      (`UK HM Land Registry`) are **official government closed-transaction deeds**. Dubai and Jakarta records represent
      **open-market asking listings** (plus DLD-referenced monthly community panels for Dubai). All provenance tiers are
      badged explicitly across the platform.
    - **Structural Schema Differences (Zero Fabrication)**: UK HM Land Registry Price Paid Data does not publish floor area (`area_sqft = NaN`),
      NYC Rolling Sales omits bedroom counts (`bedrooms = NaN`), and the Jakarta dataset is a cross-sectional snapshot (`date = NaT`).
      Our global `HistGradientBoostingRegressor` handles missing values natively rather than fabricating artificial imputations.
    - **Observational Econometrics vs Causality**: HC3 Hedonic OLS estimates conditional observational associations, not causal proof.
    - **Tax, Golden Visa & Markowitz Disclaimers**: Statutory tax schedules (DLD 4%, ABSD 60%, UK SDLT, NYC Mansion/Transfer, BPHTB 5%, PPh 10%),
      the AED 2M Golden Visa indicator, and Markowitz Efficient Frontier allocations are quantitative analytical tools — never regulated legal,
      immigration, tax, or financial advice.
    """
)
if metrics_ledger.get("generated_at_utc"):
    st.caption(f"Model & Benchmark Ledger Build (`models/metrics.json`): `{metrics_ledger['generated_at_utc']}`")
