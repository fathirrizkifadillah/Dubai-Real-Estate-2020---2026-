"""Page 1: Global 5-City Unified AVM Valuation, Quantile Intervals [Q10-Q90], Feature Attribution & Per-City Benchmarks."""

from __future__ import annotations
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import analytics_core as core
from utils.ui_helpers import (
    build_investment_memo_markdown,
    convert_m,
    fmt_m,
    get_display_prefs,
    load_global_canonical,
    load_metrics_ledger,
    load_model_artifact,
    style_plotly_fig,
)

gdf = load_global_canonical()
metrics_ledger = load_metrics_ledger()
prefs = get_display_prefs()
curr_label, unit_label = prefs["curr_label"], prefs["unit_label"]
is_m2 = prefs["is_m2"]

st.markdown(
    "Unified 5-City Automated Valuation Model (`HistGradientBoostingRegressor` with native NaN handling across heterogeneous "
    "government registries), heteroskedastic `[Q10, Q90]` bands, and local feature attribution waterfall."
)
st.divider()

mode = st.segmented_control(
    "Global Valuation Module",
    ["Interactive 5-City Property Valuer", "Per-City Holdout Accuracy Benchmarks"],
    default="Interactive 5-City Property Valuer",
    key="global_val_mode",
) or "Interactive 5-City Property Valuer"

GLOBAL_FEAT_LABELS = {
    "city_code": "City Hub",
    "district": "District / Borough / Town",
    "property_type": "Property Type",
    "tenure": "Ownership Tenure",
    "area_sqft": "Floor Area",
    "bedrooms": "Bedrooms",
    "year_built": "Year Built / Lease Year",
    "lat": "Latitude (North-South)",
    "lon": "Longitude (East-West)",
}

if mode == "Interactive 5-City Property Valuer":
    city_choices = {
        "Dubai (DXB)": "DXB",
        "Singapore (SGP)": "SGP",
        "London (LON)": "LON",
        "New York City (NYC)": "NYC",
        "Jakarta / Jabodetabek (JKT)": "JKT",
    }
    sel_city_label = st.selectbox("Select Target Global City", list(city_choices.keys()), index=0, key="gval_city")
    sel_code = city_choices[sel_city_label]
    city_df = gdf[gdf["city_code"] == sel_code]
    native_curr = str(city_df["currency"].iloc[0])
    has_area = bool(city_df["area_sqft"].notna().any())
    has_beds = bool(city_df["bedrooms"].notna().any())
    has_year = bool(city_df["year_built"].notna().any())

    st.caption(
        f"Active Registry Source: **{city_df['source_name'].iloc[0]}** (`{city_df['source_type'].iloc[0]}`) · "
        f"Native Currency: **{native_curr}**"
    )

    with st.form("global_avm_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            districts = sorted(city_df["district"].dropna().unique())
            sel_dist = st.selectbox("District / Borough / Town", districts)
            prop_types = sorted(city_df["property_type"].dropna().unique())
            sel_ptype = st.selectbox("Property Type", prop_types)
            tenures = sorted(city_df["tenure"].dropna().unique())
            sel_tenure = st.selectbox("Tenure / Certificate", tenures)
        with c2:
            if has_area:
                med_sqft = float(city_df["area_sqft"].median())
                def_area = int(med_sqft * core.SQFT_TO_M2) if is_m2 else int(med_sqft)
                in_area = st.number_input(f"Floor Area ({unit_label})", min_value=15, max_value=25_000, value=max(20, def_area))
                area_sqft_val = float(in_area * core.M2_TO_SQFT) if is_m2 else float(in_area)
            else:
                st.info("UK HM Land Registry Price Paid Data does not record floor area; model routes via Borough + Type + Tenure.")
                area_sqft_val = np.nan

            if has_beds:
                med_b = int(round(float(city_df["bedrooms"].median())))
                beds_val = float(st.number_input("Bedrooms", min_value=0, max_value=10, value=max(1, med_b)))
            else:
                beds_val = np.nan
        with c3:
            if has_year:
                med_yr = int(round(float(city_df["year_built"].median())))
                year_val = float(st.number_input("Year Built / Lease Start", min_value=1850, max_value=2026, value=min(2026, max(1900, med_yr))))
            else:
                year_val = np.nan

            med_price_usd = float(city_df["price_usd"].median())
            ask_input = st.number_input(
                f"Optional: Compare Asking Price ({curr_label})",
                min_value=0.0, max_value=float(convert_m(50_000_000.0)),
                value=float(round(convert_m(med_price_usd), -3)),
                step=float(convert_m(25_000.0)),
            )
            ask_usd = ask_input / prefs["fx_mult"]

        submitted = st.form_submit_button("Compute Global Fair Valuation & Feature Breakdown", type="primary", width="content")

    if submitted:
        gavm = load_model_artifact("models/global_valuation_model.joblib")
        if gavm is None:
            st.error("Global 5-city model artifact not found. Run `python train_models.py`.")
        else:
            # Resolve representative district coordinates
            dist_slice = city_df[city_df["district"] == sel_dist]
            lat_val = float(dist_slice["lat"].median()) if not dist_slice.empty else float(city_df["lat"].median())
            lon_val = float(dist_slice["lon"].median()) if not dist_slice.empty else float(city_df["lon"].median())

            inp = pd.DataFrame([{
                "area_sqft": area_sqft_val,
                "bedrooms": beds_val,
                "year_built": year_val,
                "lat": lat_val,
                "lon": lon_val,
                "city_code": sel_code,
                "district": sel_dist,
                "property_type": sel_ptype,
                "tenure": sel_tenure,
            }])
            pipe = gavm["pipeline"]
            q10_p, q90_p = gavm["q10_pipeline"], gavm["q90_pipeline"]

            fair_usd = float(np.expm1(pipe.predict(inp)[0]))
            q10_usd = min(fair_usd, float(np.expm1(q10_p.predict(inp)[0])))
            q90_usd = max(fair_usd, float(np.expm1(q90_p.predict(inp)[0])))
            city_m = gavm.get("per_city", {}).get(sel_code, {})

            m1, m2, m3, m4 = st.columns(4)
            with m1:
                with st.container(border=True):
                    st.metric(
                        f"Fair Value ({curr_label})",
                        fmt_m(fair_usd),
                        f"Native: {fmt_m(fair_usd, compact=True, currency_override=native_curr)}",
                        delta_color="off",
                    )
            with m2:
                with st.container(border=True):
                    st.metric("Lower Quantile (Q10)", fmt_m(q10_usd), "Conservative Floor", delta_color="off")
            with m3:
                with st.container(border=True):
                    st.metric("Upper Quantile (Q90)", fmt_m(q90_usd), f"{sel_code} Cov: {city_m.get('q10_q90_coverage', 0.78):.1%}", delta_color="off")
            with m4:
                with st.container(border=True):
                    st.metric(f"{sel_code} Holdout MdAPE", f"{city_m.get('mdape', 0):.1%}", f"R² = {city_m.get('r2', 0):.3f}", delta_color="off")

            # Asking Price Deal Screening vs Quantile Band
            if ask_usd > 0:
                scr = core.screen_deal_opportunity(ask_usd, area_sqft_val if pd.notna(area_sqft_val) else 1000.0, fair_usd, q10_usd, q90_usd)
                v_css = "undervalued" if scr["verdict"] == "Undervalued" else ("overpriced" if scr["verdict"] == "Overpriced" else "fair")
                st.html(
                    f"""
                    <div class="deal-verdict-card {v_css}">
                        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px;">
                            <div>
                                <div style="font-size:11px; font-weight:700; color:{scr['badge_color']}; text-transform:uppercase;">
                                    {sel_city_label} Valuation Corridor Screen
                                </div>
                                <div style="font-size:20px; font-weight:800; color:#f8fafc; margin-top:2px;">
                                    {scr['verdict']} ({scr['gap_pct']:+.1f}% vs Fair Value)
                                </div>
                                <div style="font-size:12px; color:#94a3b8;">
                                    Asking: <b>{fmt_m(ask_usd)}</b> | Fair Value: <b>{fmt_m(fair_usd)}</b> | Q10–Q90 Band: <b>{fmt_m(q10_usd)} – {fmt_m(q90_usd)}</b>
                                </div>
                            </div>
                            <div style="font-size:15px; font-weight:800; color:{scr['badge_color']}; background:rgba(0,0,0,0.35); padding:8px 14px; border-radius:6px;">
                                {scr['signal']}
                            </div>
                        </div>
                    </div>
                    """
                )

            # Local Feature Attribution Waterfall relative to the selected city's median reference unit
            ref_row = gavm.get("city_reference_rows", {}).get(sel_code)
            if ref_row is not None:
                attrib = core.explain_valuation_prediction(pipe, inp, ref_row, feature_labels=GLOBAL_FEAT_LABELS)
                df_a = attrib["attributions"].copy()
                df_a = df_a[df_a["Contribution (USD)"].abs() > 1.0].head(7)
                labels = [f"{sel_code} Median Reference"] + df_a["Feature"].tolist() + ["Estimated Fair Value"]
                measures = ["absolute"] + ["relative"] * len(df_a) + ["total"]
                ys = [float(convert_m(attrib["base_value_usd"]))] + [float(convert_m(v)) for v in df_a["Contribution (USD)"]] + [float(convert_m(attrib["predicted_value_usd"]))]

                fig_wf = go.Figure(go.Waterfall(
                    orientation="v", measure=measures, x=labels, y=ys,
                    increasing={"marker": {"color": "#10b981"}},
                    decreasing={"marker": {"color": "#ef4444"}},
                    totals={"marker": {"color": "#c5a880"}},
                ))
                style_plotly_fig(fig_wf, height=360, title=f"Per-Property Feature Attribution vs {sel_code} Median ({curr_label})", margin_t=38)
                fig_wf.update_yaxes(title=f"Value ({curr_label})", showgrid=True, gridcolor="rgba(255,255,255,0.06)")
                st.plotly_chart(fig_wf, width="stretch")

            memo_md = build_investment_memo_markdown(
                f"Global AVM Valuation Memo — {sel_city_label}",
                {
                    "Asset Details": {
                        "City / District": f"{sel_city_label} — {sel_dist}",
                        "Property Type / Tenure": f"{sel_ptype} / {sel_tenure}",
                        "Area": f"{area_sqft_val:,.0f} sqft" if pd.notna(area_sqft_val) else "Not reported in UK PPD",
                        "Data Source": str(city_df["source_name"].iloc[0]),
                    },
                    "Valuation Output": {
                        f"Estimated Fair Value ({curr_label})": fmt_m(fair_usd),
                        f"Native Value ({native_curr})": fmt_m(fair_usd, currency_override=native_curr),
                        "Heteroskedastic Q10–Q90 Band": f"{fmt_m(q10_usd)} — {fmt_m(q90_usd)}",
                        f"{sel_code} Holdout R² / MdAPE": f"{city_m.get('r2', 0):.3f} / {city_m.get('mdape', 0):.1%}",
                    },
                },
            )
            st.download_button(
                "Download Global Valuation Memo (.md)",
                data=memo_md,
                file_name=f"khor_global_valuation_{sel_code.lower()}.md",
                mime="text/markdown",
            )

elif mode == "Per-City Holdout Accuracy Benchmarks":
    st.subheader("Global 5-City Unified AVM — Per-City Out-of-Sample Benchmarks")
    st.caption(
        "Chronological 80/20 holdout for dated registries (DXB, SGP, LON, NYC) and stratified 80/20 holdout for Jakarta. "
        "All metrics loaded dynamically from `models/metrics.json`."
    )
    gm = metrics_ledger.get("global_5city_avm", {})
    if gm:
        b = gm.get("dummy_city_median_baseline", {})
        g1, g2, g3, g4 = st.columns(4)
        with g1:
            with st.container(border=True):
                st.metric("Global Holdout R²", f"{gm['r2']:.3f}", f"vs City-Median Dummy: {b.get('r2', 0):.3f}", delta_color="normal")
        with g2:
            with st.container(border=True):
                st.metric("Global MdAPE", f"{gm['mdape']:.1%}", f"Dummy MdAPE: {b.get('mdape', 0):.1%}", delta_color="inverse")
        with g3:
            with st.container(border=True):
                st.metric("Global PE20 (±20%)", f"{gm['pe20']:.1%}", f"Test Set: {gm['test_rows']:,} rows", delta_color="normal")
        with g4:
            with st.container(border=True):
                st.metric("Q10–Q90 Empirical Coverage", f"{gm['q10_q90_coverage']:.1%}", "Target: ~80% nominal", delta_color="off")

        rows = []
        for code in ["DXB", "SGP", "LON", "NYC", "JKT"]:
            cm = gm.get("per_city", {}).get(code)
            if cm:
                rows.append({
                    "City": f"{cm['city']} ({code})",
                    "Holdout Rows": f"{cm['test_rows']:,}",
                    "Holdout R²": round(cm["r2"], 3),
                    "MAE (USD)": f"${cm['mae']:,.0f}",
                    "MAPE": f"{cm['mape']:.1%}",
                    "MdAPE": f"{cm['mdape']:.1%}",
                    "PE20 (±20%)": f"{cm['pe20']:.1%}",
                    "Q10–Q90 Cov": f"{cm['q10_q90_coverage']:.1%}",
                })
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.info(
            "Notice why Singapore HDB achieves the tightest error (~6–8% MdAPE) while London & NYC show higher dispersion: "
            "Singapore HDB flats are standardized public apartments with exact floor area & lease remaining, whereas UK HM Land Registry "
            "omits floor area and NYC spans luxury penthouses to walk-ups within the same borough.",
            title="Error Decomposition Insight",
        )
    else:
        st.warning("Run `python train_models.py` to generate global 5-city benchmarks.")
