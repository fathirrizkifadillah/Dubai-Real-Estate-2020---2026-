"""Page 4: Automated Valuation Models (Quantile Bands + Attribution), Leakage-Free Deal Screener & Dynamic Benchmarks."""

from __future__ import annotations
import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import analytics_core as core
from utils.ui_helpers import (
    build_investment_memo_markdown,
    convert_m,
    fmt_m,
    fmt_r,
    get_display_prefs,
    load_market_data,
    load_metrics_ledger,
    load_model_artifact,
    style_plotly_fig,
)

_, _, offplan, _, secondary = load_market_data()
metrics_ledger = load_metrics_ledger()
prefs = get_display_prefs()
is_aed, is_m2 = prefs["is_aed"], prefs["is_m2"]
curr_label, unit_label = prefs["curr_label"], prefs["unit_label"]

st.markdown(
    "Automated Valuation Models (AVM) with heteroskedastic `[Q10, Q90]` prediction intervals, "
    "per-property local feature attribution, and leakage-free opportunity screening."
)
st.divider()

active_tab = st.segmented_control(
    "Valuation Module",
    [
        "Secondary Resale AVM",
        "Off-Plan Estimator",
        "Deal Opportunity Screener",
        "Validation Benchmarks",
    ],
    default="Secondary Resale AVM",
    key="val_active_module",
) or "Secondary Resale AVM"

SEC_FEATURE_LABELS = {
    "area_sqft": "Property Area",
    "bedrooms": "Bedrooms",
    "to_burj_khalifa_km": "Distance to Burj Khalifa",
    "metro_distance_min": "Metro Travel Time",
    "property_category": "Category (Apt/Villa)",
    "zone": "District Zone",
    "condition": "Unit Condition",
    "furnishing": "Furnishing",
    "view": "Primary View",
    "is_freehold": "Freehold Ownership",
}

OFF_FEATURE_LABELS = {
    "area_sqft": "Property Area",
    "bedrooms": "Bedrooms",
    "launch_year": "Launch Year",
    "handover_year": "Handover Year",
    "metro_distance_min": "Metro Travel Time",
    "to_burj_khalifa_km": "Distance to Burj Khalifa",
    "property_category": "Category (Apt/Villa)",
    "zone": "District Zone",
    "developer_tier": "Developer Tier",
    "view": "Primary View",
    "payment_plan": "Payment Plan",
}


def render_attribution_waterfall(attrib_res: dict, curr_lbl: str):
    """Render a Plotly waterfall chart breaking down how each attribute moves value from market baseline."""
    df_a = attrib_res["attributions"].head(8).copy()
    base_val = convert_m(attrib_res["base_value_usd"])
    pred_val = convert_m(attrib_res["predicted_value_usd"])
    contribs = [convert_m(v) for v in df_a["Contribution (USD)"].values]
    # Add 'Other Minor Factors' if truncated
    if len(attrib_res["attributions"]) > 8:
        other_usd = attrib_res["attributions"].iloc[8:]["Contribution (USD)"].sum()
        labels = ["Market Reference Baseline"] + df_a["Feature"].tolist() + ["Other Minor Factors", "Estimated Fair Value"]
        measures = ["absolute"] + ["relative"] * len(df_a) + ["relative", "total"]
        ys = [base_val] + contribs + [convert_m(other_usd), pred_val]
    else:
        labels = ["Market Reference Baseline"] + df_a["Feature"].tolist() + ["Estimated Fair Value"]
        measures = ["absolute"] + ["relative"] * len(df_a) + ["total"]
        ys = [base_val] + contribs + [pred_val]

    fig_wf = go.Figure(go.Waterfall(
        orientation="v",
        measure=measures,
        x=labels,
        y=ys,
        connector={"line": {"color": "rgba(148, 163, 184, 0.35)"}},
        increasing={"marker": {"color": "#10b981"}},
        decreasing={"marker": {"color": "#ef4444"}},
        totals={"marker": {"color": "#c5a880"}},
    ))
    style_plotly_fig(fig_wf, height=370, title=f"Per-Property Valuation Breakdown vs Market Reference ({curr_lbl})", margin_t=38)
    fig_wf.update_layout(
        yaxis=dict(title=f"Value ({curr_lbl})", showgrid=True, gridcolor="rgba(255,255,255,0.06)"),
        xaxis=dict(tickangle=-25),
    )
    st.plotly_chart(fig_wf, width="stretch")


if active_tab == "Secondary Resale AVM":
    st.subheader("Secondary Market Resale Valuation Model (Point + Quantile Band)")
    st.caption(
        "HistGradientBoostingRegressor ensemble trained on a chronological 80/20 split, paired with "
        "heteroskedastic Q10–Q90 quantile models and local feature attribution."
    )

    with st.form("sec_avm_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            sec_cat = st.selectbox("Property Category", sorted(secondary["property_category"].dropna().unique()))
            sec_zone = st.selectbox("District Zone", sorted(secondary["zone"].dropna().unique()), index=0)
            sec_freehold = st.selectbox("Ownership Status", [True, False], format_func=lambda x: "Freehold" if x else "Non-Freehold")
        with c2:
            default_area = 1200 if not is_m2 else int(1200 * core.SQFT_TO_M2)
            max_area = 15000 if not is_m2 else int(15000 * core.SQFT_TO_M2)
            input_area = st.number_input(f"Area ({unit_label})", min_value=25, max_value=max_area, value=default_area)
            sec_area_sqft = input_area if not is_m2 else (input_area * core.M2_TO_SQFT)
            sec_beds = st.number_input("Bedrooms", min_value=0, max_value=8, value=2)
            sec_cond = st.selectbox("Condition", sorted(secondary["condition"].dropna().unique()))
        with c3:
            sec_furn = st.selectbox("Furnishing", sorted(secondary["furnishing"].dropna().unique()))
            sec_view = st.selectbox("Primary View", sorted(secondary["view"].dropna().unique()))
            sec_metro = st.number_input("Travel to Nearest Metro (min)", min_value=1, max_value=90, value=10)
            sec_burj = st.number_input("Distance to Burj Khalifa (km)", min_value=0.5, max_value=60.0, value=12.0, step=0.5)

        submitted_sec = st.form_submit_button("Compute Fair Valuation & Feature Breakdown", type="primary", width="content")

    if submitted_sec:
        sec_obj = load_model_artifact("models/secondary_valuation_model.joblib")
        if sec_obj is None:
            st.error("Secondary valuation artifact not found. Run `python train_models.py`.")
        else:
            sec_pipe = sec_obj["pipeline"] if isinstance(sec_obj, dict) else sec_obj
            q10_pipe = sec_obj.get("q10_pipeline") if isinstance(sec_obj, dict) else None
            q90_pipe = sec_obj.get("q90_pipeline") if isinstance(sec_obj, dict) else None
            ref_row = sec_obj.get("reference_row") if isinstance(sec_obj, dict) else None

            input_df = pd.DataFrame([{
                "area_sqft": sec_area_sqft,
                "bedrooms": sec_beds,
                "to_burj_khalifa_km": sec_burj,
                "metro_distance_min": sec_metro,
                "property_category": sec_cat,
                "zone": sec_zone,
                "condition": sec_cond,
                "furnishing": sec_furn,
                "view": sec_view,
                "is_freehold": sec_freehold,
            }])
            est_usd = float(np.expm1(sec_pipe.predict(input_df)[0]))
            q10_usd = float(np.expm1(q10_pipe.predict(input_df)[0])) if q10_pipe is not None else est_usd * 0.85
            q90_usd = float(np.expm1(q90_pipe.predict(input_df)[0])) if q90_pipe is not None else est_usd * 1.15
            # Guard quantile crossing
            q10_usd, q90_usd = min(q10_usd, est_usd), max(q90_usd, est_usd)

            m1, m2, m3, m4 = st.columns(4)
            with m1:
                with st.container(border=True):
                    st.metric("Estimated Fair Value", fmt_m(est_usd), f"Holdout R²: {sec_obj.get('r2', 0):.3f}", delta_color="off")
            with m2:
                with st.container(border=True):
                    st.metric("Implied Unit Rate", fmt_r(est_usd / sec_area_sqft), f"Per {unit_label}", delta_color="off")
            with m3:
                with st.container(border=True):
                    st.metric("Lower Quantile (Q10)", fmt_m(q10_usd), "Conservative Floor", delta_color="off")
            with m4:
                with st.container(border=True):
                    st.metric("Upper Quantile (Q90)", fmt_m(q90_usd), f"Cov: {sec_obj.get('q10_q90_coverage', 0.74):.1%}", delta_color="off")

            if ref_row is not None:
                attrib = core.explain_valuation_prediction(sec_pipe, input_df, ref_row, feature_labels=SEC_FEATURE_LABELS)
                render_attribution_waterfall(attrib, curr_label)

            memo_md = build_investment_memo_markdown(
                "Secondary Resale Valuation Memo",
                {
                    "Property Specification": {
                        "District Zone": str(sec_zone),
                        "Category": str(sec_cat).title(),
                        "Area": f"{input_area:,} {unit_label}",
                        "Bedrooms": str(sec_beds),
                        "View / Condition": f"{sec_view} / {sec_cond}",
                        "Ownership": "Freehold" if sec_freehold else "Non-Freehold",
                    },
                    "AVM Valuation Output": {
                        "Estimated Fair Value": fmt_m(est_usd),
                        "Implied Unit Rate": fmt_r(est_usd / sec_area_sqft),
                        "Heteroskedastic Q10–Q90 Band": f"{fmt_m(q10_usd)} — {fmt_m(q90_usd)}",
                        "Holdout MAPE / R²": f"{sec_obj.get('mape', 0):.1%} / {sec_obj.get('r2', 0):.3f}",
                    },
                },
            )
            st.download_button(
                "Download Valuation Memo (.md)",
                data=memo_md,
                file_name=f"khor_dxb_valuation_{sec_zone.lower().replace(' ', '_')}.md",
                mime="text/markdown",
            )

elif active_tab == "Off-Plan Estimator":
    st.subheader("Off-Plan Launch Project Estimator")
    st.caption("Random Forest pipeline capturing developer tier, launch/handover schedule, and payment plan structures.")

    with st.form("offplan_avm_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            off_cat_sel = st.selectbox("Category", sorted(offplan["property_category"].dropna().unique()))
            off_zone_sel = st.selectbox("District Zone", sorted(offplan["zone"].dropna().unique()))
            off_tier_sel = st.selectbox("Developer Tier", sorted(offplan["developer_tier"].dropna().unique()))
        with c2:
            default_area = 1200 if not is_m2 else int(1200 * core.SQFT_TO_M2)
            input_area = st.number_input(f"Area ({unit_label})", min_value=25, max_value=15000, value=default_area)
            off_area_sqft = input_area if not is_m2 else (input_area * core.M2_TO_SQFT)
            off_beds = st.number_input("Bedrooms", min_value=0, max_value=8, value=2)
            off_view = st.selectbox("View", sorted(offplan["view"].dropna().unique()))
            off_plan_type = st.selectbox("Payment Plan", sorted(offplan["payment_plan"].dropna().unique()))
        with c3:
            off_launch = st.selectbox("Launch Year", sorted(offplan["launch_year"].dropna().unique()))
            off_handover = st.selectbox("Handover Year", sorted(offplan["handover_year"].dropna().unique()))
            off_metro = st.number_input("Nearest Metro (min)", min_value=0, max_value=90, value=12)
            off_burj = st.number_input("Distance to Burj Khalifa (km)", min_value=0.5, max_value=70.0, value=15.0, step=0.5)

        submitted_off = st.form_submit_button("Compute Off-Plan Valuation & Breakdown", type="primary", width="content")

    if submitted_off:
        pkg = load_model_artifact("models/offplan_valuation_package.joblib")
        if pkg is None:
            st.error("Off-plan valuation package not found. Run `python train_models.py`.")
        else:
            off_pipe = pkg["pipeline"]
            err_band_usd = pkg["error_band"]
            ref_row = pkg.get("reference_row")

            input_df = pd.DataFrame([{
                "area_sqft": off_area_sqft,
                "bedrooms": off_beds,
                "launch_year": off_launch,
                "handover_year": off_handover,
                "metro_distance_min": off_metro,
                "to_burj_khalifa_km": off_burj,
                "property_category": off_cat_sel,
                "zone": off_zone_sel,
                "developer_tier": off_tier_sel,
                "view": off_view,
                "payment_plan": off_plan_type,
            }])
            est_usd = float(np.expm1(off_pipe.predict(input_df)[0]))

            o1, o2, o3 = st.columns(3)
            with o1:
                with st.container(border=True):
                    st.metric("Estimated Off-Plan Price", fmt_m(est_usd), f"Holdout R²: {pkg['r2']:.3f}", delta_color="off")
            with o2:
                with st.container(border=True):
                    st.metric("Estimated Unit Rate", fmt_r(est_usd / off_area_sqft), f"Per {unit_label}", delta_color="off")
            with o3:
                with st.container(border=True):
                    st.metric("80% Empirical Error Band", f"±{fmt_m(err_band_usd)}", f"Holdout MAPE: {pkg['mape']:.1%}", delta_color="off")

            if ref_row is not None:
                attrib = core.explain_valuation_prediction(off_pipe, input_df, ref_row, feature_labels=OFF_FEATURE_LABELS)
                render_attribution_waterfall(attrib, curr_label)

elif active_tab == "Deal Opportunity Screener":
    st.subheader("Valuation Deviation & Leakage-Free Deal Screener")
    st.caption(
        "Screens a listing's asking price against both the AVM quantile band [Q10, Q90] and the leakage-free "
        "HistGradientBoostingClassifier (using asking PSF relative to training-only historical zone medians). "
        "Target classes are benchmarked against out-of-sample hedonic fair value (±15% corridor), not certified physical appraisals."
    )

    with st.form("deal_screener_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            deal_cat = st.selectbox("Category", sorted(secondary["property_category"].dropna().unique()))
            deal_zone = st.selectbox("District Zone", sorted(secondary["zone"].dropna().unique()), index=0)
            deal_freehold = st.selectbox("Ownership", [True, False], format_func=lambda x: "Freehold" if x else "Non-Freehold")
        with c2:
            default_area_d = 1200 if not is_m2 else int(1200 * core.SQFT_TO_M2)
            max_area_d = 15000 if not is_m2 else int(15000 * core.SQFT_TO_M2)
            input_area_d = st.number_input(f"Area ({unit_label})", min_value=25, max_value=max_area_d, value=default_area_d)
            deal_area_sqft = input_area_d if not is_m2 else (input_area_d * core.M2_TO_SQFT)
            deal_beds = st.number_input("Bedrooms", min_value=0, max_value=8, value=2)
            deal_cond = st.selectbox("Condition", sorted(secondary["condition"].dropna().unique()))
        with c3:
            deal_furn = st.selectbox("Furnishing", sorted(secondary["furnishing"].dropna().unique()))
            deal_view = st.selectbox("Primary View", sorted(secondary["view"].dropna().unique()))
            deal_metro = st.number_input("Travel to Metro (min)", min_value=1, max_value=90, value=10)
            deal_burj = st.number_input("Distance to Burj Khalifa (km)", min_value=0.5, max_value=60.0, value=12.0, step=0.5)

        col_ask, col_act = st.columns([2, 1], vertical_alignment="bottom")
        with col_ask:
            default_asking = float(convert_m(550_000.0))
            asking_price_input = st.number_input(
                f"Listing Asking Price ({curr_label})",
                min_value=float(convert_m(10_000.0)), max_value=float(convert_m(100_000_000.0)),
                value=default_asking, step=float(convert_m(25_000.0)),
            )
            asking_price_usd = asking_price_input / prefs["fx_mult"]
        with col_act:
            run_classify = st.form_submit_button("Screen Listing Opportunity", type="primary", width="stretch")

    if run_classify:
        clf_obj = load_model_artifact("models/investment_deal_classifier.joblib")
        sec_obj = load_model_artifact("models/secondary_valuation_model.joblib")
        if clf_obj is None or sec_obj is None:
            st.error("Model artifacts missing. Run `python train_models.py`.")
        else:
            reg_pipe = sec_obj["pipeline"]
            q10_pipe = sec_obj.get("q10_pipeline")
            q90_pipe = sec_obj.get("q90_pipeline")

            reg_input = pd.DataFrame([{
                "area_sqft": deal_area_sqft,
                "bedrooms": deal_beds,
                "to_burj_khalifa_km": deal_burj,
                "metro_distance_min": deal_metro,
                "property_category": deal_cat,
                "zone": deal_zone,
                "condition": deal_cond,
                "furnishing": deal_furn,
                "view": deal_view,
                "is_freehold": deal_freehold,
            }])
            fair_price_usd = float(np.expm1(reg_pipe.predict(reg_input)[0]))
            q10_usd = float(np.expm1(q10_pipe.predict(reg_input)[0])) if q10_pipe is not None else fair_price_usd * 0.85
            q90_usd = float(np.expm1(q90_pipe.predict(reg_input)[0])) if q90_pipe is not None else fair_price_usd * 1.15
            q10_usd, q90_usd = min(q10_usd, fair_price_usd), max(q90_usd, fair_price_usd)

            # Direct AVM deviation check (exact & monotonic)
            avm_screen = core.screen_deal_opportunity(
                asking_price_usd=asking_price_usd,
                area_sqft=deal_area_sqft,
                fair_price_usd=fair_price_usd,
                q10_price_usd=q10_usd,
                q90_price_usd=q90_usd,
                corridor_pct=float(clf_obj.get("corridor_pct", 15.0)),
            )

            # Leakage-free classifier inference using live asking_price_psf & historical training zone median
            asking_psf = asking_price_usd / max(deal_area_sqft, 1.0)
            z_map = clf_obj.get("zone_median_psf_map", {})
            g_psf = float(clf_obj.get("global_median_psf", 350.0))
            hist_zone_psf = float(z_map.get(str(deal_zone), g_psf))

            clf_input = pd.DataFrame([{
                "area_sqft": deal_area_sqft,
                "bedrooms": deal_beds,
                "to_burj_khalifa_km": deal_burj,
                "metro_distance_min": deal_metro,
                "asking_price_psf": asking_psf,
                "psf_vs_hist_zone_median": asking_psf / max(hist_zone_psf, 1.0),
                "property_category": deal_cat,
                "zone": deal_zone,
                "condition": deal_cond,
                "furnishing": deal_furn,
                "view": deal_view,
                "is_freehold": deal_freehold,
            }])
            clf_pipe = clf_obj["pipeline"]
            pred_class = clf_pipe.predict(clf_input)[0]
            proba = clf_pipe.predict_proba(clf_input)[0]
            proba_dict = dict(zip(list(clf_pipe.classes_), [float(x) for x in proba]))

            verdict_css = "undervalued" if avm_screen["verdict"] == "Undervalued" else ("overpriced" if avm_screen["verdict"] == "Overpriced" else "fair")
            badge_color = avm_screen["badge_color"]

            st.html(
                f"""
                <div class="deal-verdict-card {verdict_css}">
                    <div style="display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap; gap: 12px;">
                        <div>
                            <div style="font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; font-weight: 700; color: {badge_color};">
                                AVM &amp; Classifier Screening Verdict
                            </div>
                            <div style="font-size: 24px; font-weight: 800; color: #f8fafc; margin-top: 4px;">
                                {avm_screen['verdict']} ({avm_screen['gap_pct']:+.1f}% vs Fair Value)
                            </div>
                            <div style="font-size: 13px; color: #94a3b8; margin-top: 4px;">
                                Asking: <b>{fmt_m(asking_price_usd)}</b> ({fmt_r(asking_psf)}) |
                                Fair Value: <b>{fmt_m(fair_price_usd)}</b> |
                                Q10–Q90 Band: <b>{fmt_m(q10_usd)} – {fmt_m(q90_usd)}</b>
                            </div>
                        </div>
                        <div style="text-align: right; background: rgba(0,0,0,0.35); padding: 8px 16px; border-radius: 6px; border: 1px solid rgba(255,255,255,0.08);">
                            <div style="font-size: 11px; color: #94a3b8; text-transform: uppercase;">Screening Signal</div>
                            <div style="font-size: 16px; font-weight: 800; color: {badge_color}; margin-top: 2px;">{avm_screen['signal']}</div>
                        </div>
                    </div>
                </div>
                """
            )

            d_c1, d_c2, d_c3 = st.columns(3)
            with d_c1:
                with st.container(border=True):
                    st.metric("Asking vs Fair Gap", f"{avm_screen['gap_pct']:+.1f}%", f"Fair: {fmt_m(fair_price_usd)}", delta_color="inverse")
            with d_c2:
                with st.container(border=True):
                    st.metric("Classifier Verdict", f"{pred_class}", f"Confidence: {proba_dict.get(pred_class, 0):.1%}", delta_color="off")
            with d_c3:
                with st.container(border=True):
                    st.metric("Asking PSF vs Zone Median", f"{(asking_psf / max(hist_zone_psf, 1.0)):.2f}x", f"Hist. Median: {fmt_r(hist_zone_psf)}", delta_color="off")

            st.markdown("**Classifier Probability Distribution (Leakage-Free Model)**")
            pb1, pb2, pb3 = st.columns(3)
            with pb1:
                st.progress(proba_dict.get("Undervalued", 0.0), text=f"Undervalued: {proba_dict.get('Undervalued', 0.0):.1%}")
            with pb2:
                st.progress(proba_dict.get("Fair Value", 0.0), text=f"Fair Value: {proba_dict.get('Fair Value', 0.0):.1%}")
            with pb3:
                st.progress(proba_dict.get("Overpriced", 0.0), text=f"Overpriced: {proba_dict.get('Overpriced', 0.0):.1%}")

            st.caption(
                "Methodology Notice: Screening compares the offered price against model-derived hedonic valuations and "
                "historical district medians. Always verify physical condition, service charge history, and DLD comparables before transacting."
            )

elif active_tab == "Validation Benchmarks":
    st.subheader("Out-of-Time Model Validation Benchmarks (Live from `models/metrics.json`)")
    st.markdown(
        "All regression and classification metrics below are read directly from `models/metrics.json` produced by "
        "`train_models.py` on strict chronological 80/20 holdout splits (latest 20% by listing date)."
    )

    sec_m = metrics_ledger.get("secondary_avm", {})
    off_m = metrics_ledger.get("offplan_avm", {})
    clf_m = metrics_ledger.get("deal_classifier", {})

    if sec_m and off_m:
        dummy_m = sec_m.get("baselines", {}).get("dummy_median", {})
        ridge_sec = sec_m.get("baselines", {}).get("ridge_linear", {})
        ridge_off = off_m.get("baselines", {}).get("ridge_linear", {})

        bench_rows = [
            {
                "Model Architecture": "Naive Median Baseline (Secondary)",
                "MAE": f"${dummy_m.get('mae', 0):,.0f}",
                "MAPE": f"{dummy_m.get('mape', 0):.1%}",
                "MdAPE": f"{dummy_m.get('mdape', 0):.1%}",
                "PE20 (±20%)": f"{dummy_m.get('pe20', 0):.1%}",
                "Holdout R²": f"{dummy_m.get('r2', 0):.3f}",
            },
            {
                "Model Architecture": "Ridge Linear Regression (Secondary)",
                "MAE": f"${ridge_sec.get('mae', 0):,.0f}",
                "MAPE": f"{ridge_sec.get('mape', 0):.1%}",
                "MdAPE": f"{ridge_sec.get('mdape', 0):.1%}",
                "PE20 (±20%)": f"{ridge_sec.get('pe20', 0):.1%}",
                "Holdout R²": f"{ridge_sec.get('r2', 0):.3f}",
            },
            {
                "Model Architecture": "HistGradientBoosting AVM (Secondary)",
                "MAE": f"${sec_m.get('mae', 0):,.0f}",
                "MAPE": f"{sec_m.get('mape', 0):.1%}",
                "MdAPE": f"{sec_m.get('mdape', 0):.1%}",
                "PE20 (±20%)": f"{sec_m.get('pe20', 0):.1%}",
                "Holdout R²": f"{sec_m.get('r2', 0):.3f}",
            },
            {
                "Model Architecture": "Ridge Linear Baseline (Off-Plan)",
                "MAE": f"${ridge_off.get('mae', 0):,.0f}",
                "MAPE": f"{ridge_off.get('mape', 0):.1%}",
                "MdAPE": f"{ridge_off.get('mdape', 0):.1%}",
                "PE20 (±20%)": f"{ridge_off.get('pe20', 0):.1%}",
                "Holdout R²": f"{ridge_off.get('r2', 0):.3f}",
            },
            {
                "Model Architecture": "Random Forest Regressor (Off-Plan)",
                "MAE": f"${off_m.get('mae', 0):,.0f}",
                "MAPE": f"{off_m.get('mape', 0):.1%}",
                "MdAPE": f"{off_m.get('mdape', 0):.1%}",
                "PE20 (±20%)": f"{off_m.get('pe20', 0):.1%}",
                "Holdout R²": f"{off_m.get('r2', 0):.3f}",
            },
        ]
        st.markdown("**1. Automated Valuation Models (Chronological Holdout)**")
        st.dataframe(pd.DataFrame(bench_rows), hide_index=True, width="stretch")
        st.caption(
            f"Secondary cutoff: `{sec_m.get('cutoff', 'N/A')[:10]}` (Train: {sec_m.get('train_rows', 0):,} / Test: {sec_m.get('test_rows', 0):,}) | "
            f"Q10–Q90 Empirical Coverage: **{sec_m.get('q10_q90_coverage', 0):.1%}** | "
            f"Off-Plan cutoff: `{off_m.get('cutoff', 'N/A')[:10]}` (Test: {off_m.get('test_rows', 0):,})."
        )

    st.divider()
    st.markdown("**2. Leakage-Free Deal Screener Classifier Diagnostics**")
    if clf_m:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            with st.container(border=True):
                st.metric("Holdout Accuracy", f"{clf_m['accuracy']:.2%}", f"{clf_m.get('test_rows', 0):,} Test Listings", delta_color="normal")
        with c2:
            with st.container(border=True):
                st.metric("Macro F1-Score", f"{clf_m['macro_f1']:.2%}", "Balanced Class Weighting", delta_color="normal")
        with c3:
            with st.container(border=True):
                st.metric("Multiclass ROC-AUC (OvR)", f"{clf_m['macro_roc_auc']:.4f}", "Macro-Averaged OvR", delta_color="normal")
        with c4:
            with st.container(border=True):
                st.metric("Dummy Stratified Baseline", f"{clf_m.get('dummy_accuracy', 0):.1%}", f"Lift: +{(clf_m['accuracy']-clf_m.get('dummy_accuracy',0))*100:.1f}pp", delta_color="off")

        st.caption(
            f"Label Provenance: 3-class targets (±{clf_m.get('corridor_pct', 15.0):.0f}% corridor) are derived strictly from "
            "out-of-sample hedonic regression fair value benchmarks. Historical zone median PSF features are fit strictly inside each training fold."
        )

        cv_df = pd.DataFrame(clf_m.get("cv_performance", []))
        if not cv_df.empty:
            cv_df["Accuracy"] = cv_df["Accuracy"].map(lambda x: f"{x:.2%}")
            cv_df["Macro_F1"] = cv_df["Macro_F1"].map(lambda x: f"{x:.2%}")
            st.markdown("**Expanding-Window TimeSeriesSplit Cross-Validation Progression**")
            st.dataframe(cv_df, hide_index=True, width="stretch")

        plot_files = [
            ("plots/classification_confusion_matrix.png", "Holdout Confusion Matrix"),
            ("plots/classification_roc_curves.png", "One-vs-Rest ROC Curves"),
            ("plots/classification_time_series_cv.png", "TimeSeriesSplit Walk-Forward Progression"),
            ("plots/classification_feature_importance.png", "Permutation Feature Importance (Leakage-Free)"),
        ]
        row1_c1, row1_c2 = st.columns(2)
        row2_c1, row2_c2 = st.columns(2)
        slots = [row1_c1, row1_c2, row2_c1, row2_c2]
        for slot, (fpath, cap) in zip(slots, plot_files):
            with slot:
                if os.path.exists(fpath):
                    st.image(fpath, caption=cap, width="stretch")
    else:
        st.warning("Metrics ledger not found. Run `python train_models.py` to generate `models/metrics.json`.")
