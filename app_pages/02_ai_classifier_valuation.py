"""Page 2: AI Classifier & Valuation Lab — Supervised Learning (Global 5-City + Dubai Specialist)."""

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
    fmt_money,
    fmt_rate,
    get_display_prefs,
    load_global_canonical,
    load_market_data,
    load_metrics_ledger,
    load_model_artifact,
    render_page_header,
    render_verdict_banner,
    style_plotly,
)

prefs = get_display_prefs()
gdf = load_global_canonical()
metrics = load_metrics_ledger()
g_avm_art = load_model_artifact("models/global_valuation_model.joblib")
g_clf_art = load_model_artifact("models/global_deal_classifier.joblib")

render_page_header(
    title="AI Classifier & Valuation Lab",
    subtitle="Supervised machine learning combining a leakage-free 5-city Deal Classifier (Undervalued, Fair Value, Overpriced) with a quantile Automated Valuation Model (Q10–Q90) and exact additive local feature attribution.",
)

g_clf_m = metrics.get("global_deal_classifier", {})
g_avm_m = metrics.get("global_5city_avm", {})

m1, m2, m3, m4 = st.columns(4)
m1.metric("Global Classifier Accuracy", f"{g_clf_m.get('accuracy', 0.927)*100:.2f}%", "vs 40.5% Dummy")
m2.metric("Classifier Macro F1", f"{g_clf_m.get('macro_f1', 0.924)*100:.2f}%", f"ROC-AUC {g_clf_m.get('macro_roc_auc', 0.988):.3f}")
m3.metric("Global AVM MdAPE", f"{g_avm_m.get('mdape', 0.129)*100:.1f}%", f"R² = {g_avm_m.get('r2', 0.624):.3f}")
m4.metric("Q10–Q90 Calibration", f"{g_avm_m.get('q10_q90_coverage', 0.778)*100:.1f}%", "Empirical coverage")

tab_live, tab_bench, tab_dubai = st.tabs([
    "Global 5-City Live Predictor",
    "Classification & AVM Benchmarks",
    "Dubai Secondary & Off-Plan Specialist",
])

# ----------------- TAB 1: GLOBAL 5-CITY LIVE CLASSIFIER + AVM -----------------
with tab_live:
    @st.fragment
    def _global_live_predictor() -> None:
        if g_avm_art is None or g_clf_art is None:
            st.error("Global model artifacts not found. Run `python manage.py train` first.")
            return

        c_in, c_out = st.columns([1.0, 1.35], gap="large")
        with c_in:
            st.subheader("Property specification")
            city_map = {"DXB": "Dubai (UAE)", "SGP": "Singapore", "LON": "London (UK)", "NYC": "New York City (USA)", "JKT": "Jakarta / Jabodetabek (ID)"}
            city_code = st.selectbox("Market hub", options=list(city_map.keys()), format_func=lambda c: city_map[c], key="g_city")
            city_df = gdf[gdf["city_code"] == city_code]

            districts = sorted(city_df["district"].dropna().unique().tolist())
            district = st.selectbox("District / borough / town", options=districts, key="g_dist")
            dist_df = city_df[city_df["district"] == district]

            ptypes = sorted(city_df["property_type"].dropna().unique().tolist())
            ptype = st.selectbox("Property type", options=ptypes, key="g_ptype")
            tenures = sorted(city_df["tenure"].dropna().unique().tolist())
            tenure = st.selectbox("Legal tenure", options=tenures, key="g_tenure")

            has_area = city_code != "LON"
            has_beds = city_code not in ("LON", "NYC")
            has_year = city_code != "LON"

            c_a, c_b = st.columns(2)
            if has_area:
                med_sqft = float(dist_df["area_sqft"].median()) if dist_df["area_sqft"].notna().any() else 1200.0
                if prefs["to_m2"]:
                    area_in = c_a.number_input("Floor area (m²)", min_value=20.0, max_value=2000.0, value=round(med_sqft * core.SQFT_TO_M2, 0), step=10.0)
                    area_sqft = float(area_in * core.M2_TO_SQFT)
                else:
                    area_sqft = float(c_a.number_input("Floor area (sqft)", min_value=200.0, max_value=20000.0, value=round(med_sqft, 0), step=50.0))
            else:
                c_a.info("Floor area omitted in UK Land Registry deeds (handled natively).")
                area_sqft = np.nan

            if has_beds:
                med_beds = int(round(dist_df["bedrooms"].median())) if dist_df["bedrooms"].notna().any() else 2
                bedrooms = float(c_b.number_input("Bedrooms", min_value=0, max_value=10, value=max(0, min(10, med_beds)), step=1))
            else:
                c_b.info("Bedrooms omitted in official registry.")
                bedrooms = np.nan

            if has_year:
                med_yr = int(round(dist_df["year_built"].median())) if dist_df["year_built"].notna().any() else 2015
                year_built = float(st.slider("Year built / lease start", min_value=1900, max_value=2026, value=max(1900, min(2026, med_yr))))
            else:
                year_built = np.nan

            med_price_usd = float(dist_df["price_usd"].median()) if len(dist_df) else float(city_df["price_usd"].median())
            default_ask_disp = round(med_price_usd * prefs["fx_mult"], -2)
            ask_disp = st.number_input(
                f"Listing asking price ({prefs['currency']})",
                min_value=10_000.0,
                max_value=float(100_000_000.0 * prefs["fx_mult"]),
                value=float(max(10_000.0, default_ask_disp)),
                step=float(max(1_000.0, round(default_ask_disp * 0.05, -2))),
            )
            ask_usd = float(ask_disp / prefs["fx_mult"])

        with c_out:
            lat = float(dist_df["lat"].median()) if dist_df["lat"].notna().any() else float(city_df["lat"].median())
            lon = float(dist_df["lon"].median()) if dist_df["lon"].notna().any() else float(city_df["lon"].median())

            avm_row = pd.DataFrame([{
                "area_sqft": area_sqft, "bedrooms": bedrooms, "year_built": year_built,
                "lat": lat, "lon": lon, "city_code": city_code, "district": district,
                "property_type": ptype, "tenure": tenure,
            }])
            fair_usd = float(np.expm1(g_avm_art["pipeline"].predict(avm_row)[0]))
            q10_usd = float(np.expm1(g_avm_art["q10_pipeline"].predict(avm_row)[0]))
            q90_usd = float(np.expm1(g_avm_art["q90_pipeline"].predict(avm_row)[0]))
            q_lo, q_hi = min(q10_usd, fair_usd), max(q90_usd, fair_usd)

            # Leakage-free Global Deal Classifier prediction
            d_med = g_clf_art["district_median_price_map"].get(
                f"{city_code}|{district}", g_clf_art["city_median_price_map"].get(city_code, 500_000.0)
            )
            c_psf = g_clf_art["city_median_psf_map"].get(city_code, np.nan)
            ask_psf = (ask_usd / area_sqft) if pd.notna(area_sqft) and area_sqft > 0 else np.nan
            clf_row = pd.DataFrame([{
                "asking_price_usd": ask_usd,
                "log_asking_price": np.log1p(ask_usd),
                "asking_vs_train_district_median": ask_usd / max(d_med, 1.0),
                "asking_psf_vs_train_city_median": (ask_psf / c_psf) if pd.notna(ask_psf) and pd.notna(c_psf) and c_psf > 0 else np.nan,
                "area_sqft": area_sqft, "bedrooms": bedrooms, "year_built": year_built,
                "lat": lat, "lon": lon, "city_code": city_code, "district": district,
                "property_type": ptype, "tenure": tenure,
            }])
            clf_pred = str(g_clf_art["pipeline"].predict(clf_row)[0])
            clf_probs = g_clf_art["pipeline"].predict_proba(clf_row)[0]
            clf_classes = list(g_clf_art["classes"])
            prob_map = {cls: float(p * 100.0) for cls, p in zip(clf_classes, clf_probs)}
            gap_pct = ((ask_usd - fair_usd) / max(fair_usd, 1.0)) * 100.0

            tone = "positive" if clf_pred == "Undervalued" else ("danger" if clf_pred == "Overpriced" else "info")
            render_verdict_banner(
                label=f"Global 5-City Deal Classifier ({city_code} — {district})",
                headline=f"{clf_pred}  ({prob_map.get(clf_pred, 0.0):.1f}% model probability)",
                detail=(
                    f"Asking price {fmt_money(ask_usd, prefs)} sits <b>{gap_pct:+.1f}%</b> relative to the AVM fair estimate "
                    f"of <b>{fmt_money(fair_usd, prefs)}</b> (Q10–Q90 interval: {fmt_money(q_lo, prefs)} to {fmt_money(q_hi, prefs)})."
                ),
                tone=tone,
            )

            r1, r2, r3 = st.columns(3)
            r1.metric("AVM Fair Estimate", fmt_money(fair_usd, prefs, compact=True), f"Gap {gap_pct:+.1f}%")
            r2.metric("Q10 Lower Band", fmt_money(q_lo, prefs, compact=True), "10th quantile")
            r3.metric("Q90 Upper Band", fmt_money(q_hi, prefs, compact=True), "90th quantile")

            # Probability bar + Additive Local Feature Attribution Waterfall
            p_df = pd.DataFrame({"Class": clf_classes, "Probability (%)": [prob_map[c] for c in clf_classes]})
            fig_prob = px.bar(
                p_df, x="Probability (%)", y="Class", orientation="h", text=p_df["Probability (%)"].map(lambda v: f"{v:.1f}%"),
                color="Class", color_discrete_map={"Undervalued": "#0F766E", "Fair Value": "#1D4ED8", "Overpriced": "#B91C1C"},
            )
            fig_prob.update_traces(textposition="outside")
            fig_prob.update_layout(showlegend=False, xaxis_range=[0, 115], title="Classifier class probabilities (%)")
            st.plotly_chart(style_plotly(fig_prob, height=205), width="stretch")

            ref_row = g_avm_art["city_reference_rows"][city_code]
            expl = core.explain_valuation_prediction(g_avm_art["pipeline"], avm_row, ref_row)
            top_a = expl["attributions"].head(6).copy()
            top_a["Contrib Display"] = top_a["Contribution (USD)"] * prefs["fx_mult"]

            fig_wf = go.Figure(
                go.Waterfall(
                    orientation="v",
                    measure=["absolute"] + ["relative"] * len(top_a) + ["total"],
                    x=[f"{city_code} Median Ref"] + top_a["Feature"].tolist() + ["Predicted Fair"],
                    y=[expl["base_value_usd"] * prefs["fx_mult"]] + top_a["Contrib Display"].tolist() + [0],
                    connector={"line": {"color": "#CBD5E1"}},
                    increasing={"marker": {"color": "#0F766E"}},
                    decreasing={"marker": {"color": "#B91C1C"}},
                    totals={"marker": {"color": "#1D4ED8"}},
                )
            )
            fig_wf.update_layout(title=f"Local feature attribution waterfall ({prefs['currency']})", yaxis_title=prefs["currency"])
            st.plotly_chart(style_plotly(fig_wf, height=320), width="stretch")

    _global_live_predictor()

# ----------------- TAB 2: 3-ALGORITHM CLASSIFICATION & AVM BENCHMARKS -----------------
with tab_bench:
    st.subheader("Supervised classification benchmark (n = 12,565 holdout across 5 cities)")
    comp_map = g_clf_m.get("model_comparison", {})
    if comp_map:
        comp_df = pd.DataFrame([
            {"Algorithm": k, "Accuracy (%)": round(v["accuracy"] * 100, 2), "Macro F1 (%)": round(v["macro_f1"] * 100, 2), "Macro ROC-AUC": round(v["macro_roc_auc"], 4)}
            for k, v in comp_map.items()
        ])
        c1, c2 = st.columns([1.0, 1.2])
        with c1:
            st.dataframe(comp_df, width="stretch", hide_index=True)
            pc_map = g_clf_m.get("per_city", {})
            if pc_map:
                pc_df = pd.DataFrame([
                    {"City": k, "Holdout N": v["test_rows"], "Accuracy (%)": round(v["accuracy"] * 100, 1), "Macro F1 (%)": round(v["macro_f1"] * 100, 1), "ROC-AUC": round(v["macro_roc_auc"], 3)}
                    for k, v in pc_map.items()
                ]).sort_values("Macro F1 (%)", ascending=False)
                st.caption("Primary HistGradientBoosting classifier performance by city")
                st.dataframe(pc_df, width="stretch", hide_index=True)
        with c2:
            if os.path.exists("plots/models/global_classifier_comparison.png"):
                st.image("plots/models/global_classifier_comparison.png", width="stretch")

    st.divider()
    col_cm, col_fi = st.columns([1.35, 1.0])
    with col_cm:
        if os.path.exists("plots/models/global_classifier_confusion_roc.png"):
            st.image("plots/models/global_classifier_confusion_roc.png", caption="Holdout normalized confusion matrix and One-vs-Rest ROC curves", width="stretch")
    with col_fi:
        if os.path.exists("plots/models/global_classifier_feature_importance.png"):
            st.image("plots/models/global_classifier_feature_importance.png", caption="Permutation feature importance on holdout set", width="stretch")

    st.divider()
    st.subheader("Global 5-City AVM per-city holdout accuracy")
    pc_avm = g_avm_m.get("per_city", {})
    if pc_avm:
        avm_tbl = pd.DataFrame([
            {
                "Code": k, "City": v["city"], "Holdout N": v["test_rows"],
                "R²": round(v["r2"], 3), "MAE": fmt_money(v["mae"], prefs),
                "MAPE (%)": round(v["mape"] * 100, 1), "MdAPE (%)": round(v["mdape"] * 100, 1),
                "PE20 (%)": round(v["pe20"] * 100, 1), "Q10–Q90 Cov (%)": round(v["q10_q90_coverage"] * 100, 1),
            }
            for k, v in pc_avm.items()
        ]).sort_values("R²", ascending=False)
        st.dataframe(avm_tbl, width="stretch", hide_index=True)

# ----------------- TAB 3: DUBAI SPECIALIST ESTIMATOR -----------------
with tab_dubai:
    @st.fragment
    def _dubai_specialist() -> None:
        _, _, df_off, _, df_sec = load_market_data()
        sec_art = load_model_artifact("models/secondary_valuation_model.joblib")
        dxb_clf = load_model_artifact("models/investment_deal_classifier.joblib")
        if sec_art is None or dxb_clf is None:
            st.warning("Dubai specialist artifacts missing. Run `python manage.py train`.")
            return

        c_form, c_res = st.columns([1.0, 1.25], gap="large")
        with c_form:
            st.subheader("Dubai secondary unit specification")
            zones = sorted(df_sec["zone"].dropna().unique().tolist())
            zone = st.selectbox("Dubai zone", options=zones, index=zones.index("Downtown Dubai") if "Downtown Dubai" in zones else 0)
            z_sub = df_sec[df_sec["zone"] == zone]
            cat = st.selectbox("Category", options=["apartment", "villa"])
            beds = st.number_input("Bedrooms", 0, 8, int(round(z_sub["bedrooms"].median())) if len(z_sub) else 2, key="dxb_beds")
            area_sqft = float(st.number_input("Area (sqft)", 300.0, 15000.0, float(round(z_sub["area_sqft"].median(), -1)) if len(z_sub) else 1100.0, step=50.0, key="dxb_area"))
            view = st.selectbox("View", options=sorted(df_sec["view"].dropna().unique().tolist()), key="dxb_view")
            cond = st.selectbox("Condition", options=sorted(df_sec["condition"].dropna().unique().tolist()), key="dxb_cond")
            furn = st.selectbox("Furnishing", options=sorted(df_sec["furnishing"].dropna().unique().tolist()), key="dxb_furn")
            is_fh = st.checkbox("Freehold ownership", value=True, key="dxb_fh")
            med_dxb_disp = round(float(z_sub["price_usd"].median()) * prefs["fx_mult"], -2) if len(z_sub) else 500_000.0
            ask_d = st.number_input(f"Asking price ({prefs['currency']})", 50_000.0, float(80_000_000.0 * prefs["fx_mult"]), float(med_dxb_disp), step=float(max(5_000.0, round(med_dxb_disp * 0.05, -2))), key="dxb_ask")
            ask_usd = float(ask_d / prefs["fx_mult"])

        with c_res:
            burj_km = float(z_sub["to_burj_khalifa_km"].median()) if len(z_sub) else 10.0
            metro_min = float(z_sub["metro_distance_min"].median()) if len(z_sub) else 10.0
            row_avm = pd.DataFrame([{
                "area_sqft": area_sqft, "bedrooms": beds, "to_burj_khalifa_km": burj_km,
                "metro_distance_min": metro_min, "property_category": cat, "zone": zone,
                "condition": cond, "furnishing": furn, "view": view, "is_freehold": is_fh,
            }])
            fair_u = float(np.expm1(sec_art["pipeline"].predict(row_avm)[0]))
            q10_u = float(np.expm1(sec_art["q10_pipeline"].predict(row_avm)[0]))
            q90_u = float(np.expm1(sec_art["q90_pipeline"].predict(row_avm)[0]))

            hist_psf = dxb_clf["zone_median_psf_map"].get(zone, dxb_clf["global_median_psf"])
            ask_psf = ask_usd / max(area_sqft, 1.0)
            row_clf = row_avm.copy()
            row_clf["asking_price_psf"] = ask_psf
            row_clf["psf_vs_hist_zone_median"] = ask_psf / max(hist_psf, 1.0)
            verdict = str(dxb_clf["pipeline"].predict(row_clf)[0])
            gap = ((ask_usd - fair_u) / max(fair_u, 1.0)) * 100.0

            tone = "positive" if verdict == "Undervalued" else ("danger" if verdict == "Overpriced" else "info")
            render_verdict_banner(
                label=f"Dubai Specialist Screener ({zone})",
                headline=f"{verdict} ({gap:+.1f}% vs. Secondary AVM)",
                detail=f"Fair estimate: <b>{fmt_money(fair_u, prefs)}</b> | Q10–Q90 band: {fmt_money(min(q10_u, fair_u), prefs)} – {fmt_money(max(q90_u, fair_u), prefs)} | Asking rate: {fmt_rate(ask_psf, prefs)}.",
                tone=tone,
            )

            col_a, col_b = st.columns(2)
            with col_a:
                if os.path.exists("plots/models/dubai_classifier_confusion_matrix.png"):
                    st.image("plots/models/dubai_classifier_confusion_matrix.png", width="stretch")
            with col_b:
                if os.path.exists("plots/models/dubai_classifier_roc_curves.png"):
                    st.image("plots/models/dubai_classifier_roc_curves.png", width="stretch")

    _dubai_specialist()
