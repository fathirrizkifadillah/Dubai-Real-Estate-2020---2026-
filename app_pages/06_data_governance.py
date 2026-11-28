"""Page 6: Data Quality, Live FX Ledger & Model Governance Audit."""

from __future__ import annotations
import pandas as pd
import streamlit as st

from utils.ui_helpers import (
    cached_data_quality_scorecard,
    cached_global_quality_scorecard,
    load_fx_rates,
    load_metrics_ledger,
    render_csv_download,
    render_page_header,
)

metrics = load_metrics_ledger()
fx_info = load_fx_rates()
global_qc = cached_global_quality_scorecard()
dxb_qc = cached_data_quality_scorecard()

render_page_header(
    title="Data Quality & Model Audit",
    subtitle="Automated schema and geospatial data quality contracts across all five global hubs, live ECB FX audit trail, and single-source-of-truth ML benchmark ledger.",
)

n_fail_g = int((global_qc["Status"] == "FAIL").sum())
n_fail_d = int((dxb_qc["Status"] == "FAIL").sum())

k1, k2, k3, k4 = st.columns(4)
k1.metric("Global Contract Failures", str(n_fail_g), f"{len(global_qc)} checks executed")
k2.metric("Dubai 5-Table Failures", str(n_fail_d), f"{len(dxb_qc)} checks executed")
k3.metric("FX Reference Date", fx_info.get("as_of", "N/A"), "ECB Frankfurter API")
k4.metric("Metrics Ledger Built", str(metrics.get("generated_at_utc", ""))[:10], "models/metrics.json")

tab_qc, tab_ml, tab_fx = st.tabs([
    "Data Quality Contracts",
    "Unified ML Benchmark Scoreboard",
    "Live FX & Provenance Manifest",
])

with tab_qc:
    st.subheader("Global 5-city canonical contract scorecard")
    st.dataframe(global_qc, width="stretch", hide_index=True)
    render_csv_download(global_qc, "khor_global_quality_scorecard.csv", "Export global quality scorecard CSV")

    st.subheader("Dubai 5-table relational quality scorecard")
    st.dataframe(dxb_qc, width="stretch", hide_index=True)
    st.caption("Non-destructive WARN flags (e.g., coexistence of 'Mohammed Bin Rashid' and 'MBR City') are preserved transparently without silent mutation of raw source extracts.")

with tab_ml:
    st.subheader("Authoritative model scoreboard (models/metrics.json)")
    g_avm = metrics.get("global_5city_avm", {})
    g_clf = metrics.get("global_deal_classifier", {})
    g_cl = metrics.get("global_district_clustering", {})
    sec = metrics.get("secondary_avm", {})
    off = metrics.get("offplan_avm", {})
    d_clf = metrics.get("deal_classifier", {})
    d_cl = metrics.get("clustering", {})
    pro = metrics.get("prophet_cv", {})

    board = pd.DataFrame([
        {
            "Task": "Classification (Global 5-City)",
            "Algorithm": "HistGradientBoostingClassifier",
            "Primary Metric": f"Acc {g_clf.get('accuracy', 0)*100:.2f}% | Macro F1 {g_clf.get('macro_f1', 0)*100:.2f}% | AUC {g_clf.get('macro_roc_auc', 0):.3f}",
            "Honest Baseline": f"Beats RF (89.2%), LogReg (76.2%), Dummy ({g_clf.get('model_comparison', {}).get('StratifiedDummy', {}).get('accuracy', 0.405)*100:.1f}%)",
        },
        {
            "Task": "Clustering (Global ~124 Districts)",
            "Algorithm": "K-Means (k = 4) + PCA",
            "Primary Metric": f"Silhouette {g_cl.get('silhouette', 0):.3f} | DBI {g_cl.get('davies_bouldin', 0):.3f} | CH {g_cl.get('calinski_harabasz', 0):.1f}",
            "Honest Baseline": "Beats Agglomerative Ward & GMM across all 3 internal validity metrics",
        },
        {
            "Task": "Valuation AVM (Global 5-City)",
            "Algorithm": "TargetEncoder + HistGBR (Q10–Q90)",
            "Primary Metric": f"R² {g_avm.get('r2', 0):.3f} | MdAPE {g_avm.get('mdape', 0)*100:.1f}% | Cov {g_avm.get('q10_q90_coverage', 0)*100:.1f}%",
            "Honest Baseline": f"Beats City-Median Dummy (R² {g_avm.get('dummy_city_median_baseline', {}).get('r2', 0):.3f}); LON R²=0.322 due to missing area",
        },
        {
            "Task": "Classification (Dubai Specialist)",
            "Algorithm": "HistGB (Walk-Forward TimeSeriesSplit)",
            "Primary Metric": f"Acc {d_clf.get('accuracy', 0)*100:.2f}% | Macro F1 {d_clf.get('macro_f1', 0)*100:.2f}% | AUC {d_clf.get('macro_roc_auc', 0):.3f}",
            "Honest Baseline": f"Beats Stratified Dummy (Acc {d_clf.get('dummy_accuracy', 0)*100:.1f}%)",
        },
        {
            "Task": "Clustering (Dubai 52 Zones)",
            "Algorithm": "K-Means (k = 4)",
            "Primary Metric": f"Silhouette {d_cl.get('silhouette_score', 0):.3f} | DBI {d_cl.get('davies_bouldin_index', 0):.3f}",
            "Honest Baseline": "4 strategic archetypes separating Prime, High-Yield, Mid-Market, Heritage",
        },
        {
            "Task": "Valuation AVM (Dubai Secondary / Off-Plan)",
            "Algorithm": "HistGBR / Compact RF",
            "Primary Metric": f"Sec R² {sec.get('r2', 0):.3f} (MAPE {sec.get('mape', 0)*100:.1f}%) | Off-Plan R² {off.get('r2', 0):.3f} (MAPE {off.get('mape', 0)*100:.1f}%)",
            "Honest Baseline": "Both beat Ridge Linear and Dummy Median baselines",
        },
        {
            "Task": "Time-Series Forecasting (Dubai Macro)",
            "Algorithm": "Meta Prophet (365-day Rolling CV)",
            "Primary Metric": f"MAPE {pro.get('prophet_mape', 0)*100:.2f}% | RMSE ${pro.get('prophet_rmse_usd_sqft', 0):.1f}/sqft",
            "Honest Baseline": f"Naive Persistence wins ({pro.get('naive_persistence_mape', 0)*100:.2f}% MAPE) — framed as illustrative scenario only",
        },
    ])
    st.dataframe(board, width="stretch", hide_index=True)

with tab_fx:
    st.subheader("ECB live FX conversion ledger")
    fx_rows = [{"Currency": k, "Units per 1 USD": v, "Source": fx_info.get("source", ""), "As Of": fx_info.get("as_of", "")} for k, v in fx_info.get("rates", {}).items()]
    st.dataframe(pd.DataFrame(fx_rows), width="stretch", hide_index=True)

    st.subheader("5-City ingestion manifest")
    gm = metrics.get("global_manifest", {})
    if gm:
        st.dataframe(pd.DataFrame([{"Code": k, **v} for k, v in gm.items()]), width="stretch", hide_index=True)
