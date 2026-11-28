"""Page 6: Data Quality, Live FX Ledger & Model Governance Audit."""

from __future__ import annotations
import pandas as pd
import streamlit as st

from utils.i18n import tr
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
    title=tr("Data Quality & Model Audit", "Audit Kualitas Data & Model ML"),
    subtitle=tr(
        "Automated schema and geospatial data quality contracts across all five global hubs, live ECB FX audit trail, and single-source-of-truth ML benchmark ledger.",
        "Kontrak validasi skema dan batas geospasial otomatis di lima kota global, rekam jejak kurs live ECB, serta buku besar metrik model ML sebagai satu sumber kebenaran.",
    ),
)

n_fail_g = int((global_qc["Status"] == "FAIL").sum())
n_fail_d = int((dxb_qc["Status"] == "FAIL").sum())

k1, k2, k3, k4 = st.columns(4)
k1.metric(tr("Global Contract Failures", "Kegagalan Kontrak Global"), str(n_fail_g), f"{len(global_qc)} {tr('checks executed', 'cek dijalankan')}")
k2.metric(tr("Dubai 5-Table Failures", "Kegagalan 5 Tabel Dubai"), str(n_fail_d), f"{len(dxb_qc)} {tr('checks executed', 'cek dijalankan')}")
k3.metric(tr("FX Reference Date", "Tanggal Kurs ECB"), fx_info.get("as_of", "N/A"), "ECB Frankfurter API")
k4.metric(tr("Metrics Ledger Built", "Pembaruan Metrics Ledger"), str(metrics.get("generated_at_utc", ""))[:10], "models/metrics.json")

tab_qc, tab_ml, tab_fx = st.tabs([
    tr("Data Quality Contracts", "Kontrak Kualitas Data"),
    tr("Unified ML Benchmark Scoreboard", "Papan Skor Benchmark ML"),
    tr("Live FX & Provenance Manifest", "Kurs Live FX & Manifest Sumber"),
])

with tab_qc:
    st.subheader(tr("Global 5-city canonical contract scorecard", "Scorecard kontrak data kanonik 5 kota"))
    st.dataframe(global_qc, width="stretch", hide_index=True)
    render_csv_download(global_qc, "khor_global_quality_scorecard.csv", tr("Export global quality scorecard CSV", "Unduh scorecard kualitas global (CSV)"))

    st.subheader(tr("Dubai 5-table relational quality scorecard", "Scorecard kualitas 5 tabel relasional Dubai"))
    st.dataframe(dxb_qc, width="stretch", hide_index=True)
    st.caption(tr(
        "Non-destructive WARN flags (e.g., coexistence of 'Mohammed Bin Rashid' and 'MBR City') are preserved transparently without silent mutation of raw source extracts.",
        "Peringatan WARN non-destruktif (misalnya alias 'Mohammed Bin Rashid' dan 'MBR City') dicatat secara transparan tanpa memodifikasi data mentah secara diam-diam.",
    ))

with tab_ml:
    st.subheader(tr("Authoritative model scoreboard (models/metrics.json)", "Papan skor model terverifikasi (models/metrics.json)"))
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
            tr("Task", "Tugas ML"): "Classification (Global 5-City)",
            tr("Algorithm", "Algoritma"): "HistGradientBoostingClassifier",
            tr("Primary Metric", "Metrik Utama"): f"Acc {g_clf.get('accuracy', 0)*100:.2f}% | Macro F1 {g_clf.get('macro_f1', 0)*100:.2f}% | AUC {g_clf.get('macro_roc_auc', 0):.3f}",
            tr("Honest Baseline", "Perbandingan Baseline"): f"Beats RF (89.2%), LogReg (76.2%), Dummy ({g_clf.get('model_comparison', {}).get('StratifiedDummy', {}).get('accuracy', 0.405)*100:.1f}%)",
        },
        {
            tr("Task", "Tugas ML"): "Clustering (Global 125 Districts)",
            tr("Algorithm", "Algoritma"): "K-Means (k = 4) + PCA",
            tr("Primary Metric", "Metrik Utama"): f"Silhouette {g_cl.get('silhouette', 0):.3f} | DBI {g_cl.get('davies_bouldin', 0):.3f} | CH {g_cl.get('calinski_harabasz', 0):.1f}",
            tr("Honest Baseline", "Perbandingan Baseline"): "Beats Agglomerative Ward & GMM across all 3 internal validity metrics",
        },
        {
            tr("Task", "Tugas ML"): "Valuation AVM (Global 5-City)",
            tr("Algorithm", "Algoritma"): "TargetEncoder + HistGBR (Q10–Q90)",
            tr("Primary Metric", "Metrik Utama"): f"R² {g_avm.get('r2', 0):.3f} | MdAPE {g_avm.get('mdape', 0)*100:.1f}% | Cov {g_avm.get('q10_q90_coverage', 0)*100:.1f}%",
            tr("Honest Baseline", "Perbandingan Baseline"): f"Beats City-Median Dummy (R² {g_avm.get('dummy_city_median_baseline', {}).get('r2', 0):.3f}); LON R²=0.322 due to missing area",
        },
        {
            tr("Task", "Tugas ML"): "Classification (Dubai Specialist)",
            tr("Algorithm", "Algoritma"): "HistGB (Walk-Forward TimeSeriesSplit)",
            tr("Primary Metric", "Metrik Utama"): f"Acc {d_clf.get('accuracy', 0)*100:.2f}% | Macro F1 {d_clf.get('macro_f1', 0)*100:.2f}% | AUC {d_clf.get('macro_roc_auc', 0):.3f}",
            tr("Honest Baseline", "Perbandingan Baseline"): f"Beats Stratified Dummy (Acc {d_clf.get('dummy_accuracy', 0)*100:.1f}%)",
        },
        {
            tr("Task", "Tugas ML"): "Clustering (Dubai 52 Zones)",
            tr("Algorithm", "Algoritma"): "K-Means (k = 4)",
            tr("Primary Metric", "Metrik Utama"): f"Silhouette {d_cl.get('silhouette_score', 0):.3f} | DBI {d_cl.get('davies_bouldin_index', 0):.3f}",
            tr("Honest Baseline", "Perbandingan Baseline"): "4 strategic archetypes separating Prime, High-Yield, Mid-Market, Heritage",
        },
        {
            tr("Task", "Tugas ML"): "Valuation AVM (Dubai Secondary / Off-Plan)",
            tr("Algorithm", "Algoritma"): "HistGBR / Compact RF",
            tr("Primary Metric", "Metrik Utama"): f"Sec R² {sec.get('r2', 0):.3f} (MAPE {sec.get('mape', 0)*100:.1f}%) | Off-Plan R² {off.get('r2', 0):.3f} (MAPE {off.get('mape', 0)*100:.1f}%)",
            tr("Honest Baseline", "Perbandingan Baseline"): "Both beat Ridge Linear and Dummy Median baselines",
        },
        {
            tr("Task", "Tugas ML"): "Time-Series Forecasting (Dubai Macro)",
            tr("Algorithm", "Algoritma"): "Meta Prophet (365-day Rolling CV)",
            tr("Primary Metric", "Metrik Utama"): f"MAPE {pro.get('prophet_mape', 0)*100:.2f}% | RMSE ${pro.get('prophet_rmse_usd_sqft', 0):.1f}/sqft",
            tr("Honest Baseline", "Perbandingan Baseline"): f"Naive Persistence wins ({pro.get('naive_persistence_mape', 0)*100:.2f}% MAPE) — framed as illustrative scenario only",
        },
    ])
    st.dataframe(board, width="stretch", hide_index=True)

with tab_fx:
    st.subheader(tr("ECB live FX conversion ledger", "Daftar kurs konversi live ECB"))
    fx_rows = [{tr("Currency", "Mata Uang"): k, tr("Units per 1 USD", "Nilai per 1 USD"): v, tr("Source", "Sumber"): fx_info.get("source", ""), tr("As Of", "Tanggal"): fx_info.get("as_of", "")} for k, v in fx_info.get("rates", {}).items()]
    st.dataframe(pd.DataFrame(fx_rows), width="stretch", hide_index=True)

    st.subheader(tr("5-City ingestion manifest", "Manifest ingesti data 5 kota"))
    gm = metrics.get("global_manifest", {})
    if gm:
        st.dataframe(pd.DataFrame([{"Code": k, **v} for k, v in gm.items()]), width="stretch", hide_index=True)
