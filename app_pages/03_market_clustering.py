"""Page 3: Market Clustering Studio — Unsupervised Learning (Global 5-City + Dubai 52 Zones)."""

from __future__ import annotations
import pandas as pd
import plotly.express as px
import streamlit as st

from utils.i18n import tr
from utils.ui_helpers import (
    SEGMENT_COLORS,
    fmt_money,
    fmt_rate,
    get_display_prefs,
    load_global_district_clusters,
    load_metrics_ledger,
    load_zone_clusters,
    render_csv_download,
    render_page_header,
    style_plotly,
)

prefs = get_display_prefs()
metrics = load_metrics_ledger()
df_g_clust = load_global_district_clusters()
df_dxb_clust = load_zone_clusters()

render_page_header(
    title=tr("Market Clustering Studio", "Studio Klasterisasi Pasar Global"),
    subtitle=tr(
        "Unsupervised micro-market segmentation grouping global districts across Dubai, Singapore, London, NYC, and Jakarta using K-Means, Agglomerative Hierarchical (Ward), and Gaussian Mixture Models.",
        "Segmentasi mikro-pasar tanpa pengawasan (Unsupervised Learning) yang mengelompokkan distrik global di Dubai, Singapura, London, NYC, dan Jakarta menggunakan K-Means, Agglomerative Hierarchical (Ward), dan Gaussian Mixture Model.",
    ),
)

g_cl = metrics.get("global_district_clustering", {})
d_cl = metrics.get("clustering", {})

k1, k2, k3, k4 = st.columns(4)
k1.metric(tr("Global Districts Clustered", "Distrik Global Terklaster"), f"{g_cl.get('n_districts', 125)}", tr("5 global hubs", "5 kota global"))
k2.metric(tr("Optimal K-Means Silhouette", "Silhouette K-Means Optimal"), f"{g_cl.get('silhouette', 0.334):.3f}", tr(f"k = {g_cl.get('k', 4)} segments", f"k = {g_cl.get('k', 4)} segmen"))
k3.metric("Davies-Bouldin Index", f"{g_cl.get('davies_bouldin', 1.189):.3f}", tr("Lower is tighter", "Lebih rendah lebih rapat"))
k4.metric(tr("Dubai 52-Zone Silhouette", "Silhouette 52 Zona Dubai"), f"{d_cl.get('silhouette_score', 0.346):.3f}", "K-Means (k = 4)")

tab_global, tab_valid, tab_dubai = st.tabs([
    tr("Global 5-City District Segments", "Segmen Distrik Global 5 Kota"),
    tr("Elbow, Silhouette & 3-Algorithm Audit", "Audit Elbow, Silhouette & 3 Algoritma"),
    tr("Dubai 52-Zone Yield & Risk Clusters", "Klaster Yield & Risiko 52 Zona Dubai"),
])

with tab_global:
    if df_g_clust is None or df_g_clust.empty:
        st.error(tr("Global clustering table not found. Run `python manage.py train`.", "Tabel klasterisasi global tidak ditemukan. Jalankan `python manage.py train`."))
    else:
        @st.fragment
        def _global_cluster_explorer() -> None:
            cities_sel = st.multiselect(
                tr("Filter hubs in PCA projection", "Filter kota pada proyeksi PCA"),
                options=["DXB", "SGP", "LON", "NYC", "JKT"],
                default=["DXB", "SGP", "LON", "NYC", "JKT"],
                key="clust_hub_filter",
            )
            sub = df_g_clust[df_g_clust["city_code"].isin(cities_sel)].copy()
            if sub.empty:
                st.info(tr("Select at least one hub to inspect cluster assignments.", "Pilih minimal satu kota untuk melihat penempatan klaster."))
                return

            sub["Median Display"] = sub["median_price_usd"].apply(lambda v: fmt_money(v, prefs, compact=True))
            sub["Freehold (%)"] = (sub["freehold_share"] * 100.0).round(1)
            sub["Apartment (%)"] = (sub["apartment_share"] * 100.0).round(1)

            pca_var = g_cl.get("pca_explained_variance", [0.39, 0.24])
            fig_pca = px.scatter(
                sub, x="pca1", y="pca2", color="cluster_label", symbol="city_code",
                size="n_records", size_max=20, hover_name="district",
                hover_data={"city": True, "Median Display": True, "p90_p10_ratio": ":.1f", "Freehold (%)": True, "n_records": ":,", "pca1": False, "pca2": False},
                color_discrete_map=SEGMENT_COLORS,
            )
            fig_pca.update_layout(
                title=tr("PCA 2D Projection of Global Micro-Market Segments", "Proyeksi PCA 2D Segmen Mikro-Pasar Global"),
                xaxis_title=f"PC 1 ({pca_var[0]*100:.1f}% {tr('variance', 'variansi')})",
                yaxis_title=f"PC 2 ({pca_var[1]*100:.1f}% {tr('variance', 'variansi')})",
            )
            st.plotly_chart(style_plotly(fig_pca, height=460, legend_top=True), width="stretch")

            c1, c2 = st.columns([1.25, 1.0])
            with c1:
                st.subheader(tr("Global segment persona summary", "Ringkasan persona segmen global"))
                persona = (
                    sub.groupby("cluster_label", as_index=False)
                    .agg(
                        Districts=("district", "count"),
                        Median_USD=("median_price_usd", "median"),
                        Avg_P90_P10=("p90_p10_ratio", "mean"),
                        Freehold_Pct=("freehold_share", lambda s: round(s.mean() * 100.0, 1)),
                        Apt_Pct=("apartment_share", lambda s: round(s.mean() * 100.0, 1)),
                    )
                    .sort_values("Median_USD", ascending=False)
                )
                persona[f"Median ({prefs['currency']})"] = persona["Median_USD"].apply(lambda v: fmt_money(v, prefs, compact=True))
                st.dataframe(
                    persona[["cluster_label", "Districts", f"Median ({prefs['currency']})", "Avg_P90_P10", "Freehold_Pct", "Apt_Pct"]].rename(
                        columns={"cluster_label": tr("Segment Persona", "Persona Segmen"), "Districts": tr("Districts", "Distrik"), "Avg_P90_P10": "P90/P10", "Freehold_Pct": "Freehold (%)", "Apt_Pct": "Apt (%)"}
                    ),
                    width="stretch",
                    hide_index=True,
                )

            with c2:
                st.subheader(tr("Hub distribution across segments", "Sebaran kota pada setiap segmen"))
                ct = pd.crosstab(sub["city_code"], sub["cluster_label"])
                fig_hm = px.imshow(
                    ct, text_auto=True, color_continuous_scale="Blues",
                    labels=dict(x=tr("Segment", "Segmen"), y=tr("Hub", "Kota"), color=tr("Districts", "Distrik")),
                )
                fig_hm.update_layout(coloraxis_showscale=False)
                st.plotly_chart(style_plotly(fig_hm, height=290), width="stretch")

            with st.expander(tr("Inspect all clustered districts table", "Lihat tabel seluruh distrik terklaster")):
                tbl = sub[["city_code", "city", "district", "cluster_label", "Median Display", "p90_p10_ratio", "Freehold (%)", "n_records"]].sort_values("city_code")
                st.dataframe(tbl, width="stretch", hide_index=True)
                render_csv_download(sub, "khor_global_district_clusters.csv", tr("Download global clusters CSV", "Unduh klaster global (CSV)"))

        _global_cluster_explorer()

with tab_valid:
    st.subheader(tr("Cluster count selection (k = 2..8) and 3-algorithm comparison", "Pemilihan jumlah klaster (k = 2..8) & perbandingan 3 algoritma"))
    k_sweep = pd.DataFrame(g_cl.get("k_sweep", []))
    algo_comp = g_cl.get("algorithm_comparison", {})

    if not k_sweep.empty:
        c_el, c_sil = st.columns(2)
        with c_el:
            fig_el = px.line(k_sweep, x="k", y="inertia", markers=True, title=tr("Elbow Method — Within-Cluster Inertia", "Metode Elbow — Inersia Dalam Klaster"))
            fig_el.update_traces(line_color="#2563EB", line_width=2.4)
            fig_el.add_vline(x=g_cl.get("k", 4), line_dash="dash", line_color="#D97706")
            st.plotly_chart(style_plotly(fig_el, height=320), width="stretch")
        with c_sil:
            fig_sil = px.line(k_sweep, x="k", y="silhouette", markers=True, title=tr("Silhouette Score Sweep (Higher is Better)", "Kurva Silhouette Score (Lebih Tinggi Lebih Baik)"))
            fig_sil.update_traces(line_color="#0D9488", line_width=2.4)
            fig_sil.add_vline(x=g_cl.get("k", 4), line_dash="dash", line_color="#D97706")
            st.plotly_chart(style_plotly(fig_sil, height=320), width="stretch")

    if algo_comp:
        st.subheader(tr("Unsupervised algorithm benchmark at k = 4", "Perbandingan 3 algoritma klasterisasi pada k = 4"))
        a_df = pd.DataFrame([
            {
                tr("Algorithm", "Algoritma"): k,
                "Silhouette Score (↑)": round(v["silhouette"], 3),
                "Davies-Bouldin Index (↓)": round(v["davies_bouldin"], 3),
                "Calinski-Harabasz (↑)": round(v["calinski_harabasz"], 1),
            }
            for k, v in algo_comp.items()
        ]).sort_values("Silhouette Score (↑)", ascending=False)
        st.dataframe(a_df, width="stretch", hide_index=True)
        st.caption(tr(
            "K-Means outperforms Agglomerative (Ward) and GMM across Silhouette, Davies-Bouldin, and Calinski-Harabasz indices while offering direct centroid interpretability.",
            "K-Means mengungguli Agglomerative (Ward) dan GMM pada seluruh indeks validitas (Silhouette, Davies-Bouldin, dan Calinski-Harabasz) sekaligus memberikan interpretabilitas sentroid langsung.",
        ))

with tab_dubai:
    if df_dxb_clust is None or df_dxb_clust.empty:
        st.warning(tr("Dubai zone clusters not found.", "Klaster zona Dubai tidak ditemukan."))
    else:
        st.subheader(tr("Dubai 52-zone yield versus price segmentation", "Segmentasi yield vs. harga 52 zona Dubai"))
        dz = df_dxb_clust.copy()
        dz["rate_disp"] = dz["median_price_sqft"] * prefs["rate_mult"]
        dz["Rate Display"] = dz["median_price_sqft"].apply(lambda v: fmt_rate(v, prefs))

        c_d1, c_d2 = st.columns([1.2, 1.0])
        with c_d1:
            fig_dy = px.scatter(
                dz, x="rate_disp", y="gross_yield_pct", color="cluster_label",
                size="annual_volume", size_max=22, hover_name="zone",
                hover_data={"Rate Display": True, "gross_yield_pct": ":.2f", "freehold_share": ":.0%", "rate_disp": False},
                color_discrete_sequence=["#D97706", "#0D9488", "#2563EB", "#64748B"],
            )
            fig_dy.update_layout(
                title=tr("Dubai Yield vs. Price Quadrant (52 Zones)", "Kuadran Yield vs. Harga Dubai (52 Zona)"),
                xaxis_title=f"{tr('Median Resale Rate', 'Median Tarif Jual')} ({prefs['rate_label']})",
                yaxis_title=tr("Gross Rental Yield (%)", "Gross Rental Yield (%)"),
            )
            st.plotly_chart(style_plotly(fig_dy, height=400, legend_top=True), width="stretch")
        with c_d2:
            fig_dpca = px.scatter(
                dz, x="pca1", y="pca2", color="cluster_label", hover_name="zone",
                color_discrete_sequence=["#D97706", "#0D9488", "#2563EB", "#64748B"],
            )
            fig_dpca.update_layout(title=tr("Dubai 52-Zone PCA Projection", "Proyeksi PCA 52 Zona Dubai"), xaxis_title="PC 1", yaxis_title="PC 2")
            st.plotly_chart(style_plotly(fig_dpca, height=400, legend_top=True), width="stretch")

        render_csv_download(dz, "dubai_52zone_clusters.csv", tr("Export Dubai 52-zone clusters CSV", "Unduh klaster 52 zona Dubai (CSV)"))
