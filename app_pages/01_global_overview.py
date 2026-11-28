"""Page 1: Global Market Arena — 5-City Cross-Border Overview (DXB, SGP, LON, NYC, JKT)."""

from __future__ import annotations
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.i18n import tr
from utils.ui_helpers import (
    CITY_COLORS,
    fmt_money,
    fmt_rate,
    get_display_prefs,
    get_theme_tokens,
    load_global_canonical,
    load_global_monthly_index,
    load_metrics_ledger,
    load_sg_rental_yields,
    render_csv_download,
    render_page_header,
    style_plotly,
)

prefs = get_display_prefs()
tk = get_theme_tokens()
gdf = load_global_canonical()
monthly = load_global_monthly_index()
sg_yields = load_sg_rental_yields()
metrics = load_metrics_ledger()

render_page_header(
    title=tr("Global Market Arena", "Arena Pasar Properti Global"),
    subtitle=tr(
        "Cross-border residential intelligence comparing official government deeds and open market listings across Dubai, Singapore, London, New York City, and Jakarta.",
        "Analitik properti residensial lintas negara yang membandingkan akta transaksi resmi pemerintah dan listing pasar terbuka di Dubai, Singapura, London, New York City, dan Jakarta.",
    ),
    context_note=tr(
        f"Displaying figures in <b>{prefs['currency']}</b> per <b>{prefs['unit']}</b> "
        f"(ECB FX snapshot {prefs['fx_as_of']}). Official deed registries (Singapore, NYC, London) "
        "reflect settled transactions; Dubai and Jakarta reflect open asking listings.",
        f"Menampilkan nilai dalam <b>{prefs['currency']}</b> per <b>{prefs['unit']}</b> "
        f"(kurs ECB {prefs['fx_as_of']}). Registri pemerintah (Singapura, NYC, London) mencerminkan akta transaksi selesai; "
        "Dubai dan Jakarta mencerminkan harga penawaran pasar terbuka.",
    ),
)

g_avm = metrics.get("global_5city_avm", {})
g_clf = metrics.get("global_deal_classifier", {})
g_cl = metrics.get("global_district_clustering", {})

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric(tr("Canonical Records", "Catatan Kanonik"), f"{len(gdf):,}", tr("5 global hubs", "5 kota global"))
k2.metric(tr("Districts Mapped", "Distrik Terpetakan"), f"{gdf['district'].nunique():,}", tr(f"{g_cl.get('n_districts', 125)} clustered", f"{g_cl.get('n_districts', 125)} terklaster"))
k3.metric(tr("Global Deal Classifier", "Klasifikasi Deal Global"), f"{g_clf.get('accuracy', 0.927)*100:.1f}%", f"Macro F1 {g_clf.get('macro_f1', 0.924)*100:.1f}%")
k4.metric(tr("Global 5-City AVM", "AVM Global 5 Kota"), f"{g_avm.get('mdape', 0.129)*100:.1f}%", tr("Median Abs. Error", "Galat Absolut Median"))
k5.metric(tr("Official Deed Hubs", "Hub Akta Resmi"), tr("3 of 5", "3 dari 5"), tr("SGP, NYC, LON live", "SGP, NYC, LON live"))

st.divider()


@st.fragment
def _render_city_arena() -> None:
    all_codes = ["NYC", "DXB", "LON", "SGP", "JKT"]
    selected = st.multiselect(
        tr("Filter market hubs", "Filter kota pasar"),
        options=all_codes,
        default=all_codes,
        key="arena_hub_filter",
    )
    if not selected:
        st.info(tr("Select at least one market hub to display comparisons.", "Pilih minimal satu kota untuk menampilkan perbandingan."))
        return

    sub = gdf[gdf["city_code"].isin(selected)].copy()
    sub["price_disp"] = sub["price_usd"] * prefs["fx_mult"]

    col_map, col_box = st.columns([1.25, 1.0])

    with col_map:
        st.subheader(tr("Global hub footprint and median pricing", "Sebaran geografis & harga median 5 kota"))
        hub_geo = (
            sub.groupby(["city_code", "city", "country", "source_type"], as_index=False)
            .agg(
                lat=("lat", "median"),
                lon=("lon", "median"),
                median_usd=("price_usd", "median"),
                records=("record_id", "count"),
                districts=("district", "nunique"),
            )
        )
        hub_geo["Median Display"] = hub_geo["median_usd"].apply(lambda v: fmt_money(v, prefs, compact=True))
        fig_map = px.scatter_map(
            hub_geo,
            lat="lat",
            lon="lon",
            color="city_code",
            size="records",
            size_max=28,
            hover_name="city",
            hover_data={"Median Display": True, "districts": True, "source_type": True, "lat": False, "lon": False, "records": ":,"},
            color_discrete_map=CITY_COLORS,
            map_style=tk["map_style"],
            zoom=1.15,
            center={"lat": 24.0, "lon": 42.0},
        )
        fig_map.update_layout(margin=dict(l=0, r=0, t=10, b=0), height=390, showlegend=False, paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_map, width="stretch")

    with col_box:
        st.subheader(tr(f"Price distribution ({prefs['currency']}, log scale)", f"Distribusi harga ({prefs['currency']}, skala log)"))
        q01 = sub.groupby("city_code")["price_disp"].transform(lambda s: s.quantile(0.01))
        q99 = sub.groupby("city_code")["price_disp"].transform(lambda s: s.quantile(0.99))
        trimmed = sub[(sub["price_disp"] >= q01) & (sub["price_disp"] <= q99)]
        fig_box = px.box(
            trimmed,
            x="city_code",
            y="price_disp",
            color="city_code",
            category_orders={"city_code": [c for c in all_codes if c in selected]},
            color_discrete_map=CITY_COLORS,
            log_y=True,
            points=False,
        )
        fig_box.update_layout(showlegend=False, xaxis_title=tr("Hub", "Kota"), yaxis_title=f"{tr('Price', 'Harga')} ({prefs['currency']})")
        st.plotly_chart(style_plotly(fig_box, height=390), width="stretch")


_render_city_arena()

st.divider()

c_left, c_right = st.columns([1.0, 1.25])

with c_left:
    st.subheader(tr(f"Median price per {prefs['unit']}", f"Median harga per {prefs['unit']}"))
    psf_agg = (
        gdf.dropna(subset=["price_per_sqft_usd"])
        .groupby(["city_code", "city"], as_index=False)["price_per_sqft_usd"]
        .median()
        .sort_values("price_per_sqft_usd", ascending=True)
    )
    psf_agg["rate_disp"] = psf_agg["price_per_sqft_usd"] * prefs["rate_mult"]
    psf_agg["label"] = psf_agg["price_per_sqft_usd"].apply(lambda v: fmt_rate(v, prefs))

    fig_psf = px.bar(
        psf_agg, x="rate_disp", y="city", orientation="h",
        color="city_code", text="label", color_discrete_map=CITY_COLORS,
    )
    fig_psf.update_traces(textposition="outside")
    fig_psf.update_layout(showlegend=False, xaxis_title=prefs["rate_label"], yaxis_title="")
    fig_psf.update_xaxes(range=[0, psf_agg["rate_disp"].max() * 1.28])
    st.plotly_chart(style_plotly(fig_psf, height=350), width="stretch")
    st.caption(tr(
        "London (UK HM Land Registry) omits floor area in public deeds and is excluded rather than imputed.",
        "London (UK HM Land Registry) tidak mencantumkan luas lantai di akta publik sehingga dikecualikan tanpa imputasi paksa.",
    ))

with c_right:
    st.subheader(tr("Normalized monthly USD price momentum (Base = 100)", "Momentum indeks harga bulanan USD (Basis = 100)"))
    m_sub = monthly[monthly["date"] >= "2023-01-01"].sort_values(["city_code", "date"]).copy()
    fig_mom = go.Figure()
    for code, grp in m_sub.groupby("city_code"):
        if len(grp) < 4:
            continue
        base = grp["median_metric_usd"].iloc[0]
        fig_mom.add_trace(
            go.Scatter(
                x=grp["date"],
                y=(grp["median_metric_usd"] / base) * 100.0,
                mode="lines+markers" if len(grp) <= 12 else "lines",
                name=f"{code} ({len(grp)} mos)",
                line=dict(color=CITY_COLORS.get(code, "#334155"), width=2.4),
            )
        )
    fig_mom.add_hline(y=100, line_dash="dot", line_color="#94A3B8")
    fig_mom.update_layout(xaxis_title=tr("Date", "Tanggal"), yaxis_title=tr("Normalized USD Index (Start = 100)", "Indeks USD Ternormalisasi (Awal = 100)"))
    st.plotly_chart(style_plotly(fig_mom, height=350, legend_top=True), width="stretch")
    st.caption(tr(
        "Jakarta is a cross-sectional snapshot and is excluded from monthly time-series momentum.",
        "Jakarta merupakan snapshot cross-sectional sehingga tidak masuk pada deret waktu bulanan.",
    ))

st.subheader(tr("Cross-border market provenance and summary table", "Tabel ringkasan pasar & provenance sumber data"))
summary_df = (
    gdf.groupby(["city_code", "city", "country", "source_type"], as_index=False)
    .agg(
        Records=("record_id", "count"),
        Districts=("district", "nunique"),
        Median_USD=("price_usd", "median"),
        Median_PSF=("price_per_sqft_usd", "median"),
        Freehold_Pct=("tenure", lambda s: round((s == "Freehold").mean() * 100.0, 1)),
    )
    .sort_values("Median_USD", ascending=False)
    .reset_index(drop=True)
)
summary_df[f"Median ({prefs['currency']})"] = summary_df["Median_USD"].apply(lambda v: fmt_money(v, prefs))
summary_df[f"Median ({prefs['rate_label']})"] = summary_df["Median_PSF"].apply(lambda v: fmt_rate(v, prefs))
show_cols = ["city_code", "city", "country", "Records", "Districts", f"Median ({prefs['currency']})", f"Median ({prefs['rate_label']})", "Freehold_Pct", "source_type"]
st.dataframe(
    summary_df[show_cols].rename(columns={
        "city_code": tr("Code", "Kode"), "city": tr("City", "Kota"), "country": tr("Country", "Negara"),
        "Records": tr("Records", "Baris"), "Districts": tr("Districts", "Distrik"),
        "Freehold_Pct": "Freehold (%)", "source_type": tr("Data Provenance", "Sumber Data"),
    }),
    width="stretch",
    hide_index=True,
)
render_csv_download(summary_df, "khor_global_market_summary.csv", tr("Export 5-city summary CSV", "Unduh ringkasan 5 kota (CSV)"))
