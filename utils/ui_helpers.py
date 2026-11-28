"""
Shared Data Loading, Resource Caching, Multi-Currency FX Formatting,
and Architectural Light Blueprint UI Helpers for KHOR GLOBAL.
"""

from __future__ import annotations
import json
import os
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import analytics_core as core
import data_validation as dv

CURRENCY_SYMBOLS: dict[str, str] = {
    "USD": "$",
    "AED": "AED ",
    "SGD": "S$",
    "GBP": "£",
    "IDR": "Rp ",
}

CITY_COLORS: dict[str, str] = {
    "DXB": "#B45309",
    "SGP": "#0F766E",
    "LON": "#1D4ED8",
    "NYC": "#6D28D9",
    "JKT": "#C2410C",
}

SEGMENT_COLORS: dict[str, str] = {
    "Segment A: Global Prime & Ultra-Luxury Freehold": "#B45309",
    "Segment B: Regulated Leasehold & Urban Flat Hubs": "#0F766E",
    "Segment C: Core Metropolitan Freehold & Mixed Hubs": "#1D4ED8",
    "Segment D: Accessible & Emerging Commuter Belts": "#C2410C",
}


# ----------------- CACHED DATA LOADERS -----------------
@st.cache_data(ttl=3600, show_spinner=False)
def load_fx_rates(path: str = "data/fx_rates.json") -> dict:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "source": "Fallback Reference Rates",
        "as_of": "2026-11-26",
        "rates": {"USD": 1.0, "AED": core.AED_PEG, "SGD": 1.29, "GBP": 0.76, "IDR": 18_394.0},
    }


@st.cache_data(ttl=3600, show_spinner=False)
def load_global_canonical(path: str = "data/global_canonical.csv.gz") -> pd.DataFrame:
    if not os.path.exists(path):
        from data_connectors.global_etl import run_global_etl
        run_global_etl()
    df = pd.read_csv(path)
    df["date_dt"] = pd.to_datetime(df["date"], errors="coerce")
    return df


@st.cache_data(ttl=3600, show_spinner=False)
def load_global_monthly_index(path: str = "data/global_monthly_index.csv") -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame(columns=["date", "median_metric_usd", "city", "city_code", "metric_type"])
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df.dropna(subset=["date", "median_metric_usd"])


@st.cache_data(ttl=3600, show_spinner=False)
def load_sg_rental_yields(path: str = "data/sg_rental_yields.csv") -> pd.DataFrame:
    return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()


@st.cache_data(ttl=3600, show_spinner=False)
def load_jakarta_raw() -> pd.DataFrame:
    cache_dir = os.path.expanduser(r"~/.cache/kagglehub/datasets/nafisbarizki/daftar-harga-rumah-jabodetabek/versions/1")
    if os.path.exists(cache_dir):
        p = Path(cache_dir)
    else:
        import kagglehub
        p = Path(kagglehub.dataset_download("nafisbarizki/daftar-harga-rumah-jabodetabek"))
    csv_files = list(p.glob("*.csv"))
    return pd.read_csv(csv_files[0]) if csv_files else pd.DataFrame()


@st.cache_data(ttl=3600, show_spinner=False)
def load_market_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cache_dir = os.path.expanduser(
        r"~/.cache/kagglehub/datasets/sergionefedov/dubai-real-estate-sales-and-rentals-20202026/versions/2"
    )
    if os.path.exists(cache_dir):
        path = cache_dir
    else:
        import kagglehub
        path = kagglehub.dataset_download("sergionefedov/dubai-real-estate-sales-and-rentals-20202026")

    area_prices = pd.read_csv(os.path.join(path, "area_prices_monthly.csv"))
    metro_stations = pd.read_csv(os.path.join(path, "metro_stations.csv"))
    offplan = pd.read_csv(os.path.join(path, "off_plan.csv"))
    rentals = pd.read_csv(os.path.join(path, "rentals.csv"))
    secondary = pd.read_csv(os.path.join(path, "secondary_sales.csv"))

    area_prices["date"] = pd.to_datetime(area_prices["year_month"], errors="coerce")
    for df_t in (offplan, rentals, secondary):
        df_t["date_listed"] = pd.to_datetime(df_t["date_listed"], errors="coerce")
    return area_prices, metro_stations, offplan, rentals, secondary


@st.cache_resource(show_spinner=False)
def load_model_artifact(path: str):
    return joblib.load(path) if os.path.exists(path) else None


@st.cache_data(ttl=3600, show_spinner=False)
def load_metrics_ledger(path: str = "models/metrics.json") -> dict:
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(ttl=3600, show_spinner=False)
def load_zone_clusters(path: str = "models/zone_clusters.csv") -> pd.DataFrame | None:
    return pd.read_csv(path) if os.path.exists(path) else None


@st.cache_data(ttl=3600, show_spinner=False)
def load_global_district_clusters(path: str = "models/global_district_clusters.csv") -> pd.DataFrame | None:
    return pd.read_csv(path) if os.path.exists(path) else None


@st.cache_data(ttl=3600, show_spinner=False)
def cached_moran_i(df_sec: pd.DataFrame) -> dict:
    return core.compute_spatial_moran_i(df_sec, value_col="price_per_sqft_usd", group_col="zone", n_permutations=999)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_hedonic_ols(df_sec: pd.DataFrame, df_rent: pd.DataFrame) -> dict:
    enriched = core.engineer_secondary_features(df_sec, df_rentals=df_rent)
    return core.run_hedonic_price_decomposition(enriched, sample_size=10000, random_state=42)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_developer_ols(df_off: pd.DataFrame) -> dict:
    return core.run_developer_tier_hedonic_ols(df_off)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_city_econometrics(city_code: str) -> dict:
    gdf = load_global_canonical()
    if city_code == "JKT":
        return core.run_jakarta_hedonic_ols(load_jakarta_raw())
    if city_code == "SGP":
        return core.run_singapore_lease_decay_ols(gdf[gdf["city_code"] == "SGP"])
    if city_code == "LON":
        return core.run_london_stratified_ols(gdf[gdf["city_code"] == "LON"])
    if city_code == "NYC":
        return core.run_nyc_vintage_ols(gdf[gdf["city_code"] == "NYC"])
    _, _, _, rentals, secondary = load_market_data()
    return cached_hedonic_ols(secondary, rentals)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_global_quality_scorecard() -> pd.DataFrame:
    return dv.validate_global_canonical(load_global_canonical())


@st.cache_data(ttl=3600, show_spinner=False)
def cached_data_quality_scorecard() -> pd.DataFrame:
    area_prices, metro_stations, offplan, rentals, secondary = load_market_data()
    return dv.validate_dataset_contracts({
        "secondary_sales": secondary, "off_plan": offplan, "rentals": rentals,
        "area_prices_monthly": area_prices, "metro_stations": metro_stations,
    })


@st.cache_data(ttl=3600, show_spinner=False)
def cached_markowitz(total_capital_usd: float, risk_free_pct: float, max_weight: float, hold_years: int) -> dict:
    area_prices, _, _, _, _ = load_market_data()
    return core.optimize_markowitz_portfolio(
        area_prices, total_capital_usd=total_capital_usd,
        risk_free_rate_pct=risk_free_pct, max_weight=max_weight, top_n_zones=10, target_hold_years=hold_years,
    )


@st.cache_data(ttl=3600, show_spinner=False)
def cached_global_markowitz(total_capital_usd: float, risk_free_pct: float, max_weight: float, hold_years: int, residency: str) -> dict:
    monthly = load_global_monthly_index()
    sg_y = load_sg_rental_yields()
    emp_yields: dict[str, float] = {}
    if not sg_y.empty:
        emp_yields["SGP"] = float(sg_y["gross_yield_pct"].median())
    try:
        area_prices, _, _, _, _ = load_market_data()
        recent = area_prices[area_prices["date"] >= "2024-01-01"]
        emp_yields["DXB"] = float((recent["rental_price_per_sqft_annual_usd"] / recent["secondary_price_per_sqft_usd"] * 100.0).median())
    except Exception:
        pass
    return core.optimize_global_markowitz_portfolio(
        monthly, total_capital_usd=total_capital_usd, risk_free_rate_pct=risk_free_pct,
        max_weight=max_weight, target_hold_years=hold_years, buyer_residency=residency, empirical_yields=emp_yields,
    )


# ----------------- MULTI-CURRENCY PREFERENCES & FORMATTING -----------------
def get_display_prefs() -> dict:
    currency = st.session_state.get("display_currency", "USD")
    unit = st.session_state.get("display_unit", "sqft")
    fx_data = load_fx_rates()
    rates = fx_data.get("rates", {})
    fx_mult = float(rates.get(currency, 1.0))
    sym = CURRENCY_SYMBOLS.get(currency, "$")
    to_m2 = unit == "m²"
    return {
        "currency": currency, "unit": unit, "to_aed": currency == "AED", "to_m2": to_m2,
        "fx_mult": fx_mult, "sym": sym, "fx_as_of": fx_data.get("as_of", "2026-11-26"),
        "rate_mult": fx_mult * (core.M2_TO_SQFT if to_m2 else 1.0),
        "rate_label": f"{currency}/{unit}",
    }


def fmt_money(usd_val: float | None, prefs: dict, compact: bool = False) -> str:
    if usd_val is None or pd.isna(usd_val):
        return "N/A"
    val = float(usd_val) * prefs["fx_mult"]
    sym = prefs["sym"]
    if prefs["currency"] == "IDR":
        if abs(val) >= 1_000_000_000:
            return f"Rp {val / 1_000_000_000:.2f}B"
        if abs(val) >= 1_000_000:
            return f"Rp {val / 1_000_000:.0f}M"
        return f"Rp {val:,.0f}"
    if compact:
        if abs(val) >= 1_000_000:
            return f"{sym}{val / 1_000_000:.2f}M"
        if abs(val) >= 1_000:
            return f"{sym}{val / 1_000:.0f}k"
    return f"{sym}{val:,.0f}"


def fmt_rate(usd_per_sqft: float | None, prefs: dict) -> str:
    if usd_per_sqft is None or pd.isna(usd_per_sqft):
        return "N/A"
    val = float(usd_per_sqft) * prefs["rate_mult"]
    sym, unit = prefs["sym"], prefs["unit"]
    if prefs["currency"] == "IDR":
        return f"Rp {val / 1_000_000:.1f}M/{unit}" if abs(val) >= 1_000_000 else f"Rp {val:,.0f}/{unit}"
    return f"{sym}{val:,.0f}/{unit}"


# ----------------- ARCHITECTURAL LIGHT PLOTLY & UI COMPONENTS -----------------
def style_plotly(fig: go.Figure, height: int = 390, legend_top: bool = False) -> go.Figure:
    """Apply crisp Editorial Light Architectural styling to every Plotly chart."""
    legend_cfg = (
        dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, bgcolor="rgba(255,255,255,0)")
        if legend_top
        else dict(bgcolor="rgba(255,255,255,0.92)", bordercolor="#E2E8F0", borderwidth=1)
    )
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        font=dict(family="IBM Plex Sans, Inter, sans-serif", color="#0F172A", size=12),
        height=height,
        margin=dict(l=12, r=12, t=42, b=16),
        legend=legend_cfg,
        hoverlabel=dict(bgcolor="#0F172A", font_color="#FFFFFF", font_family="IBM Plex Sans, sans-serif"),
    )
    fig.update_xaxes(gridcolor="#E2E8F0", zerolinecolor="#CBD5E1", linecolor="#CBD5E1")
    fig.update_yaxes(gridcolor="#E2E8F0", zerolinecolor="#CBD5E1", linecolor="#CBD5E1")
    return fig


def render_page_header(title: str, subtitle: str, context_note: str | None = None) -> None:
    """Render clean editorial page title without ALL-CAPS eyebrows or emoji clutter."""
    st.markdown(f"<h1 class='khor-title'>{title}</h1>", unsafe_allow_html=True)
    st.markdown(f"<p class='khor-subtitle'>{subtitle}</p>", unsafe_allow_html=True)
    if context_note:
        st.markdown(f"<div class='khor-context-strip'>{context_note}</div>", unsafe_allow_html=True)


def render_verdict_banner(label: str, headline: str, detail: str, tone: str = "info") -> None:
    """Render an accessible semantic banner (tone: positive | warning | danger | info)."""
    palette = {
        "positive": ("#F0FDFA", "#0F766E", "#134E4A"),
        "warning": ("#FFFBEB", "#B45309", "#78350F"),
        "danger": ("#FEF2F2", "#B91C1C", "#7F1D1D"),
        "info": ("#EFF6FF", "#1D4ED8", "#1E3A8A"),
    }
    bg, accent, ink = palette.get(tone, palette["info"])
    st.markdown(
        f"""
        <div style="background:{bg}; border-left:4px solid {accent}; border-top:1px solid #E2E8F0;
                    border-right:1px solid #E2E8F0; border-bottom:1px solid #E2E8F0;
                    border-radius:6px; padding:14px 18px; margin:8px 0 16px 0;">
            <div style="font-size:0.78rem; font-weight:600; color:{accent}; margin-bottom:2px;">{label}</div>
            <div style="font-size:1.18rem; font-weight:700; color:{ink}; margin-bottom:4px;">{headline}</div>
            <div style="font-size:0.88rem; color:#334155; line-height:1.5;">{detail}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_csv_download(df: pd.DataFrame, filename: str, label: str = "Download CSV") -> None:
    st.download_button(
        label=label,
        data=df.to_csv(index=False).encode("utf-8"),
        file_name=filename,
        mime="text/csv",
        icon=":material/download:",
        width="content",
    )
