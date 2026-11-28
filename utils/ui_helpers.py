"""
Shared Data Loading, Resource Caching, Multi-Currency FX Formatting,
and Dual-Theme (Editorial Light Blueprint / Refined Obsidian Dark) UI Helpers for KHOR GLOBAL.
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
    "DXB": "#D97706",
    "SGP": "#0D9488",
    "LON": "#2563EB",
    "NYC": "#7C3AED",
    "JKT": "#EA580C",
}

SEGMENT_COLORS: dict[str, str] = {
    "Segment A: Global Prime & Ultra-Luxury Freehold": "#D97706",
    "Segment B: Regulated Leasehold & Urban Flat Hubs": "#0D9488",
    "Segment C: Core Metropolitan Freehold & Mixed Hubs": "#2563EB",
    "Segment D: Accessible & Emerging Commuter Belts": "#EA580C",
}


# ----------------- DUAL THEME DESIGN TOKENS -----------------
def get_theme_mode() -> str:
    mode = st.session_state.get("display_theme", "Light")
    return "Dark" if str(mode).lower() == "dark" else "Light"


def get_theme_tokens() -> dict[str, str]:
    """Return WCAG-compliant color and chart tokens for Editorial Light or Refined Obsidian Dark."""
    if get_theme_mode() == "Dark":
        return {
            "mode": "Dark",
            "bg": "#0B1120",
            "surface": "#111827",
            "sidebar": "#0F172A",
            "border": "#1F2937",
            "input_bg": "#1E293B",
            "text": "#F1F5F9",
            "muted": "#94A3B8",
            "accent": "#38BDF8",
            "plotly_template": "plotly_dark",
            "plot_bg": "#111827",
            "grid": "#1E293B",
            "axis_line": "#334155",
            "legend_bg": "rgba(17,24,39,0.92)",
            "hover_bg": "#F8FAFC",
            "hover_text": "#0F172A",
            "map_style": "carto-darkmatter",
            "positive": "#10B981",
            "warning": "#F59E0B",
            "danger": "#F87171",
            "info": "#38BDF8",
        }
    return {
        "mode": "Light",
        "bg": "#F7F9FB",
        "surface": "#FFFFFF",
        "sidebar": "#FFFFFF",
        "border": "#E2E8F0",
        "input_bg": "#FFFFFF",
        "text": "#0F172A",
        "muted": "#475569",
        "accent": "#1D4ED8",
        "plotly_template": "plotly_white",
        "plot_bg": "#FFFFFF",
        "grid": "#E2E8F0",
        "axis_line": "#CBD5E1",
        "legend_bg": "rgba(255,255,255,0.92)",
        "hover_bg": "#0F172A",
        "hover_text": "#FFFFFF",
        "map_style": "carto-positron",
        "positive": "#0F766E",
        "warning": "#B45309",
        "danger": "#B91C1C",
        "info": "#1D4ED8",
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
            return f"Rp {val / 1_000_000_000:.2f}M" if st.session_state.get("display_lang") == "ID" else f"Rp {val / 1_000_000_000:.2f}B"
        if abs(val) >= 1_000_000:
            return f"Rp {val / 1_000_000:.0f}Jt" if st.session_state.get("display_lang") == "ID" else f"Rp {val / 1_000_000:.0f}M"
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
        if abs(val) >= 1_000_000:
            sfx = "Jt" if st.session_state.get("display_lang") == "ID" else "M"
            return f"Rp {val / 1_000_000:.1f}{sfx}/{unit}"
        return f"Rp {val:,.0f}/{unit}"
    return f"{sym}{val:,.0f}/{unit}"


# ----------------- THEME-AWARE PLOTLY & EDITORIAL UI COMPONENTS -----------------
def style_plotly(fig: go.Figure, height: int = 390, legend_top: bool = False) -> go.Figure:
    """Apply consistent Editorial Light or Refined Obsidian Dark styling to every Plotly figure."""
    tk = get_theme_tokens()
    legend_cfg = (
        dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, bgcolor="rgba(0,0,0,0)", font=dict(color=tk["text"]))
        if legend_top
        else dict(bgcolor=tk["legend_bg"], bordercolor=tk["border"], borderwidth=1, font=dict(color=tk["text"]))
    )
    fig.update_layout(
        template=tk["plotly_template"],
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=tk["plot_bg"],
        font=dict(family="IBM Plex Sans, Inter, sans-serif", color=tk["text"], size=12),
        title_font=dict(color=tk["text"]),
        height=height,
        margin=dict(l=12, r=12, t=42, b=16),
        legend=legend_cfg,
        hoverlabel=dict(bgcolor=tk["hover_bg"], font_color=tk["hover_text"], font_family="IBM Plex Sans, sans-serif"),
    )
    fig.update_xaxes(gridcolor=tk["grid"], zerolinecolor=tk["axis_line"], linecolor=tk["axis_line"], tickfont=dict(color=tk["muted"]), title_font=dict(color=tk["text"]))
    fig.update_yaxes(gridcolor=tk["grid"], zerolinecolor=tk["axis_line"], linecolor=tk["axis_line"], tickfont=dict(color=tk["muted"]), title_font=dict(color=tk["text"]))
    return fig


def render_page_header(title: str, subtitle: str, context_note: str | None = None) -> None:
    """Render clean editorial page header adapting automatically to Light or Dark mode."""
    st.markdown(f"<h1 class='khor-title'>{title}</h1>", unsafe_allow_html=True)
    st.markdown(f"<p class='khor-subtitle'>{subtitle}</p>", unsafe_allow_html=True)
    if context_note:
        st.markdown(f"<div class='khor-context-strip'>{context_note}</div>", unsafe_allow_html=True)


def render_verdict_banner(label: str, headline: str, detail: str, tone: str = "info") -> None:
    """Render an accessible semantic banner with high-contrast Light & Dark variants."""
    is_dark = get_theme_mode() == "Dark"
    if is_dark:
        palette = {
            "positive": ("#0A2923", "#10B981", "#D1FAE5", "#CBD5E1"),
            "warning": ("#2B1F0A", "#F59E0B", "#FEF3C7", "#CBD5E1"),
            "danger": ("#2C1215", "#F87171", "#FEE2E2", "#CBD5E1"),
            "info": ("#0F1E38", "#38BDF8", "#E0F2FE", "#CBD5E1"),
        }
        border_outer = "#1F2937"
    else:
        palette = {
            "positive": ("#F0FDFA", "#0F766E", "#134E4A", "#334155"),
            "warning": ("#FFFBEB", "#B45309", "#78350F", "#334155"),
            "danger": ("#FEF2F2", "#B91C1C", "#7F1D1D", "#334155"),
            "info": ("#EFF6FF", "#1D4ED8", "#1E3A8A", "#334155"),
        }
        border_outer = "#E2E8F0"

    bg, accent, ink, body_ink = palette.get(tone, palette["info"])
    st.markdown(
        f"""
        <div style="background:{bg}; border-left:4px solid {accent}; border-top:1px solid {border_outer};
                    border-right:1px solid {border_outer}; border-bottom:1px solid {border_outer};
                    border-radius:6px; padding:14px 18px; margin:8px 0 16px 0;">
            <div style="font-size:0.78rem; font-weight:600; color:{accent}; margin-bottom:2px;">{label}</div>
            <div style="font-size:1.18rem; font-weight:700; color:{ink}; margin-bottom:4px;">{headline}</div>
            <div style="font-size:0.88rem; color:{body_ink}; line-height:1.5;">{detail}</div>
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
