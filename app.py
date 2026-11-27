"""
KHOR GLOBAL — Cross-Border Real Estate Market Intelligence & Decision Support Platform.
Covers 5 Global Hubs: Dubai (DXB) · Singapore (SGP) · London (LON) · New York City (NYC) · Jakarta (JKT).
Modern Streamlit 1.66+ multipage entry point using st.navigation & st.Page.
"""

from __future__ import annotations
import streamlit as st

from utils.ui_helpers import load_fx_rates, load_global_canonical

# ----------------- PAGE CONFIGURATION -----------------
st.set_page_config(
    page_title="KHOR GLOBAL | 5-City Real Estate Intelligence & DSS",
    page_icon="❖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------- ARCHITECTURAL DARK DESIGN SYSTEM -----------------
st.html(
    """
    <style>
    :root {
        --bg-main: #090d16;
        --bg-card: #111726;
        --border-subtle: #1e293b;
        --border-accent: rgba(197, 168, 128, 0.35);
        --gold-primary: #c5a880;
        --gold-hover: #d8bc95;
        --text-headline: #f8fafc;
        --text-sub: #94a3b8;
    }

    [data-testid="stVerticalBlockBorderWrapper"] {
        border-radius: 8px !important;
        border: 1px solid var(--border-subtle) !important;
        background-color: var(--bg-card) !important;
        transition: border-color 0.2s ease, box-shadow 0.2s ease !important;
    }
    [data-testid="stVerticalBlockBorderWrapper"]:hover {
        border-color: var(--border-accent) !important;
        box-shadow: 0 4px 18px -2px rgba(0, 0, 0, 0.45) !important;
    }
    [data-testid="stMetricValue"] {
        font-variant-numeric: tabular-nums !important;
        font-size: 1.50rem !important;
        font-weight: 700 !important;
        letter-spacing: -0.02em !important;
    }
    [data-testid="stMetricLabel"] {
        font-size: 0.72rem !important;
        text-transform: uppercase !important;
        letter-spacing: 0.06em !important;
        color: var(--text-sub) !important;
        font-weight: 600 !important;
    }
    .deal-verdict-card {
        border-radius: 8px;
        padding: 18px 22px;
        margin: 14px 0;
        border: 1px solid;
    }
    .deal-verdict-card.undervalued {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.14) 0%, rgba(16, 185, 129, 0.03) 100%);
        border-color: rgba(16, 185, 129, 0.45);
    }
    .deal-verdict-card.overpriced {
        background: linear-gradient(135deg, rgba(239, 68, 68, 0.14) 0%, rgba(239, 68, 68, 0.03) 100%);
        border-color: rgba(239, 68, 68, 0.45);
    }
    .deal-verdict-card.fair {
        background: linear-gradient(135deg, rgba(56, 189, 248, 0.14) 0%, rgba(56, 189, 248, 0.03) 100%);
        border-color: rgba(56, 189, 248, 0.45);
    }
    </style>
    """
)

# Initialize global user preferences once
if "pref_currency" not in st.session_state:
    st.session_state["pref_currency"] = "USD"
if "pref_unit" not in st.session_state:
    st.session_state["pref_unit"] = "Sq. Ft"

with st.spinner("Loading KHOR GLOBAL 5-city intelligence engine..."):
    gdf = load_global_canonical()
    fx_meta = load_fx_rates()

# ----------------- MULTIPAGE NAVIGATION -----------------
pages = {
    "Global 5-City Intelligence": [
        st.Page("app_pages/00_global_arena.py", title="Global 5-City Market Arena", icon=":material/language:", default=True),
        st.Page("app_pages/01_global_valuation.py", title="Global 5-City AVM & Attribution", icon=":material/auto_awesome:"),
        st.Page("app_pages/02_global_portfolio_dss.py", title="Cross-Border Markowitz & Stress DSS", icon=":material/account_balance:"),
    ],
    "Dubai Flagship Deep-Dive": [
        st.Page("app_pages/01_spatial_overview.py", title="Dubai Spatial & HC3 Hedonic OLS", icon=":material/public:"),
        st.Page("app_pages/02_yields_clusters.py", title="Dubai Yields & K-Means Clusters", icon=":material/monitoring:"),
        st.Page("app_pages/03_developer_pipeline.py", title="Dubai Developer Equity & Pipeline", icon=":material/apartment:"),
        st.Page("app_pages/04_valuation_screener.py", title="Dubai Resale/Off-Plan AVM & Screener", icon=":material/real_estate_agent:"),
        st.Page("app_pages/05_portfolio_dss.py", title="Dubai District Markowitz & Stress", icon=":material/tune:"),
        st.Page("app_pages/06_macro_forecasting.py", title="Dubai Macro Forecasting (Prophet)", icon=":material/trending_up:"),
    ],
    "Governance": [
        st.Page("app_pages/07_data_governance.py", title="Global Data Governance & Quality Audit", icon=":material/verified_user:"),
    ],
}

pg = st.navigation(pages, position="sidebar")

# ----------------- SHARED SIDEBAR CONTROLS -----------------
with st.sidebar:
    st.html(
        f"""
        <div style="padding: 2px 0 8px 0;">
            <div style="display: flex; align-items: center; gap: 8px;">
                <span style="font-size: 20px; color: #c5a880;">❖</span>
                <span style="font-size: 17px; font-weight: 800; letter-spacing: 0.06em; color: #f8fafc;">KHOR GLOBAL</span>
            </div>
            <div style="font-size: 11px; color: #c5a880; font-weight: 600; margin-top: 2px;">DXB · SGP · LON · NYC · JKT</div>
            <div style="margin-top: 6px; display: inline-flex; align-items: center; gap: 6px; padding: 2px 8px;
                        background: rgba(16, 185, 129, 0.12); border: 1px solid rgba(16, 185, 129, 0.35);
                        border-radius: 12px; font-size: 10px; color: #10b981; font-weight: 600;">
                <span>●</span> 3 Live Gov Registries + 2 Market Hubs
            </div>
        </div>
        """
    )
    st.divider()

    st.caption("Global Display Currency (Live ECB FX)")
    st.segmented_control(
        "Currency",
        ["USD", "AED", "SGD", "GBP", "IDR"],
        key="pref_currency",
        label_visibility="collapsed",
        width="stretch",
    )
    st.caption("Area Unit")
    st.segmented_control(
        "Area Unit",
        ["Sq. Ft", "m²"],
        key="pref_unit",
        label_visibility="collapsed",
        width="stretch",
    )

    st.divider()
    with st.container(border=True):
        st.caption("Global Telemetry")
        rates = fx_meta.get("rates", {})
        st.markdown(
            f"- Unified Records: **{len(gdf):,}**\n"
            f"- Global Hubs: **5 Cities · 5 Currencies**\n"
            f"- FX Reference ({fx_meta.get('as_of', 'live')}):\n"
            f"  `1 USD = {rates.get('SGD', 1.30):.2f} SGD | {rates.get('GBP', 0.77):.2f} GBP | {rates.get('IDR', 16200):,.0f} IDR`"
        )

st.title(pg.title, anchor=False)
pg.run()
