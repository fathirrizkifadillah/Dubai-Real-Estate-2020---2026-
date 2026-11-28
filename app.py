"""
KHOR GLOBAL — Cross-Border Real Estate Intelligence Platform
Editorial Light Blueprint Multipage Entrypoint (Streamlit 1.66+ st.navigation).
"""

from __future__ import annotations
import streamlit as st
from utils.ui_helpers import load_fx_rates

st.set_page_config(
    page_title="KHOR GLOBAL — Cross-Border Real Estate Intelligence",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Editorial Light Architectural Blueprint Design System (IBM Plex Sans + IBM Plex Mono)
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        color: #0F172A;
    }

    .stApp {
        background-color: #F7F9FB;
    }

    /* Clean architectural sidebar */
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
    }

    /* Page typography hierarchy */
    .khor-title {
        font-family: 'IBM Plex Sans', sans-serif;
        font-size: 1.85rem;
        font-weight: 700;
        letter-spacing: -0.025em;
        color: #0F172A;
        margin: 0 0 0.25rem 0;
        line-height: 1.2;
    }
    .khor-subtitle {
        font-size: 0.96rem;
        color: #475569;
        margin: 0 0 1.0rem 0;
        max-width: 78ch;
        line-height: 1.55;
    }
    .khor-context-strip {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 3px solid #1D4ED8;
        border-radius: 6px;
        padding: 10px 14px;
        font-size: 0.86rem;
        color: #334155;
        margin-bottom: 1.15rem;
    }

    /* Crisp high-contrast metric cards with tabular monospace figures */
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 14px 16px;
    }
    div[data-testid="stMetricLabel"] p {
        font-size: 0.80rem !important;
        font-weight: 600 !important;
        color: #475569 !important;
    }
    div[data-testid="stMetricValue"] {
        font-family: 'IBM Plex Mono', monospace !important;
        font-variant-numeric: tabular-nums !important;
        font-size: 1.48rem !important;
        font-weight: 600 !important;
        color: #0F172A !important;
    }

    /* Refined tab bar */
    button[data-baseweb="tab"] {
        font-weight: 600 !important;
        color: #475569 !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #1D4ED8 !important;
    }

    /* Clean dataframe framing */
    div[data-testid="stDataFrame"] {
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        overflow: hidden;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Sidebar brand masthead & global display controls
with st.sidebar:
    st.markdown(
        """
        <div style="padding: 2px 0 12px 0; border-bottom: 1px solid #E2E8F0; margin-bottom: 14px;">
            <div style="font-size: 1.15rem; font-weight: 700; letter-spacing: -0.02em; color: #0F172A;">
                KHOR GLOBAL
            </div>
            <div style="font-size: 0.78rem; color: #475569; margin-top: 2px;">
                5-City Real Estate AI & Quantitative Lab
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    fx_info = load_fx_rates()
    rates = fx_info.get("rates", {})

    st.caption("Display currency (ECB live FX)")
    currency_choice = st.segmented_control(
        "Display Currency",
        options=["USD", "AED", "SGD", "GBP", "IDR"],
        default=st.session_state.get("display_currency", "USD"),
        label_visibility="collapsed",
        key="display_currency_ctrl",
    )
    st.session_state["display_currency"] = currency_choice or "USD"

    st.caption("Area measurement unit")
    unit_choice = st.segmented_control(
        "Area Unit",
        options=["sqft", "m²"],
        default=st.session_state.get("display_unit", "sqft"),
        label_visibility="collapsed",
        key="display_unit_ctrl",
    )
    st.session_state["display_unit"] = unit_choice or "sqft"

    cur = st.session_state["display_currency"]
    if cur != "USD" and cur in rates:
        st.caption(f"1 USD = {rates[cur]:,.2f} {cur} (ECB {fx_info.get('as_of', '')})")
    else:
        st.caption(f"Base currency: USD (ECB FX {fx_info.get('as_of', '')})")

# Clean 6-page navigation using Material icons (zero emojis)
pages = {
    "Core Intelligence": [
        st.Page("app_pages/01_global_overview.py", title="Global Market Arena", icon=":material/public:", default=True),
        st.Page("app_pages/02_ai_classifier_valuation.py", title="AI Classifier & Valuation", icon=":material/psychology:"),
        st.Page("app_pages/03_market_clustering.py", title="Market Clustering Studio", icon=":material/hub:"),
    ],
    "Decision Support & Research": [
        st.Page("app_pages/04_portfolio_arbitrage_dss.py", title="Arbitrage & Portfolio DSS", icon=":material/account_balance:"),
        st.Page("app_pages/05_city_deep_research.py", title="5-City Deep Research", icon=":material/analytics:"),
        st.Page("app_pages/06_data_governance.py", title="Data Quality & Model Audit", icon=":material/verified_user:"),
    ],
}

pg = st.navigation(pages)
pg.run()
