"""
KHOR GLOBAL — Cross-Border Real Estate Intelligence Platform
Dual-Theme (Editorial Light Blueprint / Refined Obsidian Dark) & Bilingual (EN / ID) Entrypoint.
"""

from __future__ import annotations
import streamlit as st
from utils.i18n import tr
from utils.ui_helpers import get_theme_tokens, load_fx_rates

st.set_page_config(
    page_title="KHOR GLOBAL — Cross-Border Real Estate Intelligence",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Sidebar controls FIRST so active theme & language apply immediately to CSS and navigation
with st.sidebar:
    # Language & Theme controls at top for instant accessibility
    c_lang, c_theme = st.columns(2)
    with c_lang:
        lang_choice = st.segmented_control(
            "Language",
            options=["EN", "ID"],
            default=st.session_state.get("display_lang", "EN"),
            label_visibility="collapsed",
            key="display_lang_ctrl",
        )
        st.session_state["display_lang"] = lang_choice or "EN"

    with c_theme:
        theme_choice = st.segmented_control(
            "Theme",
            options=["Light", "Dark"],
            default=st.session_state.get("display_theme", "Light"),
            label_visibility="collapsed",
            key="display_theme_ctrl",
        )
        st.session_state["display_theme"] = theme_choice or "Light"

tk = get_theme_tokens()

# Inject clean WCAG-accessible CSS matching active Light or Dark tokens
dark_extra_css = ""
if tk["mode"] == "Dark":
    dark_extra_css = f"""
    header[data-testid="stHeader"] {{
        background-color: {tk['bg']} !important;
        border-bottom: 1px solid {tk['border']} !important;
    }}
    .stApp, .stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
    [data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li,
    [data-testid="stCaptionContainer"] {{
        color: {tk['text']} !important;
    }}
    section[data-testid="stSidebar"] * {{
        color: {tk['text']};
    }}
    [data-testid="stCaptionContainer"], .khor-subtitle {{
        color: {tk['muted']} !important;
    }}
    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div,
    input, textarea {{
        background-color: {tk['input_bg']} !important;
        color: {tk['text']} !important;
        border-color: {tk['border']} !important;
    }}
    div[data-testid="stExpander"] {{
        background-color: {tk['surface']} !important;
        border: 1px solid {tk['border']} !important;
        border-radius: 8px;
    }}
    button[kind="secondary"], button[data-testid="stBaseButton-secondary"] {{
        background-color: {tk['input_bg']} !important;
        color: {tk['text']} !important;
        border-color: {tk['border']} !important;
    }}
    a[data-testid="stSidebarNavLink"] span {{
        color: {tk['text']} !important;
    }}
    a[data-testid="stSidebarNavLink"][aria-current="page"] {{
        background-color: #1E293B !important;
    }}
    """

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {{
        font-family: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }}

    .stApp {{
        background-color: {tk['bg']};
        color: {tk['text']};
    }}

    section[data-testid="stSidebar"] {{
        background-color: {tk['sidebar']};
        border-right: 1px solid {tk['border']};
    }}

    .khor-title {{
        font-family: 'IBM Plex Sans', sans-serif;
        font-size: 1.85rem;
        font-weight: 700;
        letter-spacing: -0.025em;
        color: {tk['text']};
        margin: 0 0 0.25rem 0;
        line-height: 1.2;
    }}
    .khor-subtitle {{
        font-size: 0.96rem;
        color: {tk['muted']};
        margin: 0 0 1.0rem 0;
        max-width: 78ch;
        line-height: 1.55;
    }}
    .khor-context-strip {{
        background-color: {tk['surface']};
        border: 1px solid {tk['border']};
        border-left: 3px solid {tk['accent']};
        border-radius: 6px;
        padding: 10px 14px;
        font-size: 0.86rem;
        color: {tk['text']};
        margin-bottom: 1.15rem;
    }}

    div[data-testid="stMetric"] {{
        background-color: {tk['surface']};
        border: 1px solid {tk['border']};
        border-radius: 8px;
        padding: 14px 16px;
    }}
    div[data-testid="stMetricLabel"] p {{
        font-size: 0.80rem !important;
        font-weight: 600 !important;
        color: {tk['muted']} !important;
    }}
    div[data-testid="stMetricValue"] {{
        font-family: 'IBM Plex Mono', monospace !important;
        font-variant-numeric: tabular-nums !important;
        font-size: 1.48rem !important;
        font-weight: 600 !important;
        color: {tk['text']} !important;
    }}

    button[data-baseweb="tab"] {{
        font-weight: 600 !important;
        color: {tk['muted']} !important;
    }}
    button[data-baseweb="tab"][aria-selected="true"] {{
        color: {tk['accent']} !important;
    }}

    div[data-testid="stDataFrame"] {{
        border: 1px solid {tk['border']};
        border-radius: 8px;
        overflow: hidden;
    }}
    {dark_extra_css}
    </style>
    """,
    unsafe_allow_html=True,
)

# Remaining sidebar masthead & currency/unit selectors
with st.sidebar:
    st.markdown(
        f"""
        <div style="padding: 8px 0 12px 0; border-bottom: 1px solid {tk['border']}; margin-bottom: 14px;">
            <div style="font-size: 1.15rem; font-weight: 700; letter-spacing: -0.02em; color: {tk['text']};">
                KHOR GLOBAL
            </div>
            <div style="font-size: 0.78rem; color: {tk['muted']}; margin-top: 2px;">
                {tr("5-City Real Estate AI & Quantitative Lab", "Lab AI & Analitik Properti 5 Kota Global")}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    fx_info = load_fx_rates()
    rates = fx_info.get("rates", {})

    st.caption(tr("Display currency (ECB live FX)", "Mata uang tampilan (kurs live ECB)"))
    currency_choice = st.segmented_control(
        "Display Currency",
        options=["USD", "AED", "SGD", "GBP", "IDR"],
        default=st.session_state.get("display_currency", "USD"),
        label_visibility="collapsed",
        key="display_currency_ctrl",
    )
    st.session_state["display_currency"] = currency_choice or "USD"

    st.caption(tr("Area measurement unit", "Satuan luas bangunan"))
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
        st.caption(tr(f"Base currency: USD (ECB FX {fx_info.get('as_of', '')})", f"Mata uang dasar: USD (ECB FX {fx_info.get('as_of', '')})"))

# Bilingual 6-page navigation with Material icons
pages = {
    tr("Core Intelligence", "Kecerdasan Utama"): [
        st.Page("app_pages/01_global_overview.py", title=tr("Global Market Arena", "Arena Pasar Global"), icon=":material/public:", default=True),
        st.Page("app_pages/02_ai_classifier_valuation.py", title=tr("AI Classifier & Valuation", "Klasifikasi & Valuasi AI"), icon=":material/psychology:"),
        st.Page("app_pages/03_market_clustering.py", title=tr("Market Clustering Studio", "Studio Klasterisasi Pasar"), icon=":material/hub:"),
    ],
    tr("Decision Support & Research", "DSS & Riset Mendalam"): [
        st.Page("app_pages/04_portfolio_arbitrage_dss.py", title=tr("Arbitrage & Portfolio DSS", "Arbitrase & Portofolio DSS"), icon=":material/account_balance:"),
        st.Page("app_pages/05_city_deep_research.py", title=tr("5-City Deep Research", "Riset Mendalam 5 Kota"), icon=":material/analytics:"),
        st.Page("app_pages/06_data_governance.py", title=tr("Data Quality & Model Audit", "Kualitas Data & Audit Model"), icon=":material/verified_user:"),
    ],
}

pg = st.navigation(pages)
pg.run()
