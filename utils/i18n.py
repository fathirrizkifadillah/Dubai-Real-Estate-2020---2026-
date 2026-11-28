"""Lightweight bilingual (EN / ID) translation helper for KHOR GLOBAL."""

from __future__ import annotations
import streamlit as st


def get_lang() -> str:
    """Return active UI language code: 'EN' or 'ID'."""
    lang = st.session_state.get("display_lang", "EN")
    return "ID" if str(lang).upper() == "ID" else "EN"


def tr(en: str, id_text: str) -> str:
    """Return English or Indonesian copy matching active session language."""
    return id_text if get_lang() == "ID" else en
