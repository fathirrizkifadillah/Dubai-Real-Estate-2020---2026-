"""Currency, area unit, and statistical significance formatting utilities."""

from __future__ import annotations
import numpy as np
import pandas as pd

AED_PEG: float = 3.6725
SQFT_TO_M2: float = 0.092903
M2_TO_SQFT: float = 1.0 / SQFT_TO_M2
DLD_TRANSFER_FEE_PCT: float = 0.04
GOLDEN_VISA_THRESHOLD_USD: float = 544_500.0


def convert_currency(usd_amount: float | np.ndarray, to_aed: bool = False) -> float | np.ndarray:
    """Convert USD amount to AED if requested, or keep in USD."""
    return usd_amount * (AED_PEG if to_aed else 1.0)


def convert_area(area_sqft: float | np.ndarray, to_m2: bool = False) -> float | np.ndarray:
    """Convert square feet to square meters if requested."""
    return area_sqft * (SQFT_TO_M2 if to_m2 else 1.0)


def convert_rate(usd_per_sqft: float | np.ndarray, to_aed: bool = False, to_m2: bool = False) -> float | np.ndarray:
    """Convert USD/sqft to target currency and area unit."""
    return usd_per_sqft * (AED_PEG if to_aed else 1.0) * (M2_TO_SQFT if to_m2 else 1.0)


def format_currency(usd_val: float, currency: str = "USD", compact: bool = False) -> str:
    """Format numeric monetary value cleanly with proper symbol and compact notation."""
    if usd_val is None or pd.isna(usd_val):
        return "N/A"
    is_aed = "AED" in currency.upper()
    val = float(usd_val) * (AED_PEG if is_aed else 1.0)
    sym = "AED " if is_aed else "$"

    if compact:
        if abs(val) >= 1_000_000:
            return f"{sym}{val / 1_000_000:.2f}M"
        if abs(val) >= 1_000:
            return f"{sym}{val / 1_000:.1f}k"
    return f"{sym}{val:,.0f}"


def format_rate(usd_per_sqft: float, currency: str = "USD", unit: str = "sqft") -> str:
    """Format price per area rate."""
    if usd_per_sqft is None or pd.isna(usd_per_sqft):
        return "N/A"
    is_aed = "AED" in currency.upper()
    is_m2 = "M" in unit.upper() or "M²" in unit.upper()
    rate = float(convert_rate(usd_per_sqft, to_aed=is_aed, to_m2=is_m2))
    sym = "AED " if is_aed else "$"
    unit_label = "m²" if is_m2 else "sqft"
    return f"{sym}{rate:,.0f}/{unit_label}"


def format_significance(p_val: float) -> str:
    """Convert numeric p-value into honest statistical significance notation."""
    if p_val is None or pd.isna(p_val):
        return "N/A"
    if p_val < 0.001:
        return "p < 0.001 (***)"
    if p_val < 0.01:
        return "p < 0.01 (**)"
    if p_val < 0.05:
        return "p < 0.05 (*)"
    return f"Not significant (p = {p_val:.3f})"
