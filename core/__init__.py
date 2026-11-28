"""Modular quantitative, econometric, and cross-border DSS package for KHOR GLOBAL."""

from core.formatting import (
    AED_PEG,
    DLD_TRANSFER_FEE_PCT,
    GOLDEN_VISA_THRESHOLD_USD,
    M2_TO_SQFT,
    SQFT_TO_M2,
    convert_area,
    convert_currency,
    convert_rate,
    format_currency,
    format_rate,
    format_significance,
)
from core.econometrics import (
    compute_community_freehold_test,
    compute_distance_decay,
    compute_rental_contract_seasonality,
    compute_spatial_moran_i,
    compute_supply_pipeline_analysis,
    engineer_offplan_features,
    engineer_secondary_features,
    run_developer_tier_hedonic_ols,
    run_hedonic_price_decomposition,
    run_jakarta_hedonic_ols,
    run_london_stratified_ols,
    run_nyc_vintage_ols,
    run_singapore_lease_decay_ols,
)
from core.finance_dss import (
    calculate_mortgage_emi,
    compute_dscr_stress_matrix,
    explain_valuation_prediction,
    optimize_markowitz_portfolio,
    optimize_portfolio_allocation,
    screen_deal_opportunity,
    simulate_buy_to_let_cashflow,
    simulate_portfolio_allocation,
    stress_test_cashflow,
)
from core.global_dss import (
    GLOBAL_CITY_PROFILES,
    optimize_global_markowitz_portfolio,
    simulate_cross_border_arbitrage,
)

__all__ = [
    "AED_PEG", "SQFT_TO_M2", "M2_TO_SQFT", "DLD_TRANSFER_FEE_PCT", "GOLDEN_VISA_THRESHOLD_USD",
    "convert_currency", "convert_area", "convert_rate", "format_currency", "format_rate", "format_significance",
    "compute_distance_decay", "compute_rental_contract_seasonality", "compute_community_freehold_test",
    "engineer_secondary_features", "engineer_offplan_features", "compute_spatial_moran_i",
    "run_hedonic_price_decomposition", "run_developer_tier_hedonic_ols", "compute_supply_pipeline_analysis",
    "run_jakarta_hedonic_ols", "run_singapore_lease_decay_ols", "run_london_stratified_ols", "run_nyc_vintage_ols",
    "calculate_mortgage_emi", "simulate_buy_to_let_cashflow", "explain_valuation_prediction",
    "screen_deal_opportunity", "stress_test_cashflow", "compute_dscr_stress_matrix",
    "optimize_markowitz_portfolio", "simulate_portfolio_allocation", "optimize_portfolio_allocation",
    "GLOBAL_CITY_PROFILES", "simulate_cross_border_arbitrage", "optimize_global_markowitz_portfolio",
]
