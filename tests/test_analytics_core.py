"""Unit tests for analytics_core.py financial, econometric, optimization, and explainability engines."""

from __future__ import annotations
import numpy as np
import pandas as pd
import pytest

import analytics_core as core


# ----------------- CURRENCY & UNIT CONVERSIONS -----------------
def test_currency_and_unit_conversions():
    assert np.isclose(core.convert_currency(100.0, to_aed=False), 100.0)
    assert np.isclose(core.convert_currency(100.0, to_aed=True), 367.25)
    assert np.isclose(core.convert_area(1000.0, to_m2=True), 92.903)
    assert core.format_currency(1_500_000.0, currency="USD", compact=True) == "$1.50M"
    assert core.format_currency(None, currency="USD") == "N/A"
    assert core.format_rate(500.0, currency="USD", unit="sqft") == "$500/sqft"


# ----------------- MORTGAGE EMI & BUY-TO-LET -----------------
def test_mortgage_emi_standard_and_edge_cases():
    # Standard 25-year mortgage at 5.25% on $450,000
    emi = core.calculate_mortgage_emi(450_000.0, 5.25, 25)
    assert 2_690.0 < emi < 2_705.0

    # Zero-interest edge case -> pure straight-line principal amortization
    emi_zero = core.calculate_mortgage_emi(120_000.0, 0.0, 10)
    assert np.isclose(emi_zero, 1_000.0)

    # Zero loan or zero tenor -> 0.0
    assert core.calculate_mortgage_emi(0.0, 5.0, 25) == 0.0
    assert core.calculate_mortgage_emi(200_000.0, 5.0, 0) == 0.0


def test_buy_to_let_cashflow_and_dld_fee():
    res = core.simulate_buy_to_let_cashflow(
        purchase_price_usd=600_000.0,
        annual_rent_usd=48_000.0,
        property_size_sqft=1000.0,
        down_payment_pct=25.0,
        mortgage_rate_pct=5.0,
        loan_tenor_years=25,
        service_charge_usd_per_sqft=4.0,
        vacancy_maintenance_pct=5.0,
    )
    # Initial equity = 25% DP ($150k) + 4% DLD ($24k) = $174k
    assert np.isclose(res["initial_equity_usd"], 174_000.0)
    # Effective rent = $48k * 0.95 = $45.6k; NOI = $45.6k - $4k = $41.6k
    assert np.isclose(res["effective_rent_usd"], 45_600.0)
    assert np.isclose(res["net_operating_income_usd"], 41_600.0)
    assert np.isclose(res["gross_yield_pct"], 8.0)


def test_buy_to_let_negative_cashflow_has_none_payback():
    res = core.simulate_buy_to_let_cashflow(
        purchase_price_usd=1_000_000.0,
        annual_rent_usd=30_000.0,
        property_size_sqft=1500.0,
        down_payment_pct=20.0,
        mortgage_rate_pct=7.5,
        loan_tenor_years=20,
    )
    assert res["net_annual_cashflow_usd"] < 0
    assert res["payback_years"] is None


# ----------------- DSCR STRESS TESTING & 2D MATRIX -----------------
def test_stress_test_dscr_and_unlevered_case():
    stressed = core.stress_test_cashflow(
        purchase_price_usd=600_000.0,
        annual_rent_usd=48_000.0,
        property_size_sqft=1000.0,
        base_mortgage_rate_pct=5.0,
        rate_shock_bps=200.0,
        rental_correction_pct=15.0,
        down_payment_pct=25.0,
    )
    assert stressed["stressed_dscr"] < stressed["base_dscr"]
    assert stressed["stressed_rate_pct"] == 7.0
    assert stressed["breakeven_drop_pct"] >= 0.0

    # 100% Down Payment -> Unlevered
    unlevered = core.stress_test_cashflow(
        purchase_price_usd=600_000.0,
        annual_rent_usd=48_000.0,
        property_size_sqft=1000.0,
        down_payment_pct=100.0,
    )
    assert unlevered["loan_amount_usd"] == 0.0
    assert "Unlevered" in unlevered["risk_verdict"]


def test_dscr_stress_matrix_monotonicity():
    mat = core.compute_dscr_stress_matrix(
        purchase_price_usd=600_000.0,
        annual_rent_usd=48_000.0,
        property_size_sqft=1000.0,
    )
    assert mat.shape == (7, 7)
    # Higher rate shock (rows) and higher rent drop (cols) must monotonically lower DSCR
    assert mat.iloc[0, 0] > mat.iloc[-1, 0]
    assert mat.iloc[0, 0] > mat.iloc[0, -1]
    assert mat.iloc[0, 0] > mat.iloc[-1, -1]


# ----------------- DEAL SCREENER MONOTONICITY -----------------
def test_deal_screener_is_price_responsive():
    cheap = core.screen_deal_opportunity(100_000.0, 1200.0, fair_price_usd=500_000.0, q10_price_usd=420_000.0, q90_price_usd=590_000.0)
    fair = core.screen_deal_opportunity(500_000.0, 1200.0, fair_price_usd=500_000.0, q10_price_usd=420_000.0, q90_price_usd=590_000.0)
    expensive = core.screen_deal_opportunity(10_000_000.0, 1200.0, fair_price_usd=500_000.0, q10_price_usd=420_000.0, q90_price_usd=590_000.0)

    assert cheap["verdict"] == "Undervalued"
    assert fair["verdict"] == "Fair Value"
    assert expensive["verdict"] == "Overpriced"
    assert cheap["gap_pct"] < 0 < expensive["gap_pct"]


# ----------------- MARKOWITZ OPTIMIZER -----------------
def test_markowitz_portfolio_optimizer_constraints():
    rng = np.random.default_rng(7)
    dates = pd.date_range("2022-01-01", periods=36, freq="MS")
    rows = []
    for z_idx, zone in enumerate(["Downtown", "JVC", "Dubai Marina", "Business Bay", "Palm Jumeirah"]):
        price = 300.0 + z_idx * 80.0
        for d in dates:
            price = price * (1.0 + rng.normal(0.005 + z_idx * 0.001, 0.02 + z_idx * 0.004))
            rows.append({
                "date": d,
                "year_month": d.strftime("%Y-%m"),
                "zone": zone,
                "secondary_price_per_sqft_usd": price,
                "rental_price_per_sqft_annual_usd": price * (0.08 - z_idx * 0.005),
            })
    df_area = pd.DataFrame(rows)
    res = core.optimize_markowitz_portfolio(df_area, total_capital_usd=1_000_000.0, max_weight=0.40, top_n_zones=5)

    assert "error" not in res
    assert res["is_golden_visa"] is True
    assert res["min_volatility"]["volatility_pct"] <= res["max_sharpe"]["volatility_pct"] + 1e-4

    # Weights must sum to ~100% and obey max_weight cap
    w_sum = res["max_sharpe"]["allocation_df"]["Optimal Weight (%)"].sum()
    assert 99.0 <= w_sum <= 101.0
    assert res["max_sharpe"]["allocation_df"]["Optimal Weight (%)"].max() <= 40.5


# ----------------- HEDONIC OLS (HC3 + REFERENCE VIEW) -----------------
def test_hedonic_ols_hc3_and_reference_view():
    rng = np.random.default_rng(42)
    n = 400
    views = rng.choice(["community", "burj_khalifa", "sea", "city"], size=n)
    area = rng.uniform(500, 3500, size=n)
    burj = rng.uniform(1, 25, size=n)
    metro = rng.uniform(2, 30, size=n)
    year = rng.integers(2020, 2026, size=n)
    is_fh = rng.choice([True, False], size=n, p=[0.8, 0.2])
    cat = rng.choice(["apartment", "villa"], size=n, p=[0.7, 0.3])

    log_p = (
        6.0
        + 0.9 * np.log(area)
        - 0.04 * burj
        + 0.25 * (views == "burj_khalifa")
        + 0.20 * (views == "sea")
        + 0.40 * is_fh
        + rng.normal(0, 0.15, size=n)
    )
    df = pd.DataFrame({
        "price_usd": np.exp(log_p),
        "area_sqft": area,
        "bedrooms": rng.integers(0, 5, size=n),
        "to_burj_khalifa_km": burj,
        "metro_distance_min": metro,
        "property_age": rng.uniform(0, 15, size=n),
        "floor_ratio": rng.uniform(0, 1, size=n),
        "is_freehold": is_fh,
        "is_brand_new": rng.integers(0, 2, size=n),
        "is_penthouse_tier": rng.integers(0, 2, size=n),
        "property_category": cat,
        "listing_year": year,
        "view": views,
    })

    hed = core.run_hedonic_price_decomposition(df, sample_size=400, reference_view="community")
    assert hed["cov_type"] == "HC3"
    assert hed["reference_view"] == "community"
    assert "view_burj_khalifa" in hed["params"]
    assert "view_sea" in hed["params"]
    assert "view_community" not in hed["params"]
    assert hed["rsquared"] > 0.75
    assert hed["bp_pvalue"] >= 0.0
    assert hed["max_vif"] >= 1.0


# ----------------- LOCAL ATTRIBUTION ADDITIVITY -----------------
def test_local_valuation_attribution_is_exact_sum():
    class DummyLogModel:
        def predict(self, df: pd.DataFrame):
            # Simple additive log-price function
            return np.log1p(500_000.0 + df["area_sqft"].values * 200.0 + df["bedrooms"].values * 40_000.0)

    ref = pd.DataFrame([{"area_sqft": 1000.0, "bedrooms": 2}])
    inp = pd.DataFrame([{"area_sqft": 1600.0, "bedrooms": 3}])

    res = core.explain_valuation_prediction(DummyLogModel(), inp, ref)
    reconstructed = res["base_value_usd"] + res["attributions"]["Contribution (USD)"].sum()
    assert np.isclose(reconstructed, res["predicted_value_usd"], rtol=1e-6)


# ----------------- KHOR GLOBAL 5-CITY CROSS-BORDER ARBITRAGE -----------------
def test_cross_border_arbitrage_foreign_vs_local_absd():
    df_foreign = core.simulate_cross_border_arbitrage(
        total_capital_usd=500_000.0,
        buyer_residency="Foreign Investor",
        hold_years=5,
    )
    df_local = core.simulate_cross_border_arbitrage(
        total_capital_usd=500_000.0,
        buyer_residency="Local Resident",
        hold_years=5,
    )
    assert set(df_foreign["City Code"]) == {"DXB", "SGP", "LON", "NYC", "JKT"}
    assert set(df_local["City Code"]) == {"DXB", "SGP", "LON", "NYC", "JKT"}

    # Singapore ABSD should make Foreign Investor upfront friction drastically higher than Local Resident
    sgp_f = df_foreign.loc[df_foreign["City Code"] == "SGP", "Upfront Tax Friction (%)"].iloc[0]
    sgp_l = df_local.loc[df_local["City Code"] == "SGP", "Upfront Tax Friction (%)"].iloc[0]
    assert sgp_f >= 60.0
    assert sgp_l < 10.0

    # Net asset purchased + upfront tax cost must equal deployed capital
    for _, row in df_foreign.iterrows():
        assert np.isclose(row["Net Asset Purchased (USD)"] + row["Upfront Tax Cost (USD)"], 500_000.0, atol=5.0)


# ----------------- KHOR GLOBAL MARKOWITZ OPTIMIZER -----------------
def test_global_markowitz_portfolio_optimizer():
    rng = np.random.default_rng(123)
    dates = pd.date_range("2024-01-01", periods=24, freq="MS")
    rows = []
    for idx, code in enumerate(["DXB", "SGP", "LON", "NYC"]):
        val = 400.0 + idx * 120.0
        for d in dates:
            val *= 1.0 + rng.normal(0.004 + idx * 0.001, 0.015 + idx * 0.005)
            rows.append({
                "date": d,
                "city_code": code,
                "median_metric_usd": val,
            })
    df_m = pd.DataFrame(rows)
    res = core.optimize_global_markowitz_portfolio(
        df_m,
        total_capital_usd=1_000_000.0,
        risk_free_rate_pct=4.0,
        max_weight=0.50,
        target_hold_years=5,
        buyer_residency="Foreign Investor",
    )
    assert "error" not in res
    assert len(res["cities"]) == 4
    w_sum = res["max_sharpe"]["allocation_df"]["Optimal Weight (%)"].sum()
    assert 99.0 <= w_sum <= 101.0
    assert res["min_volatility"]["volatility_pct"] <= res["max_sharpe"]["volatility_pct"] + 1e-4
    corr = res["correlation_matrix"].values
    assert np.all((corr >= -1.0001) & (corr <= 1.0001))


# ----------------- MULTI-CITY ECONOMETRICS (SGP, LON, NYC) -----------------
def test_multi_city_hedonic_ols_engines():
    rng = np.random.default_rng(99)
    n = 200
    # Singapore lease decay test
    df_sgp = pd.DataFrame({
        "price_usd": np.exp(7.0 + 0.9 * np.log(rng.uniform(600, 1400, n)) - 0.015 * (2026 - rng.integers(1975, 2022, n)) + rng.normal(0, 0.08, n)),
        "area_sqft": rng.uniform(600, 1400, n),
        "year_built": rng.integers(1975, 2022, n),
        "bedrooms": rng.integers(2, 5, n),
        "district": rng.choice(["Woodlands", "Tampines", "Bishan"], n),
    })
    hed_s = core.run_singapore_lease_decay_ols(df_sgp)
    assert hed_s["n_obs"] == n
    assert "age_decay_pct_per_year" in hed_s

    # London stratified OLS test
    df_lon = pd.DataFrame({
        "price_usd": np.exp(13.0 + 0.35 * (rng.choice([0, 1], n)) + rng.normal(0, 0.2, n)),
        "tenure": rng.choice(["Freehold", "Leasehold"], n),
        "property_type": rng.choice(["Apartment / Flat", "Villa / House", "Townhouse / Terraced"], n),
        "district": rng.choice(["Croydon", "Westminster", "Camden"], n),
    })
    hed_l = core.run_london_stratified_ols(df_lon)
    assert "pure_freehold_premium_pct" in hed_l
    assert hed_l["n_obs"] == n
