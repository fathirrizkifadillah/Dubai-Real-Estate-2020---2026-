"""Financial cash-flow modeling, 2D DSCR stress testing, Markowitz Dubai optimizer, deal screening, and local explainability."""

from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from core.formatting import DLD_TRANSFER_FEE_PCT, GOLDEN_VISA_THRESHOLD_USD


def calculate_mortgage_emi(loan_amount_usd: float, annual_rate_pct: float, tenor_years: int) -> float:
    """Compute standard monthly Equated Monthly Installment (EMI) with 0% interest edge-case support."""
    if loan_amount_usd <= 0 or tenor_years <= 0:
        return 0.0
    n = int(tenor_years * 12)
    if annual_rate_pct <= 0:
        return float(loan_amount_usd / n)
    r = (annual_rate_pct / 100.0) / 12.0
    return float(loan_amount_usd * (r * (1.0 + r) ** n) / ((1.0 + r) ** n - 1.0))


def simulate_buy_to_let_cashflow(
    purchase_price_usd: float,
    annual_rent_usd: float,
    property_size_sqft: float,
    down_payment_pct: float = 25.0,
    mortgage_rate_pct: float = 5.25,
    loan_tenor_years: int = 25,
    service_charge_usd_per_sqft: float = 4.0,
    vacancy_maintenance_pct: float = 5.0,
) -> dict[str, float | None]:
    """Buy-to-let cash-flow and investment return simulator accounting for service charges, vacancy, and 4% DLD fee."""
    down_pct = max(0.0, min(100.0, float(down_payment_pct)))
    vac_pct = max(0.0, min(100.0, float(vacancy_maintenance_pct)))
    size_sqft = max(0.0, float(property_size_sqft))

    loan_amount_usd = purchase_price_usd * (1.0 - down_pct / 100.0)
    monthly_emi_usd = calculate_mortgage_emi(loan_amount_usd, mortgage_rate_pct, loan_tenor_years)
    annual_mortgage_usd = monthly_emi_usd * 12.0

    effective_rent_usd = annual_rent_usd * (1.0 - (vac_pct / 100.0))
    annual_service_charge_usd = service_charge_usd_per_sqft * size_sqft
    net_operating_income_usd = effective_rent_usd - annual_service_charge_usd
    net_annual_cashflow_usd = net_operating_income_usd - annual_mortgage_usd

    gross_yield_pct = (annual_rent_usd / purchase_price_usd * 100.0) if purchase_price_usd > 0 else 0.0
    net_yield_pct = (net_operating_income_usd / purchase_price_usd * 100.0) if purchase_price_usd > 0 else 0.0
    initial_equity_usd = purchase_price_usd * (down_pct / 100.0) + (purchase_price_usd * DLD_TRANSFER_FEE_PCT)
    cash_on_cash_pct = (net_annual_cashflow_usd / initial_equity_usd * 100.0) if initial_equity_usd > 0 else 0.0
    payback_years = (initial_equity_usd / net_annual_cashflow_usd) if net_annual_cashflow_usd > 0 else None

    return {
        "loan_amount_usd": loan_amount_usd,
        "monthly_emi_usd": monthly_emi_usd,
        "annual_mortgage_usd": annual_mortgage_usd,
        "effective_rent_usd": effective_rent_usd,
        "annual_service_charge_usd": annual_service_charge_usd,
        "net_operating_income_usd": net_operating_income_usd,
        "net_annual_cashflow_usd": net_annual_cashflow_usd,
        "gross_yield_pct": gross_yield_pct,
        "net_yield_pct": net_yield_pct,
        "initial_equity_usd": initial_equity_usd,
        "cash_on_cash_pct": cash_on_cash_pct,
        "payback_years": payback_years,
    }


def explain_valuation_prediction(
    pipeline,
    input_row: pd.DataFrame,
    reference_row: pd.DataFrame,
    feature_labels: dict[str, str] | None = None,
) -> dict:
    """Symmetrized 2-path Shapley local attribution normalized so Base + sum(Contributions) == Predicted Price."""
    base_pred = float(np.expm1(pipeline.predict(reference_row)[0]))
    target_pred = float(np.expm1(pipeline.predict(input_row)[0]))
    total_delta = target_pred - base_pred

    raw_contribs: dict[str, float] = {}
    for col in list(input_row.columns):
        fwd = reference_row.copy()
        fwd[col] = input_row[col].values
        delta_fwd = float(np.expm1(pipeline.predict(fwd)[0])) - base_pred

        bwd = input_row.copy()
        bwd[col] = reference_row[col].values
        delta_bwd = target_pred - float(np.expm1(pipeline.predict(bwd)[0]))

        raw_contribs[col] = 0.5 * (delta_fwd + delta_bwd)

    raw_sum = sum(raw_contribs.values())
    scaled = {k: v * (total_delta / raw_sum) for k, v in raw_contribs.items()} if abs(raw_sum) > 1e-6 else raw_contribs

    rows = [
        {
            "feature_key": col,
            "Feature": feature_labels.get(col, col) if feature_labels else col,
            "Input Value": str(input_row[col].iloc[0]),
            "Reference Value": str(reference_row[col].iloc[0]),
            "Contribution (USD)": float(val),
        }
        for col, val in scaled.items()
    ]
    attrib_df = pd.DataFrame(rows).sort_values("Contribution (USD)", key=lambda s: s.abs(), ascending=False).reset_index(drop=True)
    return {
        "base_value_usd": base_pred,
        "predicted_value_usd": target_pred,
        "total_delta_usd": total_delta,
        "attributions": attrib_df,
    }


def screen_deal_opportunity(
    asking_price_usd: float,
    area_sqft: float,
    fair_price_usd: float,
    q10_price_usd: float | None = None,
    q90_price_usd: float | None = None,
    corridor_pct: float = 15.0,
) -> dict:
    """Screen a listing asking price against AVM fair value and heteroskedastic [Q10, Q90] intervals."""
    gap_pct = ((asking_price_usd - fair_price_usd) / fair_price_usd) * 100.0 if fair_price_usd > 0 else 0.0
    lower_bound = q10_price_usd if q10_price_usd is not None else fair_price_usd * (1.0 - corridor_pct / 100.0)
    upper_bound = q90_price_usd if q90_price_usd is not None else fair_price_usd * (1.0 + corridor_pct / 100.0)

    if asking_price_usd < lower_bound or gap_pct <= -corridor_pct:
        verdict, signal, badge_color = "Undervalued", "Potential Discount Below Band", "#0F766E"
    elif asking_price_usd > upper_bound or gap_pct >= corridor_pct:
        verdict, signal, badge_color = "Overpriced", "Above Fair Band — Negotiate", "#B91C1C"
    else:
        verdict, signal, badge_color = "Fair Value", "Within Market Valuation Band", "#1D4ED8"

    return {
        "verdict": verdict,
        "signal": signal,
        "badge_color": badge_color,
        "asking_price_usd": float(asking_price_usd),
        "fair_price_usd": float(fair_price_usd),
        "q10_price_usd": float(lower_bound),
        "q90_price_usd": float(upper_bound),
        "gap_pct": float(gap_pct),
        "asking_psf_usd": float(asking_price_usd / max(area_sqft, 1.0)),
        "fair_psf_usd": float(fair_price_usd / max(area_sqft, 1.0)),
    }


def stress_test_cashflow(
    purchase_price_usd: float,
    annual_rent_usd: float,
    property_size_sqft: float,
    base_mortgage_rate_pct: float = 5.25,
    rate_shock_bps: float = 150.0,
    base_vacancy_pct: float = 5.0,
    rental_correction_pct: float = 10.0,
    down_payment_pct: float = 25.0,
    loan_tenor_years: int = 25,
    service_charge_usd_per_sqft: float = 4.0,
) -> dict[str, float | str]:
    """Simulate adverse interest-rate and rental shocks on leveraged buy-to-let investments (DSCR)."""
    down_pct = max(0.0, min(100.0, float(down_payment_pct)))
    loan_amount_usd = purchase_price_usd * (1.0 - down_pct / 100.0)
    initial_equity_usd = purchase_price_usd * (down_pct / 100.0) + (purchase_price_usd * DLD_TRANSFER_FEE_PCT)
    annual_service_charge_usd = service_charge_usd_per_sqft * max(0.0, float(property_size_sqft))

    base_emi = calculate_mortgage_emi(loan_amount_usd, base_mortgage_rate_pct, loan_tenor_years)
    base_annual_mortgage = base_emi * 12.0
    base_noi = annual_rent_usd * (1.0 - base_vacancy_pct / 100.0) - annual_service_charge_usd
    base_annual_cf = base_noi - base_annual_mortgage
    base_dscr = (base_noi / base_annual_mortgage) if base_annual_mortgage > 0 else 999.0
    base_coc_pct = (base_annual_cf / initial_equity_usd * 100.0) if initial_equity_usd > 0 else 0.0

    stressed_rate = base_mortgage_rate_pct + (rate_shock_bps / 100.0)
    stressed_emi = calculate_mortgage_emi(loan_amount_usd, stressed_rate, loan_tenor_years)
    stressed_annual_mortgage = stressed_emi * 12.0
    stressed_noi = annual_rent_usd * (1.0 - rental_correction_pct / 100.0) * (1.0 - base_vacancy_pct / 100.0) - annual_service_charge_usd
    stressed_annual_cf = stressed_noi - stressed_annual_mortgage
    stressed_dscr = (stressed_noi / stressed_annual_mortgage) if stressed_annual_mortgage > 0 else 999.0
    stressed_coc_pct = (stressed_annual_cf / initial_equity_usd * 100.0) if initial_equity_usd > 0 else 0.0

    vac_mult = 1.0 - (base_vacancy_pct / 100.0)
    if vac_mult > 0 and annual_rent_usd > 0:
        rent_breakeven = (base_annual_mortgage + annual_service_charge_usd) / vac_mult
        breakeven_drop_pct = max(0.0, ((annual_rent_usd - rent_breakeven) / annual_rent_usd) * 100.0)
    else:
        breakeven_drop_pct = 0.0

    if base_annual_mortgage <= 0:
        risk_verdict, verdict_color, action_directive = "Unlevered (Debt-Free)", "#0F766E", "100% equity purchase; zero interest-rate debt exposure."
    elif stressed_dscr >= 1.25 and stressed_annual_cf > 0:
        risk_verdict, verdict_color, action_directive = "Resilient (Healthy Buffer)", "#0F766E", "High debt-service buffer; resilient to adverse rate and rent shocks."
    elif stressed_dscr >= 1.00 and stressed_annual_cf >= 0:
        risk_verdict, verdict_color, action_directive = "Marginal Buffer (Moderate Risk)", "#B45309", "Cash flow remains positive but sensitive; maintain liquidity reserves."
    else:
        risk_verdict, verdict_color, action_directive = "Cash Deficit Warning (High Risk)", "#B91C1C", "Stressed debt service exceeds net rental income; higher down payment advised."

    return {
        "initial_equity_usd": initial_equity_usd, "loan_amount_usd": loan_amount_usd,
        "base_mortgage_rate_pct": base_mortgage_rate_pct, "base_monthly_emi_usd": base_emi,
        "base_annual_mortgage_usd": base_annual_mortgage, "base_noi_usd": base_noi,
        "base_annual_cashflow_usd": base_annual_cf, "base_dscr": base_dscr, "base_coc_pct": base_coc_pct,
        "stressed_rate_pct": stressed_rate, "stressed_monthly_emi_usd": stressed_emi,
        "stressed_annual_mortgage_usd": stressed_annual_mortgage, "stressed_noi_usd": stressed_noi,
        "stressed_annual_cashflow_usd": stressed_annual_cf, "stressed_dscr": stressed_dscr, "stressed_coc_pct": stressed_coc_pct,
        "cashflow_gap_usd": stressed_annual_cf - base_annual_cf, "dscr_gap": stressed_dscr - base_dscr,
        "breakeven_drop_pct": breakeven_drop_pct, "risk_verdict": risk_verdict,
        "verdict_color": verdict_color, "action_directive": action_directive,
    }


def compute_dscr_stress_matrix(
    purchase_price_usd: float,
    annual_rent_usd: float,
    property_size_sqft: float,
    base_mortgage_rate_pct: float = 5.25,
    down_payment_pct: float = 25.0,
    loan_tenor_years: int = 25,
    service_charge_usd_per_sqft: float = 4.0,
    base_vacancy_pct: float = 5.0,
    rate_shocks_bps: list[int] | None = None,
    rent_drops_pct: list[int] | None = None,
) -> pd.DataFrame:
    """Compute a 2D sensitivity matrix of stressed DSCR across interest rate hikes and rental drops."""
    rate_shocks_bps = rate_shocks_bps or [0, 50, 100, 150, 200, 250, 300]
    rent_drops_pct = rent_drops_pct or [0, 5, 10, 15, 20, 25, 30]
    matrix = {}
    for drop in rent_drops_pct:
        matrix[f"-{drop}% Rent"] = [
            min(float(stress_test_cashflow(
                purchase_price_usd=purchase_price_usd, annual_rent_usd=annual_rent_usd,
                property_size_sqft=property_size_sqft, base_mortgage_rate_pct=base_mortgage_rate_pct,
                rate_shock_bps=float(shock), base_vacancy_pct=base_vacancy_pct,
                rental_correction_pct=float(drop), down_payment_pct=down_payment_pct,
                loan_tenor_years=loan_tenor_years, service_charge_usd_per_sqft=service_charge_usd_per_sqft,
            )["stressed_dscr"]), 5.0)
            for shock in rate_shocks_bps
        ]
    return pd.DataFrame(matrix, index=[f"+{s} bps" for s in rate_shocks_bps])


def optimize_markowitz_portfolio(
    area_prices_df: pd.DataFrame,
    total_capital_usd: float = 1_000_000.0,
    risk_free_rate_pct: float = 4.0,
    max_weight: float = 0.40,
    top_n_zones: int = 10,
    target_hold_years: int = 5,
) -> dict:
    """Constrained Markowitz Mean-Variance Portfolio Optimizer (SLSQP) on Dubai empirical district monthly returns."""
    df = area_prices_df.dropna(subset=["zone", "secondary_price_per_sqft_usd"]).copy()
    if "date" not in df.columns:
        df["date"] = pd.to_datetime(df["year_month"], errors="coerce")

    zone_monthly = df.groupby(["date", "zone"]).agg(
        price_psf=("secondary_price_per_sqft_usd", "median"),
        rent_psf=("rental_price_per_sqft_annual_usd", "median"),
    ).reset_index()

    pivot_p = zone_monthly.pivot(index="date", columns="zone", values="price_psf").sort_index()
    valid_counts = pivot_p.notna().sum().sort_values(ascending=False)
    selected_zones = valid_counts[valid_counts >= 24].head(top_n_zones).index.tolist()
    pivot_p = pivot_p[selected_zones].ffill().dropna()
    monthly_ret = pivot_p.pct_change().dropna()
    n_assets = len(selected_zones)
    if n_assets < 3 or len(monthly_ret) < 12:
        return {"error": "Insufficient district return history for Markowitz optimization."}

    ann_cap_ret = monthly_ret.mean() * 12.0
    recent_rent = (
        zone_monthly[zone_monthly["date"] >= zone_monthly["date"].max() - pd.DateOffset(months=12)]
        .groupby("zone").agg(price_psf=("price_psf", "median"), rent_psf=("rent_psf", "median"))
    )
    net_yield_vec = np.array([
        max(0.0, (float(recent_rent.loc[z, "rent_psf"]) * 0.95 - 4.0) / float(recent_rent.loc[z, "price_psf"]))
        if z in recent_rent.index and recent_rent.loc[z, "price_psf"] > 0 else 0.055
        for z in selected_zones
    ], dtype=float)
    cap_ret_vec = np.clip(ann_cap_ret.values, -0.05, 0.12)
    mu = cap_ret_vec + net_yield_vec
    cov = (monthly_ret.cov() * 12.0).values + np.eye(n_assets) * 1e-6

    rf = risk_free_rate_pct / 100.0
    bounds = tuple((0.0, max(max_weight, 1.0 / n_assets + 0.01)) for _ in range(n_assets))
    w0 = np.ones(n_assets) / n_assets
    sum_con = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}

    def port_vol(w): return float(np.sqrt(np.dot(w.T, np.dot(cov, w))))
    def port_ret(w): return float(np.dot(w, mu))
    def neg_sharpe(w): return -(port_ret(w) - rf) / (port_vol(w) + 1e-9)

    r_minv = minimize(port_vol, w0, method="SLSQP", bounds=bounds, constraints=[sum_con])
    r_shp = minimize(neg_sharpe, w0, method="SLSQP", bounds=bounds, constraints=[sum_con])
    w_minv = r_minv.x if r_minv.success else w0
    w_shp = r_shp.x if r_shp.success else w0

    f_vols, f_rets = [], []
    r_lo, r_hi = port_ret(w_minv), float(np.max(mu) * 0.98)
    if r_hi > r_lo + 1e-4:
        for tr in np.linspace(r_lo, r_hi, 24):
            r_opt = minimize(port_vol, w_shp, method="SLSQP", bounds=bounds, constraints=[sum_con, {"type": "eq", "fun": lambda w, t=tr: port_ret(w) - t}])
            if r_opt.success:
                f_vols.append(port_vol(r_opt.x) * 100.0)
                f_rets.append(tr * 100.0)

    def _tbl(w):
        return pd.DataFrame([
            {
                "District Zone": selected_zones[i],
                "Optimal Weight (%)": round(float(w[i] * 100.0), 1),
                "Capital Allocated (USD)": float(w[i] * total_capital_usd),
                "Empirical Net Yield (%)": round(float(net_yield_vec[i] * 100.0), 2),
                "Hist. Cap. Appreciation (%)": round(float(cap_ret_vec[i] * 100.0), 2),
                "Total Expected Return (%)": round(float(mu[i] * 100.0), 2),
                "Annualized Volatility (%)": round(float(np.sqrt(cov[i, i]) * 100.0), 2),
            }
            for i in range(n_assets) if w[i] >= 0.005
        ]).sort_values("Optimal Weight (%)", ascending=False).reset_index(drop=True)

    return {
        "total_capital_usd": float(total_capital_usd),
        "is_golden_visa": bool(total_capital_usd >= GOLDEN_VISA_THRESHOLD_USD),
        "risk_free_rate_pct": float(risk_free_rate_pct),
        "n_months_history": int(len(monthly_ret)),
        "max_sharpe": {
            "expected_return_pct": port_ret(w_shp) * 100.0,
            "volatility_pct": port_vol(w_shp) * 100.0,
            "sharpe_ratio": (port_ret(w_shp) - rf) / (port_vol(w_shp) + 1e-9),
            "blended_net_yield_pct": float(np.dot(w_shp, net_yield_vec) * 100.0),
            "terminal_wealth_usd": float(total_capital_usd * ((1.0 + port_ret(w_shp)) ** target_hold_years)),
            "allocation_df": _tbl(w_shp),
        },
        "min_volatility": {
            "expected_return_pct": port_ret(w_minv) * 100.0,
            "volatility_pct": port_vol(w_minv) * 100.0,
            "sharpe_ratio": (port_ret(w_minv) - rf) / (port_vol(w_minv) + 1e-9),
            "blended_net_yield_pct": float(np.dot(w_minv, net_yield_vec) * 100.0),
            "terminal_wealth_usd": float(total_capital_usd * ((1.0 + port_ret(w_minv)) ** target_hold_years)),
            "allocation_df": _tbl(w_minv),
        },
        "frontier": {"volatility_pct": f_vols, "return_pct": f_rets},
        "assets": pd.DataFrame({
            "Zone": selected_zones, "Expected Return (%)": mu * 100.0,
            "Volatility (%)": np.sqrt(np.diag(cov)) * 100.0, "Net Yield (%)": net_yield_vec * 100.0,
        }),
    }


def simulate_portfolio_allocation(total_capital_usd: float, risk_archetype: str, target_hold_years: int = 5) -> dict:
    """Rule-based scenario modeler across strategic Dubai cluster archetypes (distinct from Markowitz SLSQP)."""
    total_capital = max(100_000.0, float(total_capital_usd))
    is_golden_visa = total_capital >= GOLDEN_VISA_THRESHOLD_USD

    if "Cash-Flow" in risk_archetype:
        cf_w, cg_w, appr, gy, ny = 0.85, 0.15, 3.5, 8.85, 7.15
        desc = "Prioritizes rental cash distributions through higher-yielding transit corridor districts."
        assets = [
            {"Asset Type": "1-Bed Apartment", "District Target": "Jumeirah Village Circle (JVC)", "Allocation Share": "45%", "Target Yield": "8.9% Gross", "Role": "High Cash Yield"},
            {"Asset Type": "2-Bed Apartment", "District Target": "Al Furjan / Discovery Gardens", "Allocation Share": "40%", "Target Yield": "8.6% Gross", "Role": "Stable Tenancy"},
            {"Asset Type": "Studio Unit", "District Target": "Dubai Silicon Oasis", "Allocation Share": "15%", "Target Yield": "9.1% Gross", "Role": "High Liquidity"},
        ]
    elif "Capital Growth" in risk_archetype:
        cf_w, cg_w, appr, gy, ny = 0.15, 0.85, 6.8, 5.60, 4.25
        desc = "Focuses on scarce prime waterfront and downtown districts with strong resale liquidity."
        assets = [
            {"Asset Type": "2-Bed Waterfront", "District Target": "Dubai Marina / Palm Jumeirah", "Allocation Share": "55%", "Target Yield": "5.4% Gross", "Role": "Prime Capital Growth"},
            {"Asset Type": "1-Bed High-Floor", "District Target": "Downtown Dubai", "Allocation Share": "30%", "Target Yield": "5.8% Gross", "Role": "Core Prime"},
            {"Asset Type": "Off-Plan Launch", "District Target": "Dubai Hills Estate (Emaar)", "Allocation Share": "15%", "Target Yield": "6.2% Gross", "Role": "Development Step-Up"},
        ]
    else:
        cf_w, cg_w, appr, gy, ny = 0.50, 0.50, 5.2, 7.20, 5.70
        desc = "Balanced barbell combining dependable rental income with core appreciation."
        assets = [
            {"Asset Type": "2-Bed Core", "District Target": "Business Bay / Downtown Fringe", "Allocation Share": "40%", "Target Yield": "6.8% Gross", "Role": "Balanced Growth"},
            {"Asset Type": "1-Bed Yield Anchor", "District Target": "Jumeirah Village Circle (JVC)", "Allocation Share": "35%", "Target Yield": "8.8% Gross", "Role": "Cash-Flow Anchor"},
            {"Asset Type": "Off-Plan Tier 1", "District Target": "Dubai Creek Harbour", "Allocation Share": "25%", "Target Yield": "6.5% Gross", "Role": "Development Equity"},
        ]

    ann_rent = total_capital * (ny / 100.0)
    cum_rent = ann_rent * target_hold_years
    term_val = total_capital * ((1.0 + appr / 100.0) ** target_hold_years)
    cap_gain = term_val - total_capital
    tot_gain = cum_rent + cap_gain
    tot_roi = (tot_gain / total_capital) * 100.0
    irr = ((1.0 + tot_roi / 100.0) ** (1.0 / target_hold_years) - 1.0) * 100.0

    return {
        "total_capital_usd": total_capital, "risk_archetype": risk_archetype, "target_hold_years": target_hold_years,
        "is_golden_visa": is_golden_visa, "cf_weight": cf_w, "cg_weight": cg_w,
        "annual_appreciation_pct": appr, "gross_yield_pct": gy, "net_yield_pct": ny,
        "annual_net_rental_usd": ann_rent, "cumulative_net_rental_usd": cum_rent,
        "terminal_asset_value_usd": term_val, "capital_gain_usd": cap_gain,
        "total_net_gain_usd": tot_gain, "total_roi_pct": tot_roi, "annualized_irr_pct": irr,
        "description": desc, "recommended_assets": assets,
    }


optimize_portfolio_allocation = simulate_portfolio_allocation
