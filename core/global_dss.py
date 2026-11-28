"""Global 5-City Cross-Border Tax Arbitrage & Empirical Multi-City Markowitz Optimizer (DXB, SGP, LON, NYC, JKT)."""

from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.optimize import minimize

GLOBAL_CITY_PROFILES: dict[str, dict] = {
    "DXB": {
        "city": "Dubai",
        "country": "UAE",
        "currency": "AED",
        "central_bank": "CBUAE",
        "typical_mortgage_rate_pct": 5.25,
        "local_entry_tax_pct": 4.0,
        "foreign_surcharge_pct": 0.0,
        "rental_income_tax_pct": 0.0,
        "annual_opex_drag_pct": 1.7,
        "default_gross_yield_pct": 7.4,
        "indicative_appreciation_pct": 5.2,
        "regulatory_note": "4% DLD transfer fee; 0% residential rental tax; indicative AED 2M (~$544.5k) Golden Visa threshold.",
    },
    "SGP": {
        "city": "Singapore",
        "country": "Singapore",
        "currency": "SGD",
        "central_bank": "MAS (SORA)",
        "typical_mortgage_rate_pct": 3.50,
        "local_entry_tax_pct": 4.0,
        "foreign_surcharge_pct": 60.0,
        "rental_income_tax_pct": 15.0,
        "annual_opex_drag_pct": 1.0,
        "default_gross_yield_pct": 6.0,
        "indicative_appreciation_pct": 4.5,
        "regulatory_note": "Official HDB deeds via data.gov.sg; 60% Foreigner ABSD vs ~4% Citizen 1st-property BSD.",
    },
    "LON": {
        "city": "London",
        "country": "United Kingdom",
        "currency": "GBP",
        "central_bank": "Bank of England",
        "typical_mortgage_rate_pct": 5.00,
        "local_entry_tax_pct": 5.0,
        "foreign_surcharge_pct": 5.0,
        "rental_income_tax_pct": 20.0,
        "annual_opex_drag_pct": 1.2,
        "default_gross_yield_pct": 4.8,
        "indicative_appreciation_pct": 3.8,
        "regulatory_note": "UK HM Land Registry official deeds; SDLT + non-UK resident & additional dwelling surcharges.",
    },
    "NYC": {
        "city": "New York City",
        "country": "United States",
        "currency": "USD",
        "central_bank": "Federal Reserve",
        "typical_mortgage_rate_pct": 6.50,
        "local_entry_tax_pct": 2.5,
        "foreign_surcharge_pct": 0.5,
        "rental_income_tax_pct": 24.0,
        "annual_opex_drag_pct": 2.0,
        "default_gross_yield_pct": 4.6,
        "indicative_appreciation_pct": 4.2,
        "regulatory_note": "NYC DOF official rolling sales; elevated property taxes & HOA charges compress net yield.",
    },
    "JKT": {
        "city": "Jakarta (Jabodetabek)",
        "country": "Indonesia",
        "currency": "IDR",
        "central_bank": "Bank Indonesia (BI-Rate)",
        "typical_mortgage_rate_pct": 8.50,
        "local_entry_tax_pct": 6.5,
        "foreign_surcharge_pct": 0.0,
        "rental_income_tax_pct": 10.0,
        "annual_opex_drag_pct": 1.0,
        "default_gross_yield_pct": 5.5,
        "indicative_appreciation_pct": 4.8,
        "regulatory_note": "5% BPHTB + ~1.5% notary; 10% PPh Final rental tax; foreigners restricted to Hak Pakai.",
    },
}


def simulate_cross_border_arbitrage(
    total_capital_usd: float = 500_000.0,
    buyer_residency: str = "Foreign Investor",
    hold_years: int = 5,
    empirical_yields: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Compare identical USD capital deployed across DXB, SGP, LON, NYC, and JKT under indicative tax rules."""
    capital = max(50_000.0, float(total_capital_usd))
    is_foreign = "foreign" in buyer_residency.lower()
    rows = []

    for code, prof in GLOBAL_CITY_PROFILES.items():
        gross_yield_pct = (
            float(empirical_yields[code])
            if empirical_yields and code in empirical_yields and empirical_yields[code] > 0
            else prof["default_gross_yield_pct"]
        )
        entry_tax_pct = prof["local_entry_tax_pct"] + (prof["foreign_surcharge_pct"] if is_foreign else 0.0)
        net_property_usd = capital / (1.0 + entry_tax_pct / 100.0)
        upfront_tax_usd = capital - net_property_usd

        pre_tax_net_yield_pct = max(0.0, gross_yield_pct - prof["annual_opex_drag_pct"])
        post_tax_net_yield_pct = pre_tax_net_yield_pct * (1.0 - prof["rental_income_tax_pct"] / 100.0)

        annual_net_rent_usd = net_property_usd * (post_tax_net_yield_pct / 100.0)
        breakeven_tax_years = (upfront_tax_usd / annual_net_rent_usd) if annual_net_rent_usd > 0 else np.nan

        terminal_prop_usd = net_property_usd * ((1.0 + prof["indicative_appreciation_pct"] / 100.0) ** hold_years)
        total_terminal_wealth_usd = terminal_prop_usd + annual_net_rent_usd * hold_years
        total_net_roi_pct = ((total_terminal_wealth_usd - capital) / capital) * 100.0
        net_cagr_pct = (((total_terminal_wealth_usd / capital) ** (1.0 / hold_years)) - 1.0) * 100.0

        rows.append({
            "City Code": code,
            "City": prof["city"],
            "Currency": prof["currency"],
            "Upfront Tax Friction (%)": round(entry_tax_pct, 1),
            "Upfront Tax Cost (USD)": round(upfront_tax_usd, 0),
            "Net Asset Purchased (USD)": round(net_property_usd, 0),
            "Gross Yield (%)": round(gross_yield_pct, 2),
            "Post-Tax Net Yield (%)": round(post_tax_net_yield_pct, 2),
            "Annual Post-Tax Rent (USD)": round(annual_net_rent_usd, 0),
            "Tax Friction Breakeven (Yrs)": round(float(breakeven_tax_years), 1) if pd.notna(breakeven_tax_years) else None,
            f"{hold_years}yr Total Net Wealth (USD)": round(total_terminal_wealth_usd, 0),
            f"{hold_years}yr Net ROI (%)": round(total_net_roi_pct, 1),
            "Net CAGR (%/yr)": round(net_cagr_pct, 2),
            "Typical Mortgage Rate (%)": prof["typical_mortgage_rate_pct"],
            "Regulatory Notes": prof["regulatory_note"],
        })

    return pd.DataFrame(rows).sort_values("Net CAGR (%/yr)", ascending=False).reset_index(drop=True)


def optimize_global_markowitz_portfolio(
    global_monthly_df: pd.DataFrame,
    total_capital_usd: float = 1_000_000.0,
    risk_free_rate_pct: float = 4.0,
    max_weight: float = 0.50,
    target_hold_years: int = 5,
    buyer_residency: str = "Foreign Investor",
    empirical_yields: dict[str, float] | None = None,
) -> dict:
    """Cross-Border Markowitz Mean-Variance Optimizer (SLSQP) using empirical monthly USD covariance."""
    df = global_monthly_df.dropna(subset=["date", "city_code", "median_metric_usd"]).copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])

    piv = df.pivot_table(index="date", columns="city_code", values="median_metric_usd", aggfunc="median").sort_index()
    valid_cities = [c for c in piv.columns if piv[c].notna().sum() >= 6]
    if len(valid_cities) < 2:
        return {"error": "Insufficient multi-city time-series overlap for global Markowitz optimization."}

    piv = piv[valid_cities].ffill().bfill()
    ret_df = piv.pct_change().replace([np.inf, -np.inf], np.nan).dropna().clip(lower=-0.12, upper=0.12)
    n_assets = len(valid_cities)

    is_foreign = "foreign" in buyer_residency.lower()
    net_yields, city_names = [], []
    for code in valid_cities:
        prof = GLOBAL_CITY_PROFILES.get(code, {})
        city_names.append(prof.get("city", code))
        gy = float(empirical_yields[code]) if empirical_yields and code in empirical_yields else prof.get("default_gross_yield_pct", 5.0)
        pre_net = max(0.0, gy - prof.get("annual_opex_drag_pct", 1.2))
        post_net = pre_net * (1.0 - prof.get("rental_income_tax_pct", 10.0) / 100.0)
        entry_tax = prof.get("local_entry_tax_pct", 4.0) + (prof.get("foreign_surcharge_pct", 0.0) if is_foreign else 0.0)
        net_yields.append((post_net - entry_tax / max(target_hold_years, 1)) / 100.0)

    net_yield_vec = np.array(net_yields, dtype=float)
    ann_cap_ret = np.clip((ret_df.mean() * 12.0).values, -0.04, 0.12)
    mu = ann_cap_ret + net_yield_vec
    cov = (ret_df.cov() * 12.0).values + np.eye(n_assets) * 1e-4
    corr_df = ret_df.corr()
    corr_df.index = city_names
    corr_df.columns = city_names

    rf = risk_free_rate_pct / 100.0
    cap_bound = max(max_weight, 1.0 / n_assets + 0.02)
    bounds = tuple((0.0, cap_bound) for _ in range(n_assets))
    w0 = np.ones(n_assets) / n_assets
    sum_con = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}

    def p_vol(w): return float(np.sqrt(np.dot(w.T, np.dot(cov, w))))
    def p_ret(w): return float(np.dot(w, mu))
    def neg_sharpe(w): return -(p_ret(w) - rf) / (p_vol(w) + 1e-9)

    r_minv = minimize(p_vol, w0, method="SLSQP", bounds=bounds, constraints=[sum_con])
    r_shp = minimize(neg_sharpe, w0, method="SLSQP", bounds=bounds, constraints=[sum_con])
    w_minv = r_minv.x if r_minv.success else w0
    w_shp = r_shp.x if r_shp.success else w0

    f_vols, f_rets = [], []
    r_lo, r_hi = p_ret(w_minv), float(np.max(mu) * 0.99)
    if r_hi > r_lo + 1e-4:
        for tr in np.linspace(r_lo, r_hi, 20):
            r_pt = minimize(p_vol, w_shp, method="SLSQP", bounds=bounds, constraints=[sum_con, {"type": "eq", "fun": lambda w, t=tr: p_ret(w) - t}])
            if r_pt.success:
                f_vols.append(p_vol(r_pt.x) * 100.0)
                f_rets.append(tr * 100.0)

    def _tbl(w):
        return pd.DataFrame([
            {
                "City": city_names[i], "Code": valid_cities[i],
                "Optimal Weight (%)": round(float(w[i] * 100.0), 1),
                "Capital Allocated (USD)": round(float(w[i] * total_capital_usd), 0),
                "Net Yield (After Tax Drag %)": round(float(net_yield_vec[i] * 100.0), 2),
                "Hist. USD Apprec. (%/yr)": round(float(ann_cap_ret[i] * 100.0), 2),
                "Total Net Expected Return (%/yr)": round(float(mu[i] * 100.0), 2),
                "Annualized Volatility (%)": round(float(np.sqrt(cov[i, i]) * 100.0), 2),
            }
            for i in range(n_assets)
        ]).sort_values("Optimal Weight (%)", ascending=False).reset_index(drop=True)

    return {
        "n_months": int(len(ret_df)),
        "cities": city_names,
        "correlation_matrix": corr_df,
        "frontier": {"volatility_pct": f_vols, "return_pct": f_rets},
        "assets": pd.DataFrame({
            "City": city_names, "Code": valid_cities,
            "Expected Return (%)": mu * 100.0, "Volatility (%)": np.sqrt(np.diag(cov)) * 100.0,
        }),
        "max_sharpe": {
            "expected_return_pct": p_ret(w_shp) * 100.0,
            "volatility_pct": p_vol(w_shp) * 100.0,
            "sharpe_ratio": (p_ret(w_shp) - rf) / (p_vol(w_shp) + 1e-9),
            "terminal_wealth_usd": float(total_capital_usd * ((1.0 + p_ret(w_shp)) ** target_hold_years)),
            "allocation_df": _tbl(w_shp),
        },
        "min_volatility": {
            "expected_return_pct": p_ret(w_minv) * 100.0,
            "volatility_pct": p_vol(w_minv) * 100.0,
            "sharpe_ratio": (p_ret(w_minv) - rf) / (p_vol(w_minv) + 1e-9),
            "terminal_wealth_usd": float(total_capital_usd * ((1.0 + p_ret(w_minv)) ** target_hold_years)),
            "allocation_df": _tbl(w_minv),
        },
    }
