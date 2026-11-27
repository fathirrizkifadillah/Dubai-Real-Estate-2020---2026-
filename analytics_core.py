"""
Shared Analytics, Econometrics, Optimization & Financial Engine for KHOR DXB (2020-2026).
Provides authoritative calculations, HC3 hedonic econometrics, Markowitz efficient frontier
optimization, local valuation attribution, DSCR stress matrices, and unit conversions
shared across the Streamlit multipage platform, training pipeline, and Jupyter notebook.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from scipy.spatial.distance import cdist

# ----------------- CONSTANTS & CONVERSIONS -----------------
AED_PEG: float = 3.6725
SQFT_TO_M2: float = 0.092903
M2_TO_SQFT: float = 1.0 / SQFT_TO_M2
DLD_TRANSFER_FEE_PCT: float = 0.04  # 4% Dubai Land Department standard purchase transfer fee
GOLDEN_VISA_THRESHOLD_USD: float = 544_500.0  # ~AED 2,000,000 indicative threshold


def convert_currency(usd_amount: float | np.ndarray, to_aed: bool = False) -> float | np.ndarray:
    """Convert USD amount to AED if requested, or keep in USD."""
    mult = AED_PEG if to_aed else 1.0
    return usd_amount * mult


def convert_area(area_sqft: float | np.ndarray, to_m2: bool = False) -> float | np.ndarray:
    """Convert square feet to square meters if requested."""
    factor = SQFT_TO_M2 if to_m2 else 1.0
    return area_sqft * factor


def convert_rate(usd_per_sqft: float | np.ndarray, to_aed: bool = False, to_m2: bool = False) -> float | np.ndarray:
    """Convert USD/sqft to target currency and area unit."""
    curr_mult = AED_PEG if to_aed else 1.0
    area_factor = M2_TO_SQFT if to_m2 else 1.0
    return usd_per_sqft * curr_mult * area_factor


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
        elif abs(val) >= 1_000:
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


# ----------------- FINANCIAL & CASH-FLOW MODELING -----------------
def calculate_mortgage_emi(loan_amount_usd: float, annual_rate_pct: float, tenor_years: int) -> float:
    """
    Compute standard monthly Equated Monthly Installment (EMI) for real estate financing.
    Formula: EMI = P * r * (1 + r)^n / ((1 + r)^n - 1).
    Handles 0% interest rate via straight-line principal amortization.
    """
    if loan_amount_usd <= 0 or tenor_years <= 0:
        return 0.0
    n = int(tenor_years * 12)
    if annual_rate_pct <= 0:
        return float(loan_amount_usd / n)
    r = (annual_rate_pct / 100.0) / 12.0
    emi = loan_amount_usd * (r * (1.0 + r) ** n) / ((1.0 + r) ** n - 1.0)
    return float(emi)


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
    """
    Authoritative buy-to-let cash-flow and investment return simulator.
    Accounts for operational service charges, maintenance & vacancy leakage, and 4% DLD transfer fee.
    """
    down_pct = max(0.0, min(100.0, float(down_payment_pct)))
    vac_pct = max(0.0, min(100.0, float(vacancy_maintenance_pct)))
    size_sqft = max(0.0, float(property_size_sqft))

    loan_amount_usd = purchase_price_usd * (1.0 - down_pct / 100.0)
    monthly_emi_usd = calculate_mortgage_emi(loan_amount_usd, mortgage_rate_pct, loan_tenor_years)
    annual_mortgage_usd = monthly_emi_usd * 12.0

    # Operational income & expenses
    effective_rent_usd = annual_rent_usd * (1.0 - (vac_pct / 100.0))
    annual_service_charge_usd = service_charge_usd_per_sqft * size_sqft
    net_operating_income_usd = effective_rent_usd - annual_service_charge_usd
    net_annual_cashflow_usd = net_operating_income_usd - annual_mortgage_usd

    # Investment returns
    gross_yield_pct = (annual_rent_usd / purchase_price_usd * 100.0) if purchase_price_usd > 0 else 0.0
    net_yield_pct = (net_operating_income_usd / purchase_price_usd * 100.0) if purchase_price_usd > 0 else 0.0

    # Capital required (Equity + 4% DLD registration fee)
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


# ----------------- STATISTICAL & GEOGRAPHIC UTILITIES -----------------
def compute_distance_decay(
    df: pd.DataFrame,
    dist_col: str,
    price_col: str = "price_per_sqft_usd",
    bin_width: float = 2.0,
    max_dist: float = 35.0,
    min_count: int = 30,
) -> pd.DataFrame:
    """Aggregate median price decay curves with count thresholds to eliminate thin-volume tail noise."""
    bins = np.arange(0, max_dist + bin_width, bin_width)
    df_clean = df.dropna(subset=[dist_col, price_col]).copy()
    df_clean["bin"] = pd.cut(df_clean[dist_col], bins=bins)

    agg = df_clean.groupby("bin", observed=False)[price_col].agg(["median", "count", "mean"]).reset_index()
    agg["dist_mid"] = agg["bin"].apply(lambda x: x.mid if pd.notna(x) else np.nan)
    agg = agg[agg["count"] >= min_count].dropna(subset=["dist_mid"])
    return agg.sort_values("dist_mid")


def compute_rental_contract_seasonality(rentals_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    """
    Analyze short-term vs yearly rental dynamics by month.
    Returns monthly comparison dataframe and key summary statistics.
    """
    df = rentals_df.copy()
    if "date_listed" in df.columns and not pd.api.types.is_datetime64_any_dtype(df["date_listed"]):
        df["date_listed"] = pd.to_datetime(df["date_listed"], errors="coerce")

    df["month"] = df["date_listed"].dt.to_period("M")

    monthly_grp = df.groupby(["month", "contract_type"])["rent_per_sqft_usd"].median().reset_index()
    monthly_grp["month_dt"] = monthly_grp["month"].dt.to_timestamp()

    short = monthly_grp[monthly_grp["contract_type"] == "short_term"].rename(
        columns={"rent_per_sqft_usd": "short_term_rate"}
    )
    yearly = monthly_grp[monthly_grp["contract_type"] == "yearly"].rename(
        columns={"rent_per_sqft_usd": "yearly_rate"}
    )

    comp = pd.merge(
        short[["month_dt", "short_term_rate"]],
        yearly[["month_dt", "yearly_rate"]],
        on="month_dt",
    ).sort_values("month_dt")
    comp["premium_pct"] = ((comp["short_term_rate"] - comp["yearly_rate"]) / comp["yearly_rate"]) * 100.0
    comp["premium_ma3"] = comp["premium_pct"].rolling(window=3, min_periods=1).mean()
    comp["premium_ma12"] = comp["premium_pct"].rolling(window=12, min_periods=1).mean()

    stats_dict = {
        "mean_premium_pct": float(comp["premium_pct"].mean()),
        "median_premium_pct": float(comp["premium_pct"].median()),
        "max_premium_pct": float(comp["premium_pct"].max()),
        "min_premium_pct": float(comp["premium_pct"].min()),
    }
    return comp, stats_dict


def compute_community_freehold_test(area_prices_df: pd.DataFrame) -> dict[str, float | int]:
    """
    Run cross-sectional statistical hypothesis test on community medians to avoid panel autocorrelation bias.
    """
    df = area_prices_df.dropna(subset=["secondary_price_per_sqft_usd", "is_freehold"]).copy()
    comm_summary = df.groupby(["community", "is_freehold"])["secondary_price_per_sqft_usd"].median().reset_index()

    fh_comm = comm_summary[comm_summary["is_freehold"] == True]["secondary_price_per_sqft_usd"]
    nfh_comm = comm_summary[comm_summary["is_freehold"] == False]["secondary_price_per_sqft_usd"]

    t_stat, t_pval = stats.ttest_ind(fh_comm, nfh_comm, equal_var=False)
    u_stat, u_pval = stats.mannwhitneyu(fh_comm, nfh_comm, alternative="two-sided")

    return {
        "n_freehold": int(len(fh_comm)),
        "n_non_freehold": int(len(nfh_comm)),
        "fh_median": float(fh_comm.median()),
        "nfh_median": float(nfh_comm.median()),
        "fh_mean": float(fh_comm.mean()),
        "nfh_mean": float(nfh_comm.mean()),
        "welch_t_stat": float(t_stat),
        "welch_p_val": float(t_pval),
        "mann_whitney_u": float(u_stat),
        "mann_whitney_p_val": float(u_pval),
    }


# ----------------- ADVANCED FEATURE ENGINEERING & ECONOMETRICS -----------------
def engineer_secondary_features(df_sec: pd.DataFrame, df_rentals: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    Enrich secondary sales listings with domain-specific features:
    - property_age: physical depreciation horizon in desert climate
    - floor_ratio & is_penthouse_tier: vertical elevation indicator
    - is_golden_visa_tier: indicative post-Oct 2022 AED 2M ($544,500) nominal property threshold
    - implied_gross_yield_pct: cross-table descriptive cap-rate proxy (for EDA only; never used as ML target proxy)
    """
    df = df_sec.copy()
    if "date_listed" in df.columns:
        dates = pd.to_datetime(df["date_listed"], errors="coerce")
        df["listing_year"] = dates.dt.year.fillna(2023).astype(int)
    else:
        df["listing_year"] = 2023

    if "year_built" in df.columns:
        df["property_age"] = (df["listing_year"] - df["year_built"]).clip(lower=0, upper=50)
        df["is_brand_new"] = (df["property_age"] <= 1).astype(int)
    else:
        df["property_age"] = 5
        df["is_brand_new"] = 0

    is_villa = df["property_category"].str.lower() == "villa" if "property_category" in df.columns else False
    floor_clean = np.where(is_villa, 0, df["floor"].fillna(3)) if "floor" in df.columns else np.zeros(len(df))
    total_floors_clean = (
        np.where(is_villa, 2, df["total_floors"].fillna(10)) if "total_floors" in df.columns else np.ones(len(df)) * 10
    )

    total_floors_clean = np.where(total_floors_clean <= 0, 1, total_floors_clean)
    df["floor_ratio"] = (floor_clean / total_floors_clean).clip(0.0, 1.0)
    df["is_penthouse_tier"] = ((floor_clean >= (total_floors_clean - 2)) & (floor_clean >= 15)).astype(int)

    if "price_usd" in df.columns:
        df["is_golden_visa_tier"] = (
            (df["price_usd"] >= GOLDEN_VISA_THRESHOLD_USD) & (df["listing_year"] >= 2022)
        ).astype(int)

    if df_rentals is not None and "area_sqft" in df.columns and "price_usd" in df.columns:
        rent = df_rentals.copy()
        if "annual_rent_usd" in rent.columns and "area_sqft" in rent.columns:
            rent["rent_per_sqft"] = rent["annual_rent_usd"] / rent["area_sqft"].replace(0, np.nan)
            zone_rent_map = rent.groupby(["zone", "bedrooms"])["rent_per_sqft"].median().to_dict()
            global_rent = rent["rent_per_sqft"].median()

            tuples = list(zip(df["zone"], df["bedrooms"]))
            df["zone_rent_sqft"] = pd.Series(tuples, index=df.index).map(zone_rent_map).fillna(global_rent)
            df["implied_gross_yield_pct"] = (
                df["zone_rent_sqft"] * df["area_sqft"] / df["price_usd"].replace(0, np.nan) * 100.0
            ).clip(0.0, 25.0)

    return df


def engineer_offplan_features(df_off: pd.DataFrame) -> pd.DataFrame:
    """Enrich off-plan listings with developer pipeline and handover risk dimensions."""
    df = df_off.copy()
    if "date_listed" in df.columns:
        dates = pd.to_datetime(df["date_listed"], errors="coerce")
        df["listing_year"] = dates.dt.year.fillna(2023).astype(int)
    else:
        df["listing_year"] = 2023

    if "handover_year" in df.columns and "launch_year" in df.columns:
        df["construction_lead_time"] = (df["handover_year"] - df["launch_year"]).clip(lower=0, upper=12)
        df["years_to_handover"] = (df["handover_year"] - df["listing_year"]).clip(lower=0, upper=10)
    else:
        df["construction_lead_time"] = 3
        df["years_to_handover"] = 2

    if "total_project_units" in df.columns:
        med_units = df["total_project_units"].median()
        df["log_project_units"] = np.log1p(df["total_project_units"].fillna(med_units))

    if "price_usd" in df.columns:
        df["is_golden_visa_tier"] = (
            (df["price_usd"] >= GOLDEN_VISA_THRESHOLD_USD) & (df["listing_year"] >= 2022)
        ).astype(int)

    return df


def compute_spatial_moran_i(
    df: pd.DataFrame,
    value_col: str = "price_per_sqft_usd",
    group_col: str = "zone",
    n_permutations: int = 999,
) -> dict[str, float | int | bool | str]:
    """
    Calculate Global Moran's I spatial autocorrelation coefficient with Monte Carlo permutation testing.
    Evaluates whether geographic pricing clusters systematically across Dubai districts.
    """
    zone_geo = df.groupby(group_col).agg(
        val=(value_col, "median"),
        lat=("lat", "mean"),
        lon=("lon", "mean"),
        cnt=("id", "count") if "id" in df.columns else (value_col, "count"),
    ).reset_index()

    zone_geo = zone_geo[zone_geo["cnt"] >= 15].dropna()
    coords = zone_geo[["lat", "lon"]].values
    vals = zone_geo["val"].values
    n = len(vals)

    if n < 5:
        return {"error": "Insufficient spatial zones for Moran analysis"}

    dist_mat = cdist(coords, coords, metric="euclidean")
    np.fill_diagonal(dist_mat, np.inf)
    W = 1.0 / dist_mat
    row_sums = W.sum(axis=1, keepdims=True)
    W_std = W / row_sums

    z = vals - vals.mean()
    s0 = W_std.sum()
    numerator = np.sum(W_std * np.outer(z, z))
    denominator = np.sum(z**2)
    moran_i = float((n / s0) * (numerator / denominator))
    expected_i = float(-1.0 / (n - 1))

    rng = np.random.default_rng(42)
    perm_dist = np.empty(n_permutations, dtype=float)
    for i in range(n_permutations):
        z_perm = rng.permutation(z)
        num_p = np.sum(W_std * np.outer(z_perm, z_perm))
        perm_dist[i] = (n / s0) * (num_p / denominator)

    p_val = float((np.sum(perm_dist >= moran_i) + 1) / (len(perm_dist) + 1))
    z_score = float((moran_i - perm_dist.mean()) / (perm_dist.std() + 1e-9))

    return {
        "n_zones": int(n),
        "moran_i": moran_i,
        "expected_i": expected_i,
        "z_score": z_score,
        "pseudo_p_val": p_val,
        "is_spatially_clustered": bool(p_val < 0.05 and moran_i > expected_i),
    }


def run_hedonic_price_decomposition(
    df_sec: pd.DataFrame,
    sample_size: int = 10000,
    random_state: int = 42,
    reference_view: str = "community",
) -> dict:
    """
    Fit a log-linear hedonic OLS model with HC3 heteroskedasticity-consistent standard errors,
    explicit 'community' view baseline, time-trend control (listing_year), property category control,
    Breusch-Pagan heteroskedasticity test, and VIF multicollinearity audit.
    """
    import statsmodels.api as sm
    from statsmodels.stats.diagnostic import het_breuschpagan
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    req = [
        "price_usd", "area_sqft", "bedrooms", "to_burj_khalifa_km",
        "metro_distance_min", "property_age", "floor_ratio",
    ]
    df = df_sec.dropna(subset=req).copy()
    df = df[(df["price_usd"] >= 50_000) & (df["area_sqft"] >= 200) & (df["area_sqft"] <= 15_000)]

    if len(df) > sample_size:
        df = df.sample(sample_size, random_state=random_state)

    df["log_price"] = np.log(df["price_usd"])
    df["log_area"] = np.log(df["area_sqft"])
    df["is_freehold_num"] = df["is_freehold"].astype(float) if "is_freehold" in df.columns else 1.0
    df["is_villa"] = (
        (df["property_category"].str.lower() == "villa").astype(float)
        if "property_category" in df.columns
        else 0.0
    )
    df["years_since_2020"] = (df["listing_year"] - 2020).astype(float) if "listing_year" in df.columns else 3.0

    # Explicit reference view ('community') so iconic views ('burj_khalifa', 'sea') are cleanly estimated
    if "view" in df.columns:
        view_clean = df["view"].astype(str).str.strip().str.lower()
        view_dummies = pd.get_dummies(view_clean, prefix="view", dtype=float)
        ref_col = f"view_{reference_view.lower()}"
        if ref_col in view_dummies.columns:
            view_dummies = view_dummies.drop(columns=[ref_col])
        elif len(view_dummies.columns) > 0:
            view_dummies = view_dummies.iloc[:, 1:]
    else:
        view_dummies = pd.DataFrame(index=df.index)

    base_cols = [
        "log_area", "bedrooms", "is_villa", "years_since_2020",
        "to_burj_khalifa_km", "metro_distance_min", "property_age",
        "floor_ratio", "is_freehold_num", "is_brand_new", "is_penthouse_tier",
    ]
    X = pd.concat([df[base_cols], view_dummies], axis=1).astype(float)
    X = sm.add_constant(X)
    y = df["log_price"].astype(float)

    # Fit with HC3 robust standard errors (addresses heteroskedasticity in property prices)
    model = sm.OLS(y, X).fit(cov_type="HC3")

    # Breusch-Pagan heteroskedasticity diagnostic
    _, bp_pval, _, _ = het_breuschpagan(model.resid, X)

    # VIF on continuous/core predictors
    core_vif_cols = ["const", "log_area", "bedrooms", "is_villa", "years_since_2020", "to_burj_khalifa_km", "metro_distance_min", "property_age"]
    X_vif = X[core_vif_cols].values
    vif_dict = {
        col: float(variance_inflation_factor(X_vif, idx))
        for idx, col in enumerate(core_vif_cols)
        if col != "const"
    }

    ci_df = model.conf_int()
    conf_int = {col: (float(ci_df.loc[col, 0]), float(ci_df.loc[col, 1])) for col in ci_df.index}

    return {
        "n_obs": int(model.nobs),
        "rsquared": float(model.rsquared),
        "rsquared_adj": float(model.rsquared_adj),
        "fvalue": float(model.fvalue),
        "cov_type": "HC3",
        "reference_view": reference_view,
        "bp_pvalue": float(bp_pval),
        "max_vif": float(max(vif_dict.values())) if vif_dict else 0.0,
        "vif": vif_dict,
        "pvalues": {k: float(v) for k, v in model.pvalues.items()},
        "params": {k: float(v) for k, v in model.params.items()},
        "conf_int": conf_int,
        "summary_str": str(model.summary()),
    }


def run_developer_tier_hedonic_ols(df_off: pd.DataFrame) -> dict:
    """
    Compute live Tier 1 vs Tier 2 developer raw differentials and controlled multivariate OLS (HC3)
    directly from off_plan.csv so dashboard figures always reflect actual data.
    """
    import statsmodels.api as sm

    df = df_off.dropna(
        subset=["price_per_sqft_usd", "area_sqft", "to_burj_khalifa_km", "developer_tier", "property_category"]
    ).copy()
    df["cat_lower"] = df["property_category"].str.lower()
    df["tier_lower"] = df["developer_tier"].str.lower()

    raw_stats: dict[str, dict[str, float]] = {}
    for cat in ["apartment", "villa"]:
        sub = df[df["cat_lower"] == cat]
        t1 = sub[sub["tier_lower"] == "tier1"]["price_per_sqft_usd"]
        t2 = sub[sub["tier_lower"] == "tier2"]["price_per_sqft_usd"]
        t1_mean = float(t1.mean()) if len(t1) else 0.0
        t2_mean = float(t2.mean()) if len(t2) else 0.0
        diff = t1_mean - t2_mean
        pct = (diff / t2_mean * 100.0) if t2_mean > 0 else 0.0
        raw_stats[cat] = {
            "tier1_mean": t1_mean,
            "tier2_mean": t2_mean,
            "tier1_median": float(t1.median()) if len(t1) else 0.0,
            "tier2_median": float(t2.median()) if len(t2) else 0.0,
            "diff_usd_sqft": diff,
            "premium_pct": pct,
            "n_tier1": int(len(t1)),
            "n_tier2": int(len(t2)),
        }

    df["is_tier1"] = (df["tier_lower"] == "tier1").astype(float)
    df["log_area"] = np.log(df["area_sqft"].clip(lower=100))
    df["is_villa"] = (df["cat_lower"] == "villa").astype(float)
    cols = ["is_tier1", "log_area", "to_burj_khalifa_km", "is_villa"]
    if "launch_year" in df.columns:
        df["launch_offset"] = (df["launch_year"].fillna(df["launch_year"].median()) - 2021).astype(float)
        cols.append("launch_offset")

    X = sm.add_constant(df[cols].astype(float))
    y = df["price_per_sqft_usd"].astype(float)
    model = sm.OLS(y, X).fit(cov_type="HC3")
    ci = model.conf_int()

    return {
        "raw": raw_stats,
        "n_obs": int(model.nobs),
        "rsquared": float(model.rsquared),
        "params": {k: float(v) for k, v in model.params.items()},
        "pvalues": {k: float(v) for k, v in model.pvalues.items()},
        "conf_int": {k: (float(ci.loc[k, 0]), float(ci.loc[k, 1])) for k in ci.index},
    }


def compute_supply_pipeline_analysis(df_off: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Examine developer off-plan delivery timelines (2024-2028+) to identify supply concentration risks."""
    df = df_off.dropna(subset=["handover_year", "price_per_sqft_usd"]).copy()
    pipeline_yr = df.groupby("handover_year").agg(
        listings_count=("id", "count") if "id" in df.columns else ("price_per_sqft_usd", "count"),
        mean_sqft_rate=("price_per_sqft_usd", "mean"),
        median_price_usd=("price_usd", "median"),
    ).reset_index()

    comm_pipeline = df.groupby("community").agg(
        total_listings=("id", "count") if "id" in df.columns else ("price_per_sqft_usd", "count"),
        median_handover=("handover_year", "median"),
        median_rate_usd=("price_per_sqft_usd", "median"),
    ).sort_values("total_listings", ascending=False).head(10).reset_index()

    return pipeline_yr, comm_pipeline


# ----------------- EXPLAINABILITY & DEAL SCREENING -----------------
def explain_valuation_prediction(
    pipeline,
    input_row: pd.DataFrame,
    reference_row: pd.DataFrame,
    feature_labels: dict[str, str] | None = None,
) -> dict:
    """
    Compute local per-property feature attributions for a log-price regression pipeline
    using symmetrized baseline-to-target marginal perturbations (2-path Shapley approximation),
    normalized so Base Value + sum(Contributions) == Predicted Price exactly.
    """
    base_pred = float(np.expm1(pipeline.predict(reference_row)[0]))
    target_pred = float(np.expm1(pipeline.predict(input_row)[0]))
    total_delta = target_pred - base_pred

    cols = list(input_row.columns)
    raw_contribs: dict[str, float] = {}

    for col in cols:
        # Path 1 (Forward): insert target feature into reference property
        fwd = reference_row.copy()
        fwd[col] = input_row[col].values
        pred_fwd = float(np.expm1(pipeline.predict(fwd)[0]))
        delta_fwd = pred_fwd - base_pred

        # Path 2 (Backward): revert target feature to reference property
        bwd = input_row.copy()
        bwd[col] = reference_row[col].values
        pred_bwd = float(np.expm1(pipeline.predict(bwd)[0]))
        delta_bwd = target_pred - pred_bwd

        raw_contribs[col] = 0.5 * (delta_fwd + delta_bwd)

    raw_sum = sum(raw_contribs.values())
    if abs(raw_sum) > 1e-6:
        scale = total_delta / raw_sum
        scaled = {k: v * scale for k, v in raw_contribs.items()}
    else:
        scaled = raw_contribs

    rows = []
    for col, val in scaled.items():
        lbl = feature_labels.get(col, col) if feature_labels else col
        rows.append({
            "feature_key": col,
            "Feature": lbl,
            "Input Value": str(input_row[col].iloc[0]),
            "Reference Value": str(reference_row[col].iloc[0]),
            "Contribution (USD)": float(val),
        })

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
    """
    Screen a listing asking price against AVM fair value and heteroskedastic quantile bands [Q10, Q90].
    Guarantees monotonic, price-responsive screening signals free of hardcoded dummy features.
    """
    gap_pct = ((asking_price_usd - fair_price_usd) / fair_price_usd) * 100.0 if fair_price_usd > 0 else 0.0
    lower_bound = q10_price_usd if q10_price_usd is not None else fair_price_usd * (1.0 - corridor_pct / 100.0)
    upper_bound = q90_price_usd if q90_price_usd is not None else fair_price_usd * (1.0 + corridor_pct / 100.0)

    if asking_price_usd < lower_bound or gap_pct <= -corridor_pct:
        verdict = "Undervalued"
        signal = "ATTRACTIVE / POTENTIAL DISCOUNT"
        badge_color = "#10b981"
    elif asking_price_usd > upper_bound or gap_pct >= corridor_pct:
        verdict = "Overpriced"
        signal = "CAUTION / NEGOTIATE DOWN"
        badge_color = "#ef4444"
    else:
        verdict = "Fair Value"
        signal = "IN LINE WITH MARKET BAND"
        badge_color = "#38bdf8"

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


# ----------------- DECISION SUPPORT SYSTEM (DSS) & PORTFOLIO OPTIMIZATION -----------------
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
    """
    Simulate adverse macroeconomic shocks on buy-to-let property investments.
    Computes Debt Service Coverage Ratio (DSCR), net cash-flow delta, and commercial banking benchmark indicator.
    """
    down_pct = max(0.0, min(100.0, float(down_payment_pct)))
    loan_amount_usd = purchase_price_usd * (1.0 - down_pct / 100.0)
    initial_equity_usd = purchase_price_usd * (down_pct / 100.0) + (purchase_price_usd * DLD_TRANSFER_FEE_PCT)
    annual_service_charge_usd = service_charge_usd_per_sqft * max(0.0, float(property_size_sqft))

    # --- BASE CASE ---
    base_emi = calculate_mortgage_emi(loan_amount_usd, base_mortgage_rate_pct, loan_tenor_years)
    base_annual_mortgage = base_emi * 12.0
    base_eff_rent = annual_rent_usd * (1.0 - (base_vacancy_pct / 100.0))
    base_noi = base_eff_rent - annual_service_charge_usd
    base_annual_cf = base_noi - base_annual_mortgage
    base_dscr = (base_noi / base_annual_mortgage) if base_annual_mortgage > 0 else 999.0
    base_coc_pct = (base_annual_cf / initial_equity_usd * 100.0) if initial_equity_usd > 0 else 0.0

    # --- STRESSED CASE ---
    stressed_rate = base_mortgage_rate_pct + (rate_shock_bps / 100.0)
    stressed_emi = calculate_mortgage_emi(loan_amount_usd, stressed_rate, loan_tenor_years)
    stressed_annual_mortgage = stressed_emi * 12.0
    stressed_rent = annual_rent_usd * (1.0 - (rental_correction_pct / 100.0))
    stressed_eff_rent = stressed_rent * (1.0 - (base_vacancy_pct / 100.0))
    stressed_noi = stressed_eff_rent - annual_service_charge_usd
    stressed_annual_cf = stressed_noi - stressed_annual_mortgage
    stressed_dscr = (stressed_noi / stressed_annual_mortgage) if stressed_annual_mortgage > 0 else 999.0
    stressed_coc_pct = (stressed_annual_cf / initial_equity_usd * 100.0) if initial_equity_usd > 0 else 0.0

    # Breakeven rental drop under base mortgage
    vac_mult = 1.0 - (base_vacancy_pct / 100.0)
    if vac_mult > 0 and annual_rent_usd > 0:
        rent_breakeven_usd = (base_annual_mortgage + annual_service_charge_usd) / vac_mult
        breakeven_drop_pct = max(0.0, ((annual_rent_usd - rent_breakeven_usd) / annual_rent_usd) * 100.0)
    else:
        breakeven_drop_pct = 0.0

    # Debt-Service Risk Indicator (Commercial banking DSCR benchmarks)
    if base_annual_mortgage <= 0:
        risk_verdict = "Unlevered (Debt-Free)"
        verdict_color = "#10b981"
        action_directive = "100% equity purchase; zero interest-rate debt exposure."
    elif stressed_dscr >= 1.25 and stressed_annual_cf > 0:
        risk_verdict = "Resilient (Low Risk / Healthy Buffer)"
        verdict_color = "#10b981"
        action_directive = "High debt-service buffer; resilient to adverse interest rate and rental shocks."
    elif stressed_dscr >= 1.00 and stressed_annual_cf >= 0:
        risk_verdict = "Marginal Buffer (Moderate Risk)"
        verdict_color = "#f59e0b"
        action_directive = "Cash flow remains positive but sensitive; consider a higher initial down payment or cash reserves."
    else:
        risk_verdict = "Cash Deficit Warning (High Risk)"
        verdict_color = "#ef4444"
        action_directive = "Stressed debt service exceeds net rental income; refinancing or capital injection required."

    return {
        "initial_equity_usd": initial_equity_usd,
        "loan_amount_usd": loan_amount_usd,
        "base_mortgage_rate_pct": base_mortgage_rate_pct,
        "base_monthly_emi_usd": base_emi,
        "base_annual_mortgage_usd": base_annual_mortgage,
        "base_noi_usd": base_noi,
        "base_annual_cashflow_usd": base_annual_cf,
        "base_dscr": base_dscr,
        "base_coc_pct": base_coc_pct,
        "stressed_rate_pct": stressed_rate,
        "stressed_monthly_emi_usd": stressed_emi,
        "stressed_annual_mortgage_usd": stressed_annual_mortgage,
        "stressed_noi_usd": stressed_noi,
        "stressed_annual_cashflow_usd": stressed_annual_cf,
        "stressed_dscr": stressed_dscr,
        "stressed_coc_pct": stressed_coc_pct,
        "cashflow_gap_usd": stressed_annual_cf - base_annual_cf,
        "dscr_gap": stressed_dscr - base_dscr,
        "breakeven_drop_pct": breakeven_drop_pct,
        "risk_verdict": risk_verdict,
        "verdict_color": verdict_color,
        "action_directive": action_directive,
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
    if rate_shocks_bps is None:
        rate_shocks_bps = [0, 50, 100, 150, 200, 250, 300]
    if rent_drops_pct is None:
        rent_drops_pct = [0, 5, 10, 15, 20, 25, 30]

    matrix = {}
    for drop in rent_drops_pct:
        col_label = f"-{drop}% Rent"
        col_vals = []
        for shock in rate_shocks_bps:
            res = stress_test_cashflow(
                purchase_price_usd=purchase_price_usd,
                annual_rent_usd=annual_rent_usd,
                property_size_sqft=property_size_sqft,
                base_mortgage_rate_pct=base_mortgage_rate_pct,
                rate_shock_bps=float(shock),
                base_vacancy_pct=base_vacancy_pct,
                rental_correction_pct=float(drop),
                down_payment_pct=down_payment_pct,
                loan_tenor_years=loan_tenor_years,
                service_charge_usd_per_sqft=service_charge_usd_per_sqft,
            )
            col_vals.append(min(float(res["stressed_dscr"]), 5.0))
        matrix[col_label] = col_vals

    return pd.DataFrame(matrix, index=[f"+{s} bps" for s in rate_shocks_bps])


def optimize_markowitz_portfolio(
    area_prices_df: pd.DataFrame,
    total_capital_usd: float = 1_000_000.0,
    risk_free_rate_pct: float = 4.0,
    max_weight: float = 0.40,
    top_n_zones: int = 10,
    target_hold_years: int = 5,
) -> dict:
    """
    True Markowitz Mean-Variance Portfolio Optimizer (SLSQP Quadratic Programming)
    fitted directly on empirical monthly district returns + net rental yields from area_prices_monthly.csv.
    Computes Min-Volatility portfolio, Max-Sharpe Ratio portfolio, and Efficient Frontier curve.
    """
    df = area_prices_df.dropna(subset=["zone", "secondary_price_per_sqft_usd"]).copy()
    if "date" not in df.columns:
        df["date"] = pd.to_datetime(df["year_month"], errors="coerce")

    zone_monthly = (
        df.groupby(["date", "zone"])
        .agg(
            price_psf=("secondary_price_per_sqft_usd", "median"),
            rent_psf=("rental_price_per_sqft_annual_usd", "median"),
        )
        .reset_index()
    )

    pivot_p = zone_monthly.pivot(index="date", columns="zone", values="price_psf").sort_index()
    # Select zones with highest complete historical coverage
    valid_counts = pivot_p.notna().sum().sort_values(ascending=False)
    selected_zones = valid_counts[valid_counts >= 24].head(top_n_zones).index.tolist()
    pivot_p = pivot_p[selected_zones].ffill().dropna()

    monthly_ret = pivot_p.pct_change().dropna()
    n_assets = len(selected_zones)
    if n_assets < 3 or len(monthly_ret) < 12:
        return {"error": "Insufficient district return history for Markowitz optimization."}

    # Annualized empirical capital appreciation + latest empirical net rental yield
    ann_cap_ret = monthly_ret.mean() * 12.0
    recent_rent = (
        zone_monthly[zone_monthly["date"] >= zone_monthly["date"].max() - pd.DateOffset(months=12)]
        .groupby("zone")
        .agg(price_psf=("price_psf", "median"), rent_psf=("rent_psf", "median"))
    )
    net_yields = {}
    for z in selected_zones:
        if z in recent_rent.index and recent_rent.loc[z, "price_psf"] > 0:
            r_psf = float(recent_rent.loc[z, "rent_psf"])
            p_psf = float(recent_rent.loc[z, "price_psf"])
            net_yields[z] = max(0.0, (r_psf * 0.95 - 4.0) / p_psf)
        else:
            net_yields[z] = 0.055

    net_yield_vec = np.array([net_yields[z] for z in selected_zones], dtype=float)
    # Conservative blend: cap historical appreciation at realistic bounds [-5%, +12%] to prevent extrapolation artifacts
    cap_ret_vec = np.clip(ann_cap_ret.values, -0.05, 0.12)
    mu = cap_ret_vec + net_yield_vec
    cov = (monthly_ret.cov() * 12.0).values
    # Small ridge regularization for numerical stability
    cov = cov + np.eye(n_assets) * 1e-6

    rf = risk_free_rate_pct / 100.0
    bounds = tuple((0.0, max(max_weight, 1.0 / n_assets + 0.01)) for _ in range(n_assets))
    w0 = np.ones(n_assets) / n_assets
    sum_constraint = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}

    def port_vol(w: np.ndarray) -> float:
        return float(np.sqrt(np.dot(w.T, np.dot(cov, w))))

    def port_ret(w: np.ndarray) -> float:
        return float(np.dot(w, mu))

    def neg_sharpe(w: np.ndarray) -> float:
        v = port_vol(w)
        return -(port_ret(w) - rf) / (v + 1e-9)

    res_minvol = minimize(port_vol, w0, method="SLSQP", bounds=bounds, constraints=[sum_constraint])
    res_sharpe = minimize(neg_sharpe, w0, method="SLSQP", bounds=bounds, constraints=[sum_constraint])

    w_minvol = res_minvol.x if res_minvol.success else w0
    w_sharpe = res_sharpe.x if res_sharpe.success else w0

    # Build Efficient Frontier curve
    ret_min = port_ret(w_minvol)
    ret_max = float(np.max(mu) * 0.98)
    frontier_vols, frontier_rets = [], []
    if ret_max > ret_min + 1e-4:
        for target_r in np.linspace(ret_min, ret_max, 24):
            cons = [
                sum_constraint,
                {"type": "eq", "fun": lambda w, tr=target_r: port_ret(w) - tr},
            ]
            r_opt = minimize(port_vol, w_sharpe, method="SLSQP", bounds=bounds, constraints=cons)
            if r_opt.success:
                frontier_vols.append(port_vol(r_opt.x) * 100.0)
                frontier_rets.append(target_r * 100.0)

    def _build_alloc_df(weights: np.ndarray) -> pd.DataFrame:
        rows = []
        for idx, z in enumerate(selected_zones):
            if weights[idx] >= 0.005:
                rows.append({
                    "District Zone": z,
                    "Optimal Weight (%)": round(float(weights[idx] * 100.0), 1),
                    "Capital Allocated (USD)": float(weights[idx] * total_capital_usd),
                    "Empirical Net Yield (%)": round(float(net_yield_vec[idx] * 100.0), 2),
                    "Hist. Cap. Appreciation (%)": round(float(cap_ret_vec[idx] * 100.0), 2),
                    "Total Expected Return (%)": round(float(mu[idx] * 100.0), 2),
                    "Annualized Volatility (%)": round(float(np.sqrt(cov[idx, idx]) * 100.0), 2),
                })
        return pd.DataFrame(rows).sort_values("Optimal Weight (%)", ascending=False).reset_index(drop=True)

    asset_points = pd.DataFrame({
        "Zone": selected_zones,
        "Expected Return (%)": mu * 100.0,
        "Volatility (%)": np.sqrt(np.diag(cov)) * 100.0,
        "Net Yield (%)": net_yield_vec * 100.0,
    })

    sharpe_ret = port_ret(w_sharpe)
    sharpe_vol = port_vol(w_sharpe)
    minvol_ret = port_ret(w_minvol)
    minvol_vol = port_vol(w_minvol)

    return {
        "total_capital_usd": float(total_capital_usd),
        "is_golden_visa": bool(total_capital_usd >= GOLDEN_VISA_THRESHOLD_USD),
        "risk_free_rate_pct": float(risk_free_rate_pct),
        "n_months_history": int(len(monthly_ret)),
        "max_sharpe": {
            "expected_return_pct": sharpe_ret * 100.0,
            "volatility_pct": sharpe_vol * 100.0,
            "sharpe_ratio": (sharpe_ret - rf) / (sharpe_vol + 1e-9),
            "blended_net_yield_pct": float(np.dot(w_sharpe, net_yield_vec) * 100.0),
            "terminal_wealth_usd": float(total_capital_usd * ((1.0 + sharpe_ret) ** target_hold_years)),
            "allocation_df": _build_alloc_df(w_sharpe),
        },
        "min_volatility": {
            "expected_return_pct": minvol_ret * 100.0,
            "volatility_pct": minvol_vol * 100.0,
            "sharpe_ratio": (minvol_ret - rf) / (minvol_vol + 1e-9),
            "blended_net_yield_pct": float(np.dot(w_minvol, net_yield_vec) * 100.0),
            "terminal_wealth_usd": float(total_capital_usd * ((1.0 + minvol_ret) ** target_hold_years)),
            "allocation_df": _build_alloc_df(w_minvol),
        },
        "frontier": {"volatility_pct": frontier_vols, "return_pct": frontier_rets},
        "assets": asset_points,
    }


def simulate_portfolio_allocation(
    total_capital_usd: float,
    risk_archetype: str,
    target_hold_years: int = 5,
) -> dict:
    """
    Strategic Rule-Based Real Estate Portfolio Allocator (Scenario Modeler).
    Simulates capital deployment across strategic Dubai cluster archetypes using fixed scenario weights
    and historical cluster yield benchmarks. For mathematical mean-variance optimization, see
    optimize_markowitz_portfolio().
    """
    total_capital = max(100_000.0, float(total_capital_usd))
    is_golden_visa = total_capital >= GOLDEN_VISA_THRESHOLD_USD

    if "Cash-Flow" in risk_archetype:
        cf_weight = 0.85
        cg_weight = 0.15
        annual_appreciation_pct = 3.5
        gross_yield_pct = 8.85
        net_yield_pct = 7.15
        description = "Prioritizes quarterly rental cash distributions through high-yielding transit corridor assets."
        recommended_assets = [
            {"Asset Type": "1-Bed Executive Apartment", "District Target": "Jumeirah Village Circle (JVC)", "Allocation Share": "45%", "Target Yield": "8.9% Gross", "Role": "High Cash Yield"},
            {"Asset Type": "2-Bed Family Apartment", "District Target": "Al Furjan / Discovery Gardens", "Allocation Share": "40%", "Target Yield": "8.6% Gross", "Role": "Stable Tenancy"},
            {"Asset Type": "Studio Liquidity Unit", "District Target": "Dubai Silicon Oasis", "Allocation Share": "15%", "Target Yield": "9.1% Gross", "Role": "High Liquidity"},
        ]
    elif "Capital Growth" in risk_archetype:
        cf_weight = 0.15
        cg_weight = 0.85
        annual_appreciation_pct = 6.8
        gross_yield_pct = 5.60
        net_yield_pct = 4.25
        description = "Focuses on scarce prime waterfront and central downtown trophy assets with strong secondary exit liquidity."
        recommended_assets = [
            {"Asset Type": "2-Bed Waterfront Luxury", "District Target": "Dubai Marina / Palm Jumeirah", "Allocation Share": "55%", "Target Yield": "5.4% Gross", "Role": "Prime Capital Growth"},
            {"Asset Type": "1-Bed High-Floor Core", "District Target": "Downtown Dubai (Burj District)", "Allocation Share": "30%", "Target Yield": "5.8% Gross", "Role": "Flagship Prime"},
            {"Asset Type": "Off-Plan Launch Unit", "District Target": "Dubai Hills Estate (Emaar)", "Allocation Share": "15%", "Target Yield": "6.2% Gross", "Role": "Capital Step-Up"},
        ]
    else:  # Balanced Barbell
        cf_weight = 0.50
        cg_weight = 0.50
        annual_appreciation_pct = 5.2
        gross_yield_pct = 7.20
        net_yield_pct = 5.70
        description = "Strategic Barbell approach balancing dependable rental cash distributions with capital growth."
        recommended_assets = [
            {"Asset Type": "2-Bed Core Apartment", "District Target": "Business Bay / Downtown Fringe", "Allocation Share": "40%", "Target Yield": "6.8% Gross", "Role": "Balanced Growth"},
            {"Asset Type": "1-Bed High-Yield Unit", "District Target": "Jumeirah Village Circle (JVC)", "Allocation Share": "35%", "Target Yield": "8.8% Gross", "Role": "Cash Flow Yield Anchor"},
            {"Asset Type": "Off-Plan Tier 1 Equity", "District Target": "Dubai Creek Harbour (Emaar)", "Allocation Share": "25%", "Target Yield": "6.5% Gross", "Role": "Development Appreciation"},
        ]

    annual_net_rental_usd = total_capital * (net_yield_pct / 100.0)
    cumulative_net_rental_usd = annual_net_rental_usd * target_hold_years
    terminal_asset_value_usd = total_capital * ((1.0 + (annual_appreciation_pct / 100.0)) ** target_hold_years)
    capital_gain_usd = terminal_asset_value_usd - total_capital
    total_net_gain_usd = cumulative_net_rental_usd + capital_gain_usd
    total_roi_pct = (total_net_gain_usd / total_capital) * 100.0
    annualized_irr_pct = ((1.0 + (total_roi_pct / 100.0)) ** (1.0 / target_hold_years) - 1.0) * 100.0

    return {
        "total_capital_usd": total_capital,
        "risk_archetype": risk_archetype,
        "target_hold_years": target_hold_years,
        "is_golden_visa": is_golden_visa,
        "cf_weight": cf_weight,
        "cg_weight": cg_weight,
        "annual_appreciation_pct": annual_appreciation_pct,
        "gross_yield_pct": gross_yield_pct,
        "net_yield_pct": net_yield_pct,
        "annual_net_rental_usd": annual_net_rental_usd,
        "cumulative_net_rental_usd": cumulative_net_rental_usd,
        "terminal_asset_value_usd": terminal_asset_value_usd,
        "capital_gain_usd": capital_gain_usd,
        "total_net_gain_usd": total_net_gain_usd,
        "total_roi_pct": total_roi_pct,
        "annualized_irr_pct": annualized_irr_pct,
        "description": description,
        "recommended_assets": recommended_assets,
    }


# Backward-compatible alias
optimize_portfolio_allocation = simulate_portfolio_allocation


# ----------------- GLOBAL 5-CITY CROSS-BORDER ARBITRAGE & MARKOWITZ ENGINE -----------------
GLOBAL_CITY_PROFILES: dict[str, dict] = {
    "DXB": {
        "city": "Dubai",
        "country": "UAE",
        "currency": "AED",
        "central_bank": "CBUAE",
        "typical_mortgage_rate_pct": 5.25,
        "local_entry_tax_pct": 4.0,       # DLD Transfer Fee
        "foreign_surcharge_pct": 0.0,     # Open freehold access
        "rental_income_tax_pct": 0.0,     # 0% personal residential rental tax
        "annual_opex_drag_pct": 1.7,      # Service charges + vacancy proxy
        "default_gross_yield_pct": 7.4,
        "indicative_appreciation_pct": 5.2,
        "regulatory_note": "4% DLD transfer fee; 0% rental tax; indicative AED 2M (~$544.5k) Golden Visa threshold.",
    },
    "SGP": {
        "city": "Singapore",
        "country": "Singapore",
        "currency": "SGD",
        "central_bank": "MAS (SORA)",
        "typical_mortgage_rate_pct": 3.50,
        "local_entry_tax_pct": 4.0,       # Blended Buyer's Stamp Duty (BSD)
        "foreign_surcharge_pct": 60.0,    # 60% Foreigner ABSD (post-Apr 2023 statutory schedule)
        "rental_income_tax_pct": 15.0,    # Non-resident / blended landlord tax proxy
        "annual_opex_drag_pct": 1.0,
        "default_gross_yield_pct": 6.0,   # Overridden by live data.gov.sg HDB empirical yield when available
        "indicative_appreciation_pct": 4.5,
        "regulatory_note": "Official HDB deeds via data.gov.sg; 60% Foreigner ABSD vs ~4% Citizen 1st-property BSD.",
    },
    "LON": {
        "city": "London",
        "country": "United Kingdom",
        "currency": "GBP",
        "central_bank": "Bank of England",
        "typical_mortgage_rate_pct": 5.00,
        "local_entry_tax_pct": 5.0,       # Blended UK SDLT residential schedule
        "foreign_surcharge_pct": 5.0,     # +2% Non-UK resident + 3% additional dwelling surcharge
        "rental_income_tax_pct": 20.0,    # Basic UK non-resident landlord rate proxy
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
        "local_entry_tax_pct": 2.5,       # Transfer + Mansion tax (>= $1M) blended proxy
        "foreign_surcharge_pct": 0.5,     # Legal / closing friction proxy (FIRPTA applies on exit)
        "rental_income_tax_pct": 24.0,    # Federal + NY state effective net rental tax proxy
        "annual_opex_drag_pct": 2.0,      # High NYC property taxes + HOA/common charges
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
        "local_entry_tax_pct": 6.5,       # 5% BPHTB + ~1.5% AJB/Notary fees
        "foreign_surcharge_pct": 0.0,     # Subject to Hak Pakai / minimum price statutory rules
        "rental_income_tax_pct": 10.0,    # PPh Final Sewa 10%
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
    """
    Compare identical USD capital deployed across Dubai, Singapore, London, NYC, and Jakarta
    after indicative local entry taxes, foreigner surcharges, opex drag, and rental income taxes.
    """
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
        # Capital = Property_Value * (1 + entry_tax_pct/100)
        net_property_usd = capital / (1.0 + entry_tax_pct / 100.0)
        upfront_tax_usd = capital - net_property_usd

        pre_tax_net_yield_pct = max(0.0, gross_yield_pct - prof["annual_opex_drag_pct"])
        post_tax_net_yield_pct = pre_tax_net_yield_pct * (1.0 - prof["rental_income_tax_pct"] / 100.0)

        annual_net_rent_usd = net_property_usd * (post_tax_net_yield_pct / 100.0)
        breakeven_tax_years = (upfront_tax_usd / annual_net_rent_usd) if annual_net_rent_usd > 0 else np.nan

        terminal_prop_usd = net_property_usd * ((1.0 + prof["indicative_appreciation_pct"] / 100.0) ** hold_years)
        cum_net_rent_usd = annual_net_rent_usd * hold_years
        total_terminal_wealth_usd = terminal_prop_usd + cum_net_rent_usd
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
    """
    Cross-Border Markowitz Mean-Variance Optimizer (SLSQP) across global real estate hubs
    using empirical monthly USD price index covariance from data/global_monthly_index.csv
    paired with post-tax net rental yields.
    """
    df = global_monthly_df.dropna(subset=["date", "city_code", "median_metric_usd"]).copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])

    piv = df.pivot_table(index="date", columns="city_code", values="median_metric_usd", aggfunc="median").sort_index()
    # Keep cities with at least 6 monthly observations and compute overlapping monthly returns
    valid_cities = [c for c in piv.columns if piv[c].notna().sum() >= 6]
    if len(valid_cities) < 2:
        return {"error": "Insufficient multi-city time-series overlap for global Markowitz optimization."}

    piv = piv[valid_cities].ffill().bfill()
    ret_df = piv.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    # Winsorize extreme single-month sampling spikes (+/-12%) typical in small-month deed slices
    ret_df = ret_df.clip(lower=-0.12, upper=0.12)
    n_assets = len(valid_cities)

    is_foreign = "foreign" in buyer_residency.lower()
    net_yields = []
    city_names = []
    for code in valid_cities:
        prof = GLOBAL_CITY_PROFILES.get(code, {})
        city_names.append(prof.get("city", code))
        gy = float(empirical_yields[code]) if empirical_yields and code in empirical_yields else prof.get("default_gross_yield_pct", 5.0)
        pre_net = max(0.0, gy - prof.get("annual_opex_drag_pct", 1.2))
        post_net = pre_net * (1.0 - prof.get("rental_income_tax_pct", 10.0) / 100.0)
        # Amortize upfront tax friction over target_hold_years to reflect true net holding return!
        entry_tax = prof.get("local_entry_tax_pct", 4.0) + (prof.get("foreign_surcharge_pct", 0.0) if is_foreign else 0.0)
        amortized_tax_drag = entry_tax / max(target_hold_years, 1)
        net_yields.append((post_net - amortized_tax_drag) / 100.0)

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
                "City": city_names[i],
                "Code": valid_cities[i],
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
            "City": city_names,
            "Code": valid_cities,
            "Expected Return (%)": mu * 100.0,
            "Volatility (%)": np.sqrt(np.diag(cov)) * 100.0,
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
