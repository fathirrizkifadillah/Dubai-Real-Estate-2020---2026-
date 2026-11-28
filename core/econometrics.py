"""Spatial autocorrelation (Moran's I), feature engineering, and HC3 Hedonic OLS across all 5 cities."""

from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import cdist

from core.formatting import GOLDEN_VISA_THRESHOLD_USD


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
    return agg[agg["count"] >= min_count].dropna(subset=["dist_mid"]).sort_values("dist_mid")


def compute_rental_contract_seasonality(rentals_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    """Analyze short-term vs yearly rental dynamics by month."""
    df = rentals_df.copy()
    if "date_listed" in df.columns and not pd.api.types.is_datetime64_any_dtype(df["date_listed"]):
        df["date_listed"] = pd.to_datetime(df["date_listed"], errors="coerce")

    df["month"] = df["date_listed"].dt.to_period("M")
    monthly_grp = df.groupby(["month", "contract_type"])["rent_per_sqft_usd"].median().reset_index()
    monthly_grp["month_dt"] = monthly_grp["month"].dt.to_timestamp()

    short = monthly_grp[monthly_grp["contract_type"] == "short_term"].rename(columns={"rent_per_sqft_usd": "short_term_rate"})
    yearly = monthly_grp[monthly_grp["contract_type"] == "yearly"].rename(columns={"rent_per_sqft_usd": "yearly_rate"})

    comp = pd.merge(short[["month_dt", "short_term_rate"]], yearly[["month_dt", "yearly_rate"]], on="month_dt").sort_values("month_dt")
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
    """Run cross-sectional hypothesis test on community medians to avoid panel autocorrelation bias."""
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


def engineer_secondary_features(df_sec: pd.DataFrame, df_rentals: pd.DataFrame | None = None) -> pd.DataFrame:
    """Enrich Dubai secondary sales listings with physical, vertical, and descriptive yield features."""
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
        df["is_golden_visa_tier"] = ((df["price_usd"] >= GOLDEN_VISA_THRESHOLD_USD) & (df["listing_year"] >= 2022)).astype(int)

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
        df["log_project_units"] = np.log1p(df["total_project_units"].fillna(df["total_project_units"].median()))
    if "price_usd" in df.columns:
        df["is_golden_visa_tier"] = ((df["price_usd"] >= GOLDEN_VISA_THRESHOLD_USD) & (df["listing_year"] >= 2022)).astype(int)
    return df


def compute_spatial_moran_i(
    df: pd.DataFrame,
    value_col: str = "price_per_sqft_usd",
    group_col: str = "zone",
    n_permutations: int = 999,
    min_count: int = 15,
) -> dict[str, float | int | bool | str]:
    """Calculate Global Moran's I spatial autocorrelation with Monte Carlo permutation testing."""
    lat_col = "lat" if "lat" in df.columns else "latitude"
    lon_col = "lon" if "lon" in df.columns else ("long" if "long" in df.columns else "longitude")
    zone_geo = df.groupby(group_col).agg(
        val=(value_col, "median"),
        lat=(lat_col, "mean"),
        lon=(lon_col, "mean"),
        cnt=(value_col, "count"),
    ).reset_index()

    zone_geo = zone_geo[zone_geo["cnt"] >= min_count].dropna()
    coords = zone_geo[["lat", "lon"]].values
    vals = zone_geo["val"].values
    n = len(vals)
    if n < 5:
        return {"error": "Insufficient spatial zones for Moran analysis"}

    dist_mat = cdist(coords, coords, metric="euclidean")
    np.fill_diagonal(dist_mat, np.inf)
    dist_mat = np.where(dist_mat == 0, 1e-6, dist_mat)
    W = 1.0 / dist_mat
    W_std = W / W.sum(axis=1, keepdims=True)

    z = vals - vals.mean()
    s0 = W_std.sum()
    denom = np.sum(z**2)
    if denom <= 0:
        return {"error": "Zero variance in spatial values"}
    moran_i = float((n / s0) * (np.sum(W_std * np.outer(z, z)) / denom))
    expected_i = float(-1.0 / (n - 1))

    rng = np.random.default_rng(42)
    perm_dist = np.empty(n_permutations, dtype=float)
    for i in range(n_permutations):
        z_perm = rng.permutation(z)
        perm_dist[i] = (n / s0) * (np.sum(W_std * np.outer(z_perm, z_perm)) / denom)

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
    """Dubai log-linear Hedonic OLS (HC3) with explicit reference_view, Breusch-Pagan, and VIF."""
    import statsmodels.api as sm
    from statsmodels.stats.diagnostic import het_breuschpagan
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    req = ["price_usd", "area_sqft", "bedrooms", "to_burj_khalifa_km", "metro_distance_min", "property_age", "floor_ratio"]
    df = df_sec.dropna(subset=req).copy()
    df = df[(df["price_usd"] >= 50_000) & (df["area_sqft"] >= 200) & (df["area_sqft"] <= 15_000)]
    if len(df) > sample_size:
        df = df.sample(sample_size, random_state=random_state)

    df["log_price"] = np.log(df["price_usd"])
    df["log_area"] = np.log(df["area_sqft"])
    df["is_freehold_num"] = df["is_freehold"].astype(float) if "is_freehold" in df.columns else 1.0
    df["is_villa"] = (df["property_category"].str.lower() == "villa").astype(float) if "property_category" in df.columns else 0.0
    df["years_since_2020"] = (df["listing_year"] - 2020).astype(float) if "listing_year" in df.columns else 3.0

    if "view" in df.columns:
        view_dummies = pd.get_dummies(df["view"].astype(str).str.strip().str.lower(), prefix="view", dtype=float)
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
    X = sm.add_constant(pd.concat([df[base_cols], view_dummies], axis=1).astype(float))
    y = df["log_price"].astype(float)
    model = sm.OLS(y, X).fit(cov_type="HC3")
    _, bp_pval, _, _ = het_breuschpagan(model.resid, X)

    core_vif_cols = ["const", "log_area", "bedrooms", "is_villa", "years_since_2020", "to_burj_khalifa_km", "metro_distance_min", "property_age"]
    X_vif = X[core_vif_cols].values
    vif_dict = {col: float(variance_inflation_factor(X_vif, idx)) for idx, col in enumerate(core_vif_cols) if col != "const"}
    ci_df = model.conf_int()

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
        "conf_int": {col: (float(ci_df.loc[col, 0]), float(ci_df.loc[col, 1])) for col in ci_df.index},
        "summary_str": str(model.summary()),
    }


def run_developer_tier_hedonic_ols(df_off: pd.DataFrame) -> dict:
    """Dubai Tier 1 vs Tier 2 developer raw differentials and controlled HC3 OLS."""
    import statsmodels.api as sm

    df = df_off.dropna(subset=["price_per_sqft_usd", "area_sqft", "to_burj_khalifa_km", "developer_tier", "property_category"]).copy()
    df["cat_lower"] = df["property_category"].str.lower()
    df["tier_lower"] = df["developer_tier"].str.lower()

    raw_stats: dict[str, dict[str, float]] = {}
    for cat in ["apartment", "villa"]:
        sub = df[df["cat_lower"] == cat]
        t1, t2 = sub[sub["tier_lower"] == "tier1"]["price_per_sqft_usd"], sub[sub["tier_lower"] == "tier2"]["price_per_sqft_usd"]
        t1_m, t2_m = (float(t1.mean()) if len(t1) else 0.0), (float(t2.mean()) if len(t2) else 0.0)
        raw_stats[cat] = {
            "tier1_mean": t1_m, "tier2_mean": t2_m,
            "tier1_median": float(t1.median()) if len(t1) else 0.0,
            "tier2_median": float(t2.median()) if len(t2) else 0.0,
            "diff_usd_sqft": t1_m - t2_m,
            "premium_pct": ((t1_m - t2_m) / t2_m * 100.0) if t2_m > 0 else 0.0,
            "n_tier1": int(len(t1)), "n_tier2": int(len(t2)),
        }

    df["is_tier1"] = (df["tier_lower"] == "tier1").astype(float)
    df["log_area"] = np.log(df["area_sqft"].clip(lower=100))
    df["is_villa"] = (df["cat_lower"] == "villa").astype(float)
    cols = ["is_tier1", "log_area", "to_burj_khalifa_km", "is_villa"]
    if "launch_year" in df.columns:
        df["launch_offset"] = (df["launch_year"].fillna(df["launch_year"].median()) - 2021).astype(float)
        cols.append("launch_offset")

    model = sm.OLS(df["price_per_sqft_usd"].astype(float), sm.add_constant(df[cols].astype(float))).fit(cov_type="HC3")
    ci = model.conf_int()
    return {
        "raw": raw_stats, "n_obs": int(model.nobs), "rsquared": float(model.rsquared),
        "params": {k: float(v) for k, v in model.params.items()},
        "pvalues": {k: float(v) for k, v in model.pvalues.items()},
        "conf_int": {k: (float(ci.loc[k, 0]), float(ci.loc[k, 1])) for k in ci.index},
    }


def compute_supply_pipeline_analysis(df_off: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Examine Dubai off-plan delivery timelines (2024-2028+) to identify supply concentration risks."""
    df = df_off.dropna(subset=["handover_year", "price_per_sqft_usd"]).copy()
    pipeline_yr = df.groupby("handover_year").agg(
        listings_count=("price_per_sqft_usd", "count"),
        mean_sqft_rate=("price_per_sqft_usd", "mean"),
        median_price_usd=("price_usd", "median"),
    ).reset_index()
    comm_pipeline = df.groupby("community").agg(
        total_listings=("price_per_sqft_usd", "count"),
        median_handover=("handover_year", "median"),
        median_rate_usd=("price_per_sqft_usd", "median"),
    ).sort_values("total_listings", ascending=False).head(10).reset_index()
    return pipeline_yr, comm_pipeline


# ----------------- MULTI-CITY DEEP RESEARCH ECONOMETRICS (JKT, SGP, LON, NYC) -----------------
def run_jakarta_hedonic_ols(df_jkt_raw: pd.DataFrame) -> dict:
    """Jakarta/Jabodetabek HC3 Hedonic OLS decomposing land vs building area, SHM certificate, floors, electricity & city."""
    import statsmodels.api as sm

    df = df_jkt_raw.copy()
    for c in ["price_in_rp", "land_size_m2", "building_size_m2", "bedrooms", "floors", "carports"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["price_in_rp", "land_size_m2", "building_size_m2", "bedrooms", "city"])
    df = df[(df["price_in_rp"] > 50_000_000) & (df["land_size_m2"] >= 20) & (df["building_size_m2"] >= 20)]

    df["log_price"] = np.log(df["price_in_rp"])
    df["log_land_m2"] = np.log(df["land_size_m2"])
    df["log_building_m2"] = np.log(df["building_size_m2"])
    df["is_shm"] = df["certificate"].astype(str).str.lower().str.contains("shm").astype(float)
    df["floors_clean"] = df["floors"].fillna(df["floors"].median()).clip(1, 5)
    df["carports_clean"] = df["carports"].fillna(0).clip(0, 6)
    df["is_new_cond"] = df["property_condition"].astype(str).str.lower().str.contains("baru").astype(float)

    city_dummies = pd.get_dummies(df["city"].astype(str).str.strip(), prefix="city", dtype=float)
    if "city_Bekasi" in city_dummies.columns:
        city_dummies = city_dummies.drop(columns=["city_Bekasi"])
    elif len(city_dummies.columns) > 0:
        city_dummies = city_dummies.iloc[:, 1:]

    num_cols = ["log_land_m2", "log_building_m2", "bedrooms", "floors_clean", "carports_clean", "is_shm", "is_new_cond"]
    X = sm.add_constant(pd.concat([df[num_cols], city_dummies], axis=1).astype(float))
    model = sm.OLS(df["log_price"].astype(float), X).fit(cov_type="HC3")
    return {
        "n_obs": int(model.nobs),
        "rsquared": float(model.rsquared),
        "rsquared_adj": float(model.rsquared_adj),
        "reference_city": "Bekasi",
        "params": {k: float(v) for k, v in model.params.items()},
        "pvalues": {k: float(v) for k, v in model.pvalues.items()},
    }


def run_singapore_lease_decay_ols(df_sgp: pd.DataFrame) -> dict:
    """Singapore HDB HC3 Hedonic OLS measuring 99-year lease decay (building_age) controlling for floor area, rooms, and town."""
    import statsmodels.api as sm

    df = df_sgp.dropna(subset=["price_usd", "area_sqft", "year_built", "bedrooms", "district"]).copy()
    df = df[(df["price_usd"] > 50_000) & (df["area_sqft"] > 200)]
    df["log_price"] = np.log(df["price_usd"])
    df["log_area"] = np.log(df["area_sqft"])
    df["building_age"] = (2026.0 - df["year_built"]).clip(0, 70)

    town_d = pd.get_dummies(df["district"].astype(str), prefix="town", dtype=float)
    if "town_Woodlands" in town_d.columns:
        town_d = town_d.drop(columns=["town_Woodlands"])
    elif len(town_d.columns) > 0:
        town_d = town_d.iloc[:, 1:]

    X = sm.add_constant(pd.concat([df[["log_area", "bedrooms", "building_age"]], town_d], axis=1).astype(float))
    model = sm.OLS(df["log_price"].astype(float), X).fit(cov_type="HC3")
    return {
        "n_obs": int(model.nobs),
        "rsquared": float(model.rsquared),
        "rsquared_adj": float(model.rsquared_adj),
        "reference_town": "Woodlands",
        "age_decay_pct_per_year": float((np.exp(model.params["building_age"]) - 1.0) * 100.0),
        "params": {k: float(v) for k, v in model.params.items()},
        "pvalues": {k: float(v) for k, v in model.pvalues.items()},
    }


def run_london_stratified_ols(df_lon: pd.DataFrame) -> dict:
    """London HC3 Hedonic OLS controlling for 33 Borough fixed effects and property type to isolate pure Freehold premium."""
    import statsmodels.api as sm

    df = df_lon.dropna(subset=["price_usd", "tenure", "property_type", "district"]).copy()
    df["log_price"] = np.log(df["price_usd"])
    df["is_freehold"] = (df["tenure"] == "Freehold").astype(float)
    df["is_house"] = (df["property_type"] == "Villa / House").astype(float)
    df["is_terraced"] = (df["property_type"] == "Townhouse / Terraced").astype(float)

    boro_d = pd.get_dummies(df["district"].astype(str), prefix="borough", dtype=float)
    if "borough_Croydon" in boro_d.columns:
        boro_d = boro_d.drop(columns=["borough_Croydon"])
    elif len(boro_d.columns) > 0:
        boro_d = boro_d.iloc[:, 1:]

    X = sm.add_constant(pd.concat([df[["is_freehold", "is_house", "is_terraced"]], boro_d], axis=1).astype(float))
    model = sm.OLS(df["log_price"].astype(float), X).fit(cov_type="HC3")
    return {
        "n_obs": int(model.nobs),
        "rsquared": float(model.rsquared),
        "rsquared_adj": float(model.rsquared_adj),
        "reference_borough": "Croydon",
        "pure_freehold_premium_pct": float((np.exp(model.params["is_freehold"]) - 1.0) * 100.0),
        "house_vs_flat_premium_pct": float((np.exp(model.params["is_house"]) - 1.0) * 100.0),
        "params": {k: float(v) for k, v in model.params.items()},
        "pvalues": {k: float(v) for k, v in model.pvalues.items()},
    }


def run_nyc_vintage_ols(df_nyc: pd.DataFrame) -> dict:
    """NYC HC3 Hedonic OLS estimating 5-Borough premiums, floor area elasticity, Condo vs House inversion & Pre-War vintage."""
    import statsmodels.api as sm

    df = df_nyc.dropna(subset=["price_usd", "area_sqft", "year_built", "district", "property_type"]).copy()
    df = df[(df["price_usd"] > 50_000) & (df["area_sqft"] > 150) & (df["year_built"].between(1820, 2026))]
    df["log_price"] = np.log(df["price_usd"])
    df["log_area"] = np.log(df["area_sqft"])
    df["is_condo_apt"] = (df["property_type"] == "Apartment / Flat").astype(float)
    df["is_prewar"] = (df["year_built"] < 1940).astype(float)
    df["is_modern_2005plus"] = (df["year_built"] >= 2005).astype(float)

    boro_d = pd.get_dummies(df["district"].astype(str), prefix="borough", dtype=float)
    if "borough_Staten Island" in boro_d.columns:
        boro_d = boro_d.drop(columns=["borough_Staten Island"])
    elif len(boro_d.columns) > 0:
        boro_d = boro_d.iloc[:, 1:]

    X = sm.add_constant(pd.concat([df[["log_area", "is_condo_apt", "is_prewar", "is_modern_2005plus"]], boro_d], axis=1).astype(float))
    model = sm.OLS(df["log_price"].astype(float), X).fit(cov_type="HC3")
    return {
        "n_obs": int(model.nobs),
        "rsquared": float(model.rsquared),
        "rsquared_adj": float(model.rsquared_adj),
        "reference_borough": "Staten Island",
        "params": {k: float(v) for k, v in model.params.items()},
        "pvalues": {k: float(v) for k, v in model.pvalues.items()},
    }
