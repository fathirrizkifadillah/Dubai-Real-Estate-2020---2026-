"""
Data Quality & Contract Validation Module for KHOR DXB.
Validates schema integrity, numeric/geospatial ranges, null expectations,
duplicate records, and semantic entity consistency across all 5 market tables.
"""

from __future__ import annotations
import pandas as pd

# Dubai Emirate approximate bounding box
DUBAI_LAT_BOUNDS = (24.70, 25.55)
DUBAI_LON_BOUNDS = (54.85, 55.70)

EXPECTED_SCHEMAS: dict[str, list[str]] = {
    "secondary_sales": [
        "id", "date_listed", "price_usd", "area_sqft", "price_per_sqft_usd",
        "bedrooms", "property_category", "zone", "condition", "furnishing",
        "view", "is_freehold", "to_burj_khalifa_km", "metro_distance_min", "lat", "lon",
    ],
    "off_plan": [
        "id", "date_listed", "price_usd", "area_sqft", "price_per_sqft_usd",
        "bedrooms", "property_category", "zone", "community", "developer",
        "developer_tier", "launch_year", "handover_year", "payment_plan", "view", "lat", "lon",
    ],
    "rentals": [
        "id", "date_listed", "annual_rent_usd", "area_sqft", "rent_per_sqft_usd",
        "bedrooms", "contract_type", "zone",
    ],
    "area_prices_monthly": [
        "year_month", "community", "zone", "is_freehold",
        "secondary_price_per_sqft_usd", "offplan_price_per_sqft_usd",
        "rental_price_per_sqft_annual_usd", "cbuae_base_rate_pct",
    ],
    "metro_stations": [
        "station_name", "line", "lat", "lon",
    ],
}

# Known semantic zone aliases observed in raw Kaggle data
ZONE_ALIAS_MAP: dict[str, str] = {
    "Mohammed Bin Rashid": "MBR City",
}


def detect_zone_aliases(df: pd.DataFrame, col: str = "zone") -> list[tuple[str, str, int]]:
    """Detect known semantic zone aliases present in a dataset without mutating raw data."""
    if col not in df.columns:
        return []
    findings: list[tuple[str, str, int]] = []
    counts = df[col].value_counts()
    for alias, canonical in ZONE_ALIAS_MAP.items():
        if alias in counts.index and canonical in counts.index:
            findings.append((alias, canonical, int(counts[alias])))
    return findings


def validate_dataset_contracts(
    datasets: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """
    Execute data quality contract checks across all ingested tables.
    Returns a structured audit scorecard DataFrame with Status (PASS / WARN / FAIL).
    """
    records: list[dict[str, str | int | float]] = []

    for table_name, df in datasets.items():
        n_rows, n_cols = df.shape

        # 1. Schema check
        expected = EXPECTED_SCHEMAS.get(table_name, [])
        missing_cols = [c for c in expected if c not in df.columns]
        records.append({
            "Table": table_name,
            "Check": "Schema Completeness",
            "Status": "PASS" if not missing_cols else "FAIL",
            "Detail": f"{n_rows:,} rows x {n_cols} cols" if not missing_cols else f"Missing: {missing_cols}",
        })

        # 2. Duplicate ID check
        if "id" in df.columns:
            n_dups = int(df["id"].duplicated().sum())
            records.append({
                "Table": table_name,
                "Check": "Primary Key Uniqueness (id)",
                "Status": "PASS" if n_dups == 0 else "WARN",
                "Detail": "0 duplicate IDs" if n_dups == 0 else f"{n_dups:,} duplicate IDs detected",
            })

        # 3. Positive monetary & area bounds
        for col in ["price_usd", "annual_rent_usd", "area_sqft"]:
            if col in df.columns:
                n_invalid = int((df[col].dropna() <= 0).sum())
                records.append({
                    "Table": table_name,
                    "Check": f"Positive Domain Bound ({col} > 0)",
                    "Status": "PASS" if n_invalid == 0 else "FAIL",
                    "Detail": "All values strictly positive" if n_invalid == 0 else f"{n_invalid:,} non-positive values",
                })

        # 4. Geospatial bounding box check (Dubai Emirate)
        if "lat" in df.columns and "lon" in df.columns:
            valid_geo = df["lat"].between(*DUBAI_LAT_BOUNDS) & df["lon"].between(*DUBAI_LON_BOUNDS)
            n_oob = int((~valid_geo & df["lat"].notna() & df["lon"].notna()).sum())
            records.append({
                "Table": table_name,
                "Check": "Dubai Geospatial Bounds",
                "Status": "PASS" if n_oob == 0 else "WARN",
                "Detail": "100% within Dubai bounding box" if n_oob == 0 else f"{n_oob:,} coords outside bounding box",
            })

        # 5. Null rate monitoring
        null_counts = df.isna().sum()
        null_cols = null_counts[null_counts > 0]
        if len(null_cols) == 0:
            records.append({
                "Table": table_name,
                "Check": "Missing Value Audit",
                "Status": "PASS",
                "Detail": "0 missing values across all columns",
            })
        else:
            top_nulls = ", ".join(f"{k}: {v:,} ({v/max(n_rows,1):.1%})" for k, v in null_cols.items())
            # Domain-expected nulls: floor/total_floors for villas, offplan_price in mature communities
            expected_null_set = {"floor", "total_floors", "offplan_price_per_sqft_usd"}
            unexpected = [c for c in null_cols.index if c not in expected_null_set]
            records.append({
                "Table": table_name,
                "Check": "Missing Value Audit",
                "Status": "PASS (Expected)" if not unexpected else "WARN",
                "Detail": top_nulls,
            })

        # 6. Semantic entity alias audit
        if "zone" in df.columns:
            aliases = detect_zone_aliases(df, "zone")
            if aliases:
                detail = "; ".join(f"'{a}' coexists with '{c}' ({cnt:,} rows)" for a, c, cnt in aliases)
                records.append({
                    "Table": table_name,
                    "Check": "Zone Entity Consistency",
                    "Status": "WARN",
                    "Detail": detail,
                })

    return pd.DataFrame(records)


GLOBAL_CANONICAL_COLUMNS = [
    "record_id", "city", "city_code", "country", "district", "date",
    "price_local", "currency", "price_usd", "area_sqft", "price_per_sqft_usd",
    "bedrooms", "property_type", "tenure", "year_built", "lat", "lon",
    "source_type", "source_name", "extracted_at_utc",
]

CITY_GEO_BOUNDS: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {
    "DXB": ((24.70, 25.55), (54.85, 55.70)),
    "SGP": ((1.15, 1.50), (103.55, 104.10)),
    "LON": ((51.25, 51.75), (-0.58, 0.38)),
    "NYC": ((40.45, 40.98), (-74.30, -73.65)),
    "JKT": ((-6.80, -5.90), (106.30, 107.30)),
}


def validate_global_canonical(df: pd.DataFrame) -> pd.DataFrame:
    """Validate the unified 5-city canonical dataset across schema, prices, currencies, and per-city geo bounds."""
    records: list[dict[str, str]] = []

    missing_cols = [c for c in GLOBAL_CANONICAL_COLUMNS if c not in df.columns]
    records.append({
        "Scope": "Global Canonical",
        "Check": "Canonical Schema Completeness",
        "Status": "PASS" if not missing_cols else "FAIL",
        "Detail": f"{len(df):,} records × {df.shape[1]} cols across {df['city'].nunique()} cities" if not missing_cols else f"Missing: {missing_cols}",
    })

    n_neg_usd = int((df["price_usd"].dropna() <= 0).sum()) if "price_usd" in df.columns else 0
    records.append({
        "Scope": "Global Canonical",
        "Check": "Positive USD Valuation Bound",
        "Status": "PASS" if n_neg_usd == 0 else "FAIL",
        "Detail": "100% strictly positive USD values" if n_neg_usd == 0 else f"{n_neg_usd:,} invalid prices",
    })

    for code, grp in df.groupby("city_code"):
        city_name = str(grp["city"].iloc[0])
        lat_b, lon_b = CITY_GEO_BOUNDS.get(str(code), ((-90, 90), (-180, 180)))
        valid_geo = grp["lat"].between(*lat_b) & grp["lon"].between(*lon_b)
        n_oob = int((~valid_geo & grp["lat"].notna() & grp["lon"].notna()).sum())
        records.append({
            "Scope": f"{city_name} ({code})",
            "Check": "Geospatial Bounding Box",
            "Status": "PASS" if n_oob == 0 else "WARN",
            "Detail": f"{len(grp):,} rows within {code} bounds" if n_oob == 0 else f"{n_oob:,} coords outside {code} box",
        })

        # Document structural null expectations cleanly
        area_cov = grp["area_sqft"].notna().mean()
        date_cov = grp["date"].notna().mean()
        records.append({
            "Scope": f"{city_name} ({code})",
            "Check": "Structural Field Coverage",
            "Status": "PASS (Expected)" if (code in {"LON", "JKT"} or (area_cov > 0.95 and date_cov > 0.95)) else "WARN",
            "Detail": f"area_sqft: {area_cov:.0%} | date: {date_cov:.0%} | source: {grp['source_type'].iloc[0]}",
        })

    return pd.DataFrame(records)
