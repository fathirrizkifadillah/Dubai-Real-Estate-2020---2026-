"""Unit tests for data_validation.py schema, geospatial bounds, and entity checks."""

from __future__ import annotations
import pandas as pd

import data_validation as dv


def test_validate_dataset_contracts_detects_pass_warn_and_fail():
    good_metro = pd.DataFrame({
        "station_name": ["Burj Khalifa/Dubai Mall", "Dubai Marina"],
        "line": ["Red", "Red"],
        "lat": [25.201, 25.080],
        "lon": [55.269, 55.140],
    })
    bad_rentals = pd.DataFrame({
        "id": [1, 1],  # duplicate ID -> WARN
        "date_listed": ["2025-01-01", "2025-01-02"],
        "annual_rent_usd": [30_000.0, -500.0],  # negative rent -> FAIL
        "area_sqft": [900.0, 1000.0],
        "rent_per_sqft_usd": [33.3, 30.0],
        "bedrooms": [1, 2],
        "contract_type": ["yearly", "yearly"],
        "zone": ["MBR City", "Mohammed Bin Rashid"],  # semantic alias -> WARN
    })

    scorecard = dv.validate_dataset_contracts({
        "metro_stations": good_metro,
        "rentals": bad_rentals,
    })

    metro_rows = scorecard[scorecard["Table"] == "metro_stations"]
    assert all(metro_rows["Status"].str.startswith("PASS"))

    rent_fail = scorecard[(scorecard["Table"] == "rentals") & (scorecard["Status"] == "FAIL")]
    assert len(rent_fail) >= 1

    rent_warn = scorecard[(scorecard["Table"] == "rentals") & (scorecard["Status"] == "WARN")]
    assert any("Zone Entity Consistency" in c for c in rent_warn["Check"])
    assert any("Primary Key Uniqueness" in c for c in rent_warn["Check"])


def test_validate_global_canonical_schema_and_geobounds():
    df_ok = pd.DataFrame([
        {
            "record_id": "DXB-1", "city": "Dubai", "city_code": "DXB", "country": "UAE",
            "district": "Downtown Dubai", "date": "2025-06-01",
            "price_local": 3_672_500.0, "currency": "AED", "price_usd": 1_000_000.0,
            "area_sqft": 1200.0, "price_per_sqft_usd": 833.3, "bedrooms": 2.0,
            "property_type": "Apartment", "tenure": "Freehold", "year_built": 2022.0,
            "lat": 25.1972, "lon": 55.2744,
            "source_type": "Open Market Listings", "source_name": "Kaggle",
            "extracted_at_utc": "2026-11-26T00:00:00Z",
        },
        {
            "record_id": "SGP-1", "city": "Singapore", "city_code": "SGP", "country": "Singapore",
            "district": "BUKIT MERAH", "date": "2026-06-01",
            "price_local": 645_250.0, "currency": "SGD", "price_usd": 500_000.0,
            "area_sqft": 1000.0, "price_per_sqft_usd": 500.0, "bedrooms": 3.0,
            "property_type": "Apartment", "tenure": "Leasehold", "year_built": 2010.0,
            "lat": 1.2819, "lon": 103.8239,
            "source_type": "Official Government Deed (Live API)", "source_name": "data.gov.sg",
            "extracted_at_utc": "2026-11-26T00:00:00Z",
        },
    ])
    qc = dv.validate_global_canonical(df_ok)
    assert not qc.empty
    assert (qc["Status"] == "FAIL").sum() == 0

    # Inject an out-of-bounds coordinate and negative price -> must flag FAIL/WARN
    df_bad = df_ok.copy()
    df_bad.loc[0, "price_usd"] = -100.0
    df_bad.loc[1, "lat"] = 45.0
    qc_bad = dv.validate_global_canonical(df_bad)
    assert (qc_bad["Status"] == "FAIL").sum() >= 1
    assert (qc_bad["Status"] == "WARN").sum() >= 1
