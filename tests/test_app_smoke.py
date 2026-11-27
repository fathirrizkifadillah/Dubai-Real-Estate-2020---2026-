"""Headless Streamlit AppTest smoke tests verifying all 10 KHOR GLOBAL pages & ML inference."""

from __future__ import annotations
import os
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
GLOBAL_DATA_EXISTS = (ROOT / "data" / "global_canonical.csv.gz").exists()
DUBAI_CACHE_EXISTS = os.path.exists(
    os.path.expanduser(
        r"~/.cache/kagglehub/datasets/sergionefedov/dubai-real-estate-sales-and-rentals-20202026/versions/2"
    )
)


@pytest.mark.skipif(not GLOBAL_DATA_EXISTS, reason="Global canonical dataset not built")
def test_global_pages_boot_without_exceptions():
    at = AppTest.from_file(ROOT / "app.py", default_timeout=45)
    at.run()
    assert not at.exception, f"Default Global Arena page raised exception: {at.exception}"
    assert len(at.metric) >= 4

    for page_rel in [
        "app_pages/01_global_valuation.py",
        "app_pages/02_global_portfolio_dss.py",
        "app_pages/07_data_governance.py",
    ]:
        at.switch_page(page_rel).run()
        assert not at.exception, f"Page {page_rel} raised exception: {at.exception}"


@pytest.mark.skipif(
    not (GLOBAL_DATA_EXISTS and DUBAI_CACHE_EXISTS),
    reason="Local kagglehub Dubai cache unavailable in offline CI environment",
)
def test_all_dubai_flagship_pages_boot_without_exceptions():
    at = AppTest.from_file(ROOT / "app.py", default_timeout=45)
    at.run()
    assert not at.exception

    for page_rel in [
        "app_pages/01_spatial_overview.py",
        "app_pages/02_yields_clusters.py",
        "app_pages/03_developer_pipeline.py",
        "app_pages/04_valuation_screener.py",
        "app_pages/05_portfolio_dss.py",
        "app_pages/06_macro_forecasting.py",
    ]:
        at.switch_page(page_rel).run()
        assert not at.exception, f"Dubai page {page_rel} raised exception: {at.exception}"


@pytest.mark.skipif(
    not (ROOT / "models" / "global_valuation_model.joblib").exists(),
    reason="Global 5-City AVM artifact not built",
)
def test_global_5city_avm_inference_across_all_hubs():
    pkg = joblib.load(ROOT / "models" / "global_valuation_model.joblib")
    model = pkg["pipeline"]
    q10_m = pkg["q10_pipeline"]
    q90_m = pkg["q90_pipeline"]

    samples = [
        {"city_code": "DXB", "district": "Downtown Dubai", "property_type": "Apartment", "tenure": "Freehold", "area_sqft": 1200.0, "bedrooms": 2.0, "year_built": 2022.0, "lat": 25.1972, "lon": 55.2744},
        {"city_code": "SGP", "district": "BUKIT MERAH", "property_type": "Apartment", "tenure": "Leasehold", "area_sqft": 950.0, "bedrooms": 3.0, "year_built": 2012.0, "lat": 1.2819, "lon": 103.8239},
        {"city_code": "LON", "district": "WESTMINSTER", "property_type": "Apartment", "tenure": "Leasehold", "area_sqft": np.nan, "bedrooms": np.nan, "year_built": np.nan, "lat": 51.4975, "lon": -0.1357},
        {"city_code": "NYC", "district": "Manhattan", "property_type": "Apartment", "tenure": "Freehold", "area_sqft": 1100.0, "bedrooms": np.nan, "year_built": 2005.0, "lat": 40.7831, "lon": -73.9712},
        {"city_code": "JKT", "district": "Jakarta Selatan", "property_type": "House", "tenure": "Freehold", "area_sqft": 1800.0, "bedrooms": 4.0, "year_built": 2020.0, "lat": -6.2615, "lon": 106.8106},
    ]
    for s in samples:
        row = pd.DataFrame([s])
        fair = float(np.expm1(model.predict(row)[0]))
        q10 = float(np.expm1(q10_m.predict(row)[0]))
        q90 = float(np.expm1(q90_m.predict(row)[0]))
        assert fair > 10_000.0, f"Unexpectedly low valuation for {s['city_code']}: {fair}"
        assert q10 < q90, f"Quantile crossing for {s['city_code']}: q10={q10}, q90={q90}"


@pytest.mark.skipif(
    not (ROOT / "models" / "investment_deal_classifier.joblib").exists(),
    reason="Dubai Deal Classifier artifact not built",
)
def test_retrained_deal_classifier_is_price_responsive():
    clf_obj = joblib.load(ROOT / "models" / "investment_deal_classifier.joblib")
    pipe = clf_obj["pipeline"]
    z_map = clf_obj["zone_median_psf_map"]
    g_psf = clf_obj["global_median_psf"]
    zone = "Jumeirah Village Circle"
    hist_psf = z_map.get(zone, g_psf)

    preds = {}
    for ask in [100_000.0, 450_000.0, 5_000_000.0]:
        asking_psf = ask / 1200.0
        row = pd.DataFrame([{
            "area_sqft": 1200.0,
            "bedrooms": 2,
            "to_burj_khalifa_km": 12.0,
            "metro_distance_min": 10.0,
            "asking_price_psf": asking_psf,
            "psf_vs_hist_zone_median": asking_psf / hist_psf,
            "property_category": "apartment",
            "zone": zone,
            "condition": "vacant_on_transfer",
            "furnishing": "unfurnished",
            "view": "community",
            "is_freehold": True,
        }])
        preds[ask] = pipe.predict(row)[0]

    assert preds[100_000.0] == "Undervalued"
    assert preds[5_000_000.0] == "Overpriced"
