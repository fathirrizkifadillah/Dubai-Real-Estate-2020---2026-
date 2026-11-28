"""Headless Streamlit AppTest smoke tests verifying all 6 redesigned KHOR GLOBAL pages & all ML artifacts."""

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


@pytest.mark.skipif(not (GLOBAL_DATA_EXISTS and DUBAI_CACHE_EXISTS), reason="Local data/kagglehub cache unavailable")
def test_all_six_redesigned_pages_boot_without_exceptions():
    at = AppTest.from_file(ROOT / "app.py", default_timeout=60)
    at.run()
    assert not at.exception, f"Default page raised exception: {at.exception}"
    assert len(at.metric) >= 4

    for page_rel in [
        "app_pages/02_ai_classifier_valuation.py",
        "app_pages/03_market_clustering.py",
        "app_pages/04_portfolio_arbitrage_dss.py",
        "app_pages/05_city_deep_research.py",
        "app_pages/06_data_governance.py",
    ]:
        at.switch_page(page_rel).run()
        assert not at.exception, f"Page {page_rel} raised exception: {at.exception}"


@pytest.mark.skipif(not (GLOBAL_DATA_EXISTS and DUBAI_CACHE_EXISTS), reason="Local data/kagglehub cache unavailable")
def test_dark_theme_and_indonesian_language_toggle():
    at = AppTest.from_file(ROOT / "app.py", default_timeout=60)
    at.session_state["display_lang"] = "ID"
    at.session_state["display_theme"] = "Dark"
    at.run()
    assert not at.exception, f"Dark+ID Home raised exception: {at.exception}"
    for page_rel in [
        "app_pages/02_ai_classifier_valuation.py",
        "app_pages/03_market_clustering.py",
        "app_pages/04_portfolio_arbitrage_dss.py",
        "app_pages/05_city_deep_research.py",
        "app_pages/06_data_governance.py",
    ]:
        at.switch_page(page_rel).run()
        assert not at.exception, f"Dark+ID {page_rel} raised exception: {at.exception}"


@pytest.mark.skipif(not (ROOT / "models" / "global_valuation_model.joblib").exists(), reason="Global AVM artifact not built")
def test_global_5city_avm_inference_across_all_hubs():
    pkg = joblib.load(ROOT / "models" / "global_valuation_model.joblib")
    model, q10_m, q90_m = pkg["pipeline"], pkg["q10_pipeline"], pkg["q90_pipeline"]

    samples = [
        {"city_code": "DXB", "district": "Downtown Dubai", "property_type": "Apartment / Flat", "tenure": "Freehold", "area_sqft": 1200.0, "bedrooms": 2.0, "year_built": 2022.0, "lat": 25.1972, "lon": 55.2744},
        {"city_code": "SGP", "district": "Tampines", "property_type": "Apartment / Flat", "tenure": "Leasehold", "area_sqft": 950.0, "bedrooms": 3.0, "year_built": 2012.0, "lat": 1.3496, "lon": 103.9568},
        {"city_code": "LON", "district": "Westminster", "property_type": "Apartment / Flat", "tenure": "Leasehold", "area_sqft": np.nan, "bedrooms": np.nan, "year_built": np.nan, "lat": 51.4975, "lon": -0.1357},
        {"city_code": "NYC", "district": "Manhattan", "property_type": "Apartment / Flat", "tenure": "Freehold", "area_sqft": 1100.0, "bedrooms": np.nan, "year_built": 2005.0, "lat": 40.7831, "lon": -73.9712},
        {"city_code": "JKT", "district": "Jakarta Selatan", "property_type": "Villa / House", "tenure": "Freehold", "area_sqft": 1800.0, "bedrooms": 4.0, "year_built": 2020.0, "lat": -6.2615, "lon": 106.8106},
    ]
    for s in samples:
        row = pd.DataFrame([s])
        fair = float(np.expm1(model.predict(row)[0]))
        q10 = float(np.expm1(q10_m.predict(row)[0]))
        q90 = float(np.expm1(q90_m.predict(row)[0]))
        assert fair > 10_000.0
        assert q10 < q90


@pytest.mark.skipif(not (ROOT / "models" / "global_deal_classifier.joblib").exists(), reason="Global classifier artifact not built")
def test_global_deal_classifier_is_price_responsive_across_cities():
    art = joblib.load(ROOT / "models" / "global_deal_classifier.joblib")
    pipe = art["pipeline"]

    for code, dist, ptype, tenure, area, beds, yr, lat, lon, low_ask, high_ask in [
        ("DXB", "Downtown Dubai", "Apartment / Flat", "Freehold", 1200.0, 2.0, 2022.0, 25.1972, 55.2744, 100_000.0, 5_000_000.0),
        ("SGP", "Tampines", "Apartment / Flat", "Leasehold", 1000.0, 3.0, 2015.0, 1.3496, 103.9568, 150_000.0, 2_000_000.0),
        ("JKT", "Jakarta Selatan", "Villa / House", "Freehold", 1800.0, 4.0, 2020.0, -6.2615, 106.8106, 30_000.0, 3_000_000.0),
    ]:
        d_med = art["district_median_price_map"].get(f"{code}|{dist}", art["city_median_price_map"][code])
        c_psf = art["city_median_psf_map"].get(code, np.nan)
        preds = []
        for ask in (low_ask, high_ask):
            row = pd.DataFrame([{
                "asking_price_usd": ask, "log_asking_price": np.log1p(ask),
                "asking_vs_train_district_median": ask / d_med,
                "asking_psf_vs_train_city_median": (ask / area) / c_psf if pd.notna(c_psf) else np.nan,
                "area_sqft": area, "bedrooms": beds, "year_built": yr, "lat": lat, "lon": lon,
                "city_code": code, "district": dist, "property_type": ptype, "tenure": tenure,
            }])
            preds.append(pipe.predict(row)[0])
        assert preds[0] == "Undervalued", f"{code} low ask misclassified as {preds[0]}"
        assert preds[1] == "Overpriced", f"{code} high ask misclassified as {preds[1]}"


@pytest.mark.skipif(not (ROOT / "models" / "global_district_clusters.csv").exists(), reason="Global clusters CSV not built")
def test_global_district_clusters_cover_all_five_cities():
    df_c = pd.read_csv(ROOT / "models" / "global_district_clusters.csv")
    assert set(df_c["city_code"].unique()) == {"DXB", "SGP", "LON", "NYC", "JKT"}
    assert df_c["cluster_label"].nunique() == 4
    assert len(df_c) >= 100


@pytest.mark.skipif(not (ROOT / "models" / "investment_deal_classifier.joblib").exists(), reason="Dubai classifier not built")
def test_retrained_deal_classifier_is_price_responsive():
    clf_obj = joblib.load(ROOT / "models" / "investment_deal_classifier.joblib")
    pipe, z_map, g_psf = clf_obj["pipeline"], clf_obj["zone_median_psf_map"], clf_obj["global_median_psf"]
    zone = "Jumeirah Village Circle"
    hist_psf = z_map.get(zone, g_psf)

    preds = {}
    for ask in [100_000.0, 5_000_000.0]:
        asking_psf = ask / 1200.0
        row = pd.DataFrame([{
            "area_sqft": 1200.0, "bedrooms": 2, "to_burj_khalifa_km": 12.0, "metro_distance_min": 10.0,
            "asking_price_psf": asking_psf, "psf_vs_hist_zone_median": asking_psf / hist_psf,
            "property_category": "apartment", "zone": zone, "condition": "vacant_on_transfer",
            "furnishing": "unfurnished", "view": "community", "is_freehold": True,
        }])
        preds[ask] = pipe.predict(row)[0]

    assert preds[100_000.0] == "Undervalued"
    assert preds[5_000_000.0] == "Overpriced"
