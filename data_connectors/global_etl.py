"""
Multi-Source Real Estate ETL Pipeline for KHOR GLOBAL (DXB · SGP · LON · NYC · JKT).
Ingests 5 heterogeneous data sources (Live Gov APIs, UK Land Registry, Kaggle datasets,
and Live ECB FX rates) and harmonizes them into a single Canonical Schema with lineage metadata.

Usage:
    python -m data_connectors.global_etl
"""

from __future__ import annotations
import csv
import io
import json
import os
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone

import numpy as np
import pandas as pd

DATA_DIR = "data"
CANONICAL_PATH = os.path.join(DATA_DIR, "global_canonical.csv.gz")
MONTHLY_INDEX_PATH = os.path.join(DATA_DIR, "global_monthly_index.csv")
SG_RENT_SUMMARY_PATH = os.path.join(DATA_DIR, "sg_rental_yields.csv")
FX_PATH = os.path.join(DATA_DIR, "fx_rates.json")

SQM_TO_SQFT = 10.7639104
AED_PEG = 3.6725

# Fallback FX rates if offline (overridden by live Frankfurter ECB API on ETL run)
DEFAULT_FX_USD = {
    "USD": 1.0,
    "AED": AED_PEG,
    "SGD": 1.30,
    "GBP": 0.77,
    "IDR": 16_200.0,
}

# Verified reference centroids for Singapore HDB Towns, London Boroughs, and NYC Boroughs
SG_TOWN_COORDS: dict[str, tuple[float, float]] = {
    "ANG MO KIO": (1.3691, 103.8454), "BEDOK": (1.3236, 103.9273), "BISHAN": (1.3526, 103.8352),
    "BUKIT BATOK": (1.3590, 103.7637), "BUKIT MERAH": (1.2819, 103.8239), "BUKIT PANJANG": (1.3774, 103.7719),
    "BUKIT TIMAH": (1.3294, 103.8021), "CENTRAL AREA": (1.2868, 103.8545), "CHOA CHU KANG": (1.3840, 103.7470),
    "CLEMENTI": (1.3162, 103.7649), "GEYLANG": (1.3201, 103.8918), "HOUGANG": (1.3612, 103.8863),
    "JURONG EAST": (1.3329, 103.7436), "JURONG WEST": (1.3404, 103.7090), "KALLANG/WHAMPOA": (1.3100, 103.8651),
    "MARINE PARADE": (1.3020, 103.9072), "PASIR RIS": (1.3721, 103.9474), "PUNGGOL": (1.3984, 103.9072),
    "QUEENSTOWN": (1.2942, 103.7861), "SEMBAWANG": (1.4491, 103.8185), "SENGKANG": (1.3868, 103.8914),
    "SERANGOON": (1.3554, 103.8679), "TAMPINES": (1.3496, 103.9568), "TOA PAYOH": (1.3343, 103.8563),
    "WOODLANDS": (1.4382, 103.7890), "YISHUN": (1.4304, 103.8354),
}

NYC_BOROUGH_MAP: dict[str, tuple[str, float, float]] = {
    "1": ("Manhattan", 40.7831, -73.9712),
    "2": ("Bronx", 40.8448, -73.8648),
    "3": ("Brooklyn", 40.6782, -73.9442),
    "4": ("Queens", 40.7282, -73.7949),
    "5": ("Staten Island", 40.5795, -74.1502),
}

LONDON_BOROUGH_COORDS: dict[str, tuple[float, float]] = {
    "CITY OF WESTMINSTER": (51.4975, -0.1357), "KENSINGTON AND CHELSEA": (51.5020, -0.1947),
    "CAMDEN": (51.5290, -0.1255), "ISLINGTON": (51.5416, -0.1022), "TOWER HAMLETS": (51.5203, -0.0293),
    "HACKNEY": (51.5450, -0.0553), "SOUTHWARK": (51.5035, -0.0804), "LAMBETH": (51.4571, -0.1231),
    "WANDSWORTH": (51.4571, -0.1919), "HAMMERSMITH AND FULHAM": (51.4927, -0.2339),
    "GREENWICH": (51.4892, 0.0648), "LEWISHAM": (51.4415, -0.0117), "NEWHAM": (51.5255, 0.0352),
    "RICHMOND UPON THAMES": (51.4479, -0.3260), "MERTON": (51.4098, -0.1949),
    "KINGSTON UPON THAMES": (51.4085, -0.3064), "EALING": (51.5130, -0.3089),
    "BARNET": (51.6252, -0.1517), "BRENT": (51.5588, -0.2817), "HARINGEY": (51.5906, -0.1110),
    "ENFIELD": (51.6538, -0.0799), "WALTHAM FOREST": (51.5908, -0.0134),
    "REDBRIDGE": (51.5590, 0.0741), "BROMLEY": (51.4039, 0.0198), "CROYDON": (51.3762, -0.0982),
    "SUTTON": (51.3618, -0.1945), "HOUNSLOW": (51.4746, -0.3680), "HILLINGDON": (51.5441, -0.4760),
    "HARROW": (51.5898, -0.3346), "BEXLEY": (51.4549, 0.1505), "HAVERING": (51.5812, 0.1837),
    "BARKING AND DAGENHAM": (51.5607, 0.1557), "CITY OF LONDON": (51.5155, -0.0922),
}


def _http_get(url: str, timeout: int = 30, retries: int = 3) -> bytes:
    """HTTP GET with exponential backoff retries (data-engineering-data-pipeline pattern)."""
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "KHOR-GLOBAL-ETL/2.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:
            last_err = exc
            time.sleep(1.5 * (2**attempt))
    raise RuntimeError(f"Failed GET {url} after {retries} retries: {last_err}")


def fetch_live_fx_rates() -> dict:
    """Fetch live USD exchange rates from ECB Frankfurter API with AED peg & graceful fallback."""
    now_iso = datetime.now(timezone.utc).isoformat()
    try:
        raw = _http_get("https://api.frankfurter.app/latest?from=USD&to=SGD,GBP,IDR", timeout=15)
        payload = json.loads(raw.decode("utf-8"))
        rates = {
            "USD": 1.0,
            "AED": AED_PEG,
            "SGD": float(payload["rates"]["SGD"]),
            "GBP": float(payload["rates"]["GBP"]),
            "IDR": float(payload["rates"]["IDR"]),
        }
        meta = {"source": "Frankfurter ECB Live API + CBUAE AED Peg", "as_of": payload.get("date", now_iso[:10]), "fetched_at_utc": now_iso, "rates": rates}
        print(f"    [FX] Live ECB rates ({meta['as_of']}): SGD={rates['SGD']}, GBP={rates['GBP']}, IDR={rates['IDR']:,.0f}, AED={rates['AED']}")
        return meta
    except Exception as exc:
        print(f"    [FX] Live API unavailable ({exc}); using documented fallback rates.")
        return {"source": "Fallback Reference Rates", "as_of": now_iso[:10], "fetched_at_utc": now_iso, "rates": dict(DEFAULT_FX_USD)}


def extract_dubai(fx: dict[str, float], extracted_at: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load Dubai secondary sales + monthly panel from local kagglehub cache / download."""
    print("[1/5] Extracting Dubai (DXB) from Kaggle DLD-referenced compilation...")
    cache_dir = os.path.expanduser(
        r"~/.cache/kagglehub/datasets/sergionefedov/dubai-real-estate-sales-and-rentals-20202026/versions/2"
    )
    if os.path.exists(cache_dir):
        path = cache_dir
    else:
        import kagglehub
        path = kagglehub.dataset_download("sergionefedov/dubai-real-estate-sales-and-rentals-20202026")

    sec = pd.read_csv(os.path.join(path, "secondary_sales.csv"))
    sec["date_listed"] = pd.to_datetime(sec["date_listed"], errors="coerce")
    sec = sec.dropna(subset=["price_usd", "area_sqft", "zone"]).copy()
    sec = sec[(sec["price_usd"] >= 50_000) & (sec["area_sqft"] >= 200)]

    # Deterministic stratified sample of 15,000 rows for balanced global canonical table
    sec_sub = sec.sort_values("date_listed").tail(15_000).reset_index(drop=True)
    prop_map = {"apartment": "Apartment / Flat", "villa": "Villa / House"}
    canon = pd.DataFrame({
        "record_id": "DXB-" + sec_sub["id"].astype(str),
        "city": "Dubai",
        "city_code": "DXB",
        "country": "UAE",
        "district": sec_sub["zone"].astype(str).str.strip(),
        "date": sec_sub["date_listed"].dt.strftime("%Y-%m-%d"),
        "price_local": sec_sub["price_usd"] * fx["AED"],
        "currency": "AED",
        "price_usd": sec_sub["price_usd"].astype(float),
        "area_sqft": sec_sub["area_sqft"].astype(float),
        "price_per_sqft_usd": sec_sub["price_usd"].astype(float) / sec_sub["area_sqft"].astype(float),
        "bedrooms": sec_sub["bedrooms"].astype(float),
        "property_type": sec_sub["property_category"].str.lower().map(prop_map).fillna("Other Residential"),
        "tenure": np.where(sec_sub["is_freehold"] == True, "Freehold", "Leasehold"),
        "year_built": pd.to_numeric(sec_sub.get("year_built"), errors="coerce"),
        "lat": pd.to_numeric(sec_sub["lat"], errors="coerce"),
        "lon": pd.to_numeric(sec_sub["lon"], errors="coerce"),
        "source_type": "Open Market Listings & DLD Panels",
        "source_name": "Kaggle: sergionefedov/dubai-real-estate-sales-and-rentals-20202026",
        "extracted_at_utc": extracted_at,
    })

    # Monthly median index across full Dubai history
    area = pd.read_csv(os.path.join(path, "area_prices_monthly.csv"))
    area["date"] = pd.to_datetime(area["year_month"], errors="coerce")
    m_dxb = (
        area.groupby("date")["secondary_price_per_sqft_usd"]
        .median()
        .reset_index()
        .rename(columns={"secondary_price_per_sqft_usd": "median_metric_usd"})
    )
    m_dxb["city"] = "Dubai"
    m_dxb["city_code"] = "DXB"
    m_dxb["metric_type"] = "Median Price/sqft (USD)"
    print(f"    [DXB] Loaded {len(canon):,} canonical records + {len(m_dxb)} monthly index periods.")
    return canon, m_dxb


def extract_singapore(fx: dict[str, float], extracted_at: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fetch official Singapore Government HDB Resale Deeds & Rental Approvals via data.gov.sg Live API."""
    print("[2/5] Extracting Singapore (SGP) from data.gov.sg Official Live API...")
    resale_rid = "d_8b84c4ee58e3cfc0ece0d773c8ca6abc"
    rent_rid = "d_c9f57187485a850908655db0e8cfe651"

    # Fetch recent official HDB resale deeds sorted newest-first (2022-2026)
    records = []
    limit = 5000
    for page in range(3):  # 15,000 official closed resale transactions
        offset = page * limit
        url = (
            f"https://data.gov.sg/api/action/datastore_search?resource_id={resale_rid}"
            f"&limit={limit}&offset={offset}&sort=month%20desc"
        )
        payload = json.loads(_http_get(url, timeout=30).decode("utf-8"))
        batch = payload.get("result", {}).get("records", [])
        if not batch:
            break
        records.extend(batch)

    sg = pd.DataFrame(records)
    sg["resale_price"] = pd.to_numeric(sg["resale_price"], errors="coerce")
    sg["floor_area_sqm"] = pd.to_numeric(sg["floor_area_sqm"], errors="coerce")
    sg["lease_commence_date"] = pd.to_numeric(sg["lease_commence_date"], errors="coerce")
    sg = sg.dropna(subset=["resale_price", "floor_area_sqm", "town", "month"]).copy()
    sg = sg[(sg["resale_price"] >= 100_000) & (sg["floor_area_sqm"] >= 20)]

    bed_map = {"1 ROOM": 1.0, "2 ROOM": 1.0, "3 ROOM": 2.0, "4 ROOM": 3.0, "5 ROOM": 4.0, "EXECUTIVE": 4.0, "MULTI-GENERATION": 5.0}
    area_sqft = sg["floor_area_sqm"] * SQM_TO_SQFT
    price_usd = sg["resale_price"] / fx["SGD"]

    # Deterministic slight coordinate jitter around town centroid for non-overlapping map scatter
    rng = np.random.default_rng(42)
    lats = sg["town"].map(lambda t: SG_TOWN_COORDS.get(str(t).upper(), (1.3521, 103.8198))[0]).values + rng.normal(0, 0.004, len(sg))
    lons = sg["town"].map(lambda t: SG_TOWN_COORDS.get(str(t).upper(), (1.3521, 103.8198))[1]).values + rng.normal(0, 0.004, len(sg))

    canon = pd.DataFrame({
        "record_id": "SGP-" + sg["_id"].astype(str),
        "city": "Singapore",
        "city_code": "SGP",
        "country": "Singapore",
        "district": sg["town"].astype(str).str.title(),
        "date": sg["month"].astype(str) + "-01",
        "price_local": sg["resale_price"].astype(float),
        "currency": "SGD",
        "price_usd": price_usd.astype(float),
        "area_sqft": area_sqft.astype(float),
        "price_per_sqft_usd": (price_usd / area_sqft).astype(float),
        "bedrooms": sg["flat_type"].astype(str).str.upper().map(bed_map),
        "property_type": "Apartment / Flat",
        "tenure": "Leasehold",  # HDB 99-year statutory lease
        "year_built": sg["lease_commence_date"].astype(float),
        "lat": lats,
        "lon": lons,
        "source_type": "Official Government Deed (Live API)",
        "source_name": "Singapore data.gov.sg — HDB Resale Flat Prices",
        "extracted_at_utc": extracted_at,
    })

    # Fetch official HDB rental approvals to compute real empirical Singapore gross yields by town!
    rent_records = []
    for page in range(2):  # 10,000 official rental contracts
        url = (
            f"https://data.gov.sg/api/action/datastore_search?resource_id={rent_rid}"
            f"&limit=5000&offset={page * 5000}&sort=rent_approval_date%20desc"
        )
        payload = json.loads(_http_get(url, timeout=30).decode("utf-8"))
        batch = payload.get("result", {}).get("records", [])
        if not batch:
            break
        rent_records.extend(batch)

    sg_rent = pd.DataFrame(rent_records)
    sg_rent["monthly_rent"] = pd.to_numeric(sg_rent["monthly_rent"], errors="coerce")
    sg_rent["district"] = sg_rent["town"].astype(str).str.title()
    rent_by_town = sg_rent.groupby("district")["monthly_rent"].agg(median_monthly_rent_sgd="median", n_rentals="count").reset_index()
    price_by_town = canon.groupby("district").agg(median_price_sgd=("price_local", "median"), n_sales=("record_id", "count")).reset_index()
    sg_yield = pd.merge(price_by_town, rent_by_town, on="district", how="inner")
    sg_yield["annual_rent_sgd"] = sg_yield["median_monthly_rent_sgd"] * 12.0
    sg_yield["gross_yield_pct"] = (sg_yield["annual_rent_sgd"] / sg_yield["median_price_sgd"]) * 100.0
    sg_yield["median_price_usd"] = sg_yield["median_price_sgd"] / fx["SGD"]

    # Sample historical offsets across the 245k HDB dataset so SGP has multi-year monthly index (2020-2026)
    hist_records = []
    for off in [80_000, 115_000, 150_000, 185_000, 215_000]:
        q_url = f"https://data.gov.sg/api/action/datastore_search?resource_id={resale_rid}&limit=2000&offset={off}"
        try:
            pl = json.loads(_http_get(q_url, timeout=25).decode("utf-8"))
            hist_records.extend(pl.get("result", {}).get("records", []))
        except Exception:
            pass
    frames = [sg[["month", "resale_price", "floor_area_sqm"]]]
    if hist_records:
        hdf = pd.DataFrame(hist_records)
        if {"month", "resale_price", "floor_area_sqm"}.issubset(hdf.columns):
            frames.append(hdf[["month", "resale_price", "floor_area_sqm"]])
    all_sg_for_idx = pd.concat(frames, ignore_index=True)
    all_sg_for_idx["resale_price"] = pd.to_numeric(all_sg_for_idx["resale_price"], errors="coerce")
    all_sg_for_idx["floor_area_sqm"] = pd.to_numeric(all_sg_for_idx["floor_area_sqm"], errors="coerce")
    all_sg_for_idx = all_sg_for_idx.dropna()
    all_sg_for_idx = all_sg_for_idx[(all_sg_for_idx["resale_price"] >= 100_000) & (all_sg_for_idx["floor_area_sqm"] >= 20)]
    all_sg_for_idx["date"] = pd.to_datetime(all_sg_for_idx["month"] + "-01", errors="coerce")
    all_sg_for_idx["psf_usd"] = (all_sg_for_idx["resale_price"] / fx["SGD"]) / (all_sg_for_idx["floor_area_sqm"] * SQM_TO_SQFT)
    m_sgp = (
        all_sg_for_idx.dropna(subset=["date"])
        .groupby("date")["psf_usd"]
        .median()
        .reset_index()
        .rename(columns={"psf_usd": "median_metric_usd"})
    )
    m_sgp["city"] = "Singapore"
    m_sgp["city_code"] = "SGP"
    m_sgp["metric_type"] = "Median Price/sqft (USD)"
    print(f"    [SGP] Loaded {len(canon):,} official deeds, {len(sg_yield)} town rental yields, {len(m_sgp)} monthly periods.")
    return canon, m_sgp, sg_yield


def extract_nyc(fx: dict[str, float], extracted_at: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch official New York City DOF Rolling Sales via NYC Open Data Live Socrata API."""
    print("[3/5] Extracting New York City (NYC) from NYC Open Data Official Live API...")
    where_clause = urllib.parse.quote("sale_price >= 150000 AND gross_square_feet >= 250")
    url = (
        f"https://data.cityofnewyork.us/resource/usep-8jbt.json"
        f"?%24limit=15000&%24where={where_clause}&%24order=sale_date%20DESC"
    )
    raw = _http_get(url, timeout=40)
    nyc = pd.DataFrame(json.loads(raw.decode("utf-8")))

    nyc["sale_price"] = pd.to_numeric(nyc["sale_price"], errors="coerce")
    nyc["gross_square_feet"] = pd.to_numeric(nyc["gross_square_feet"], errors="coerce")
    nyc["year_built"] = pd.to_numeric(nyc.get("year_built"), errors="coerce")
    nyc["sale_date"] = pd.to_datetime(nyc["sale_date"], errors="coerce")
    nyc = nyc.dropna(subset=["sale_price", "gross_square_feet", "sale_date", "borough"]).copy()
    # Filter realistic residential arm's-length transactions (exclude bulk commercial buildings)
    nyc = nyc[
        (nyc["sale_price"].between(150_000, 25_000_000))
        & (nyc["gross_square_feet"].between(250, 15_000))
    ].copy()

    def _map_nyc_type(cat: str) -> str:
        c = str(cat).upper()
        if any(k in c for k in ["ONE FAMILY", "TWO FAMILY", "THREE FAMILY"]):
            return "Villa / House"
        if any(k in c for k in ["COOP", "CONDO", "APARTMENT", "RENTAL"]):
            return "Apartment / Flat"
        return "Other Residential"

    nyc["borough_name"] = nyc["borough"].astype(str).map(lambda b: NYC_BOROUGH_MAP.get(b, ("Manhattan", 40.7831, -73.9712))[0])
    nyc["district_clean"] = nyc["borough_name"] + " · " + nyc["neighborhood"].astype(str).str.strip().str.title()

    rng = np.random.default_rng(101)
    lats = nyc["borough"].astype(str).map(lambda b: NYC_BOROUGH_MAP.get(b, ("Manhattan", 40.7831, -73.9712))[1]).values + rng.normal(0, 0.018, len(nyc))
    lons = nyc["borough"].astype(str).map(lambda b: NYC_BOROUGH_MAP.get(b, ("Manhattan", 40.7831, -73.9712))[2]).values + rng.normal(0, 0.018, len(nyc))

    canon = pd.DataFrame({
        "record_id": ["NYC-" + str(i) for i in range(len(nyc))],
        "city": "New York City",
        "city_code": "NYC",
        "country": "United States",
        "district": nyc["borough_name"].values,
        "date": nyc["sale_date"].dt.strftime("%Y-%m-%d").values,
        "price_local": nyc["sale_price"].astype(float).values,
        "currency": "USD",
        "price_usd": nyc["sale_price"].astype(float).values,
        "area_sqft": nyc["gross_square_feet"].astype(float).values,
        "price_per_sqft_usd": (nyc["sale_price"].astype(float) / nyc["gross_square_feet"].astype(float)).values,
        "bedrooms": np.nan,  # NYC DOF Rolling Sales does not publish bedroom count
        "property_type": nyc["building_class_category"].map(_map_nyc_type).values,
        "tenure": "Freehold",
        "year_built": nyc["year_built"].where(nyc["year_built"] > 1800, np.nan).values,
        "lat": lats,
        "lon": lons,
        "source_type": "Official Government Deed (Live API)",
        "source_name": "NYC Open Data — Department of Finance Rolling Sales",
        "extracted_at_utc": extracted_at,
    })

    nyc["month_dt"] = nyc["sale_date"].dt.to_period("M").dt.to_timestamp()
    nyc["psf_usd"] = nyc["sale_price"] / nyc["gross_square_feet"]
    m_nyc = (
        nyc.groupby("month_dt")["psf_usd"]
        .median()
        .reset_index()
        .rename(columns={"month_dt": "date", "psf_usd": "median_metric_usd"})
    )
    m_nyc["city"] = "New York City"
    m_nyc["city_code"] = "NYC"
    m_nyc["metric_type"] = "Median Price/sqft (USD)"
    print(f"    [NYC] Loaded {len(canon):,} official deeds + {len(m_nyc)} monthly periods.")
    return canon, m_nyc


def extract_london(fx: dict[str, float], extracted_at: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stream official UK HM Land Registry Price Paid Data CSV filtered strictly to GREATER LONDON."""
    print("[4/5] Extracting London (LON) from UK HM Land Registry Official Open Data...")
    # Stream pp-2025.csv line-by-line (filtering Greater London on the fly so memory stays tiny!)
    urls = [
        "http://prod.publicdata.landregistry.gov.uk.s3-website-eu-west-1.amazonaws.com/pp-2025.csv",
        "http://prod.publicdata.landregistry.gov.uk.s3-website-eu-west-1.amazonaws.com/pp-monthly-update-new-version.csv",
    ]
    rows = []
    seen_ids = set()
    prop_map = {"F": "Apartment / Flat", "T": "Townhouse / Terraced", "S": "Villa / House", "D": "Villa / House", "O": "Other Residential"}
    tenure_map = {"F": "Freehold", "L": "Leasehold"}

    for url in urls:
        req = urllib.request.Request(url, headers={"User-Agent": "KHOR-GLOBAL-ETL/2.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            text_stream = io.TextIOWrapper(resp, encoding="utf-8", errors="replace")
            reader = csv.reader(text_stream)
            for r in reader:
                if len(r) < 15:
                    continue
                county = r[13].strip().upper()
                if county != "GREATER LONDON":
                    continue
                tx_id = r[0].strip("{}")
                if tx_id in seen_ids:
                    continue
                try:
                    price_gbp = float(r[1])
                except ValueError:
                    continue
                if not (100_000 <= price_gbp <= 25_000_000):
                    continue
                p_type = r[4].strip().upper()
                if p_type == "O":  # exclude non-residential/other commercial plots
                    continue
                seen_ids.add(tx_id)
                rows.append((
                    tx_id,
                    r[2][:10],
                    price_gbp,
                    prop_map.get(p_type, "Other Residential"),
                    tenure_map.get(r[6].strip().upper(), "Unknown"),
                    r[12].strip().upper(),  # London Borough (district)
                ))

    lon_df = pd.DataFrame(rows, columns=["tx_id", "date", "price_gbp", "property_type", "tenure", "borough_upper"])
    lon_df["date_dt"] = pd.to_datetime(lon_df["date"], errors="coerce")
    lon_df = lon_df.dropna(subset=["date_dt"]).sort_values("date_dt")

    # Monthly index computed on ALL Greater London deeds before sampling
    lon_df["month_dt"] = lon_df["date_dt"].dt.to_period("M").dt.to_timestamp()
    lon_df["price_usd"] = lon_df["price_gbp"] / fx["GBP"]
    m_lon = (
        lon_df[lon_df["date_dt"] >= "2021-01-01"]
        .groupby("month_dt")["price_usd"]
        .median()
        .reset_index()
        .rename(columns={"month_dt": "date", "price_usd": "median_metric_usd"})
    )
    m_lon["city"] = "London"
    m_lon["city_code"] = "LON"
    m_lon["metric_type"] = "Median Sale Price (USD)"

    # Cap canonical sample to latest 15,000 official London deeds for crisp speed
    lon_sub = lon_df.tail(15_000).reset_index(drop=True)
    rng = np.random.default_rng(202)
    lats = lon_sub["borough_upper"].map(lambda b: LONDON_BOROUGH_COORDS.get(b, (51.5074, -0.1278))[0]).values + rng.normal(0, 0.008, len(lon_sub))
    lons = lon_sub["borough_upper"].map(lambda b: LONDON_BOROUGH_COORDS.get(b, (51.5074, -0.1278))[1]).values + rng.normal(0, 0.010, len(lon_sub))

    canon = pd.DataFrame({
        "record_id": "LON-" + lon_sub["tx_id"].astype(str).str[:12],
        "city": "London",
        "city_code": "LON",
        "country": "United Kingdom",
        "district": lon_sub["borough_upper"].str.title(),
        "date": lon_sub["date"],
        "price_local": lon_sub["price_gbp"].astype(float),
        "currency": "GBP",
        "price_usd": lon_sub["price_usd"].astype(float),
        "area_sqft": np.nan,  # UK HM Land Registry PPD does not report floor area
        "price_per_sqft_usd": np.nan,
        "bedrooms": np.nan,
        "property_type": lon_sub["property_type"],
        "tenure": lon_sub["tenure"],
        "year_built": np.nan,
        "lat": lats,
        "lon": lons,
        "source_type": "Official Government Deed (Registry CSV)",
        "source_name": "UK HM Land Registry — Price Paid Data (Greater London)",
        "extracted_at_utc": extracted_at,
    })
    print(f"    [LON] Loaded {len(canon):,} official deeds (from {len(lon_df):,} Greater London rows) + {len(m_lon)} monthly periods.")
    return canon, m_lon


def extract_jakarta(fx: dict[str, float], extracted_at: str) -> pd.DataFrame:
    """Load Jakarta / Jabodetabek real estate listings from Kaggle (Rumah123) and harmonize to canonical schema."""
    print("[5/5] Extracting Jakarta / Jabodetabek (JKT) from Kaggle open listings...")
    import kagglehub

    jkt_dir = kagglehub.dataset_download("nafisbarizki/daftar-harga-rumah-jabodetabek")
    jkt = pd.read_csv(os.path.join(jkt_dir, "jabodetabek_house_price.csv"))
    jkt["city_clean"] = jkt["city"].astype(str).str.strip()
    jkt["district_clean"] = jkt["district"].astype(str).str.strip()
    jkt["price_in_rp"] = pd.to_numeric(jkt["price_in_rp"], errors="coerce")
    jkt["building_size_m2"] = pd.to_numeric(jkt["building_size_m2"], errors="coerce")
    jkt = jkt.dropna(subset=["price_in_rp", "building_size_m2", "city_clean"]).copy()
    jkt = jkt[(jkt["price_in_rp"] >= 150_000_000) & (jkt["price_in_rp"] <= 200_000_000_000) & (jkt["building_size_m2"].between(18, 2500))].copy()

    def _map_tenure(cert: str) -> str:
        c = str(cert).lower()
        if "shm" in c:
            return "Freehold"
        if "hgb" in c or "strata" in c or "hak pakai" in c:
            return "Leasehold"
        return "Unknown"

    area_sqft = jkt["building_size_m2"] * SQM_TO_SQFT
    price_usd = jkt["price_in_rp"] / fx["IDR"]

    canon = pd.DataFrame({
        "record_id": "JKT-" + jkt["ads_id"].astype(str),
        "city": "Jakarta (Jabodetabek)",
        "city_code": "JKT",
        "country": "Indonesia",
        "district": jkt["city_clean"],
        "date": None,  # Cross-sectional listing snapshot (honestly flagged as NaT)
        "price_local": jkt["price_in_rp"].astype(float),
        "currency": "IDR",
        "price_usd": price_usd.astype(float),
        "area_sqft": area_sqft.astype(float),
        "price_per_sqft_usd": (price_usd / area_sqft).astype(float),
        "bedrooms": pd.to_numeric(jkt["bedrooms"], errors="coerce"),
        "property_type": "Villa / House",
        "tenure": jkt["certificate"].map(_map_tenure),
        "year_built": pd.to_numeric(jkt["year_built"], errors="coerce").where(lambda s: s.between(1950, 2026)),
        "lat": pd.to_numeric(jkt["lat"], errors="coerce"),
        "lon": pd.to_numeric(jkt["long"], errors="coerce"),
        "source_type": "Open Market Asking Listings",
        "source_name": "Kaggle: nafisbarizki/daftar-harga-rumah-jabodetabek (Rumah123)",
        "extracted_at_utc": extracted_at,
    })
    print(f"    [JKT] Loaded {len(canon):,} canonical records across {canon['district'].nunique()} Jabodetabek sub-cities.")
    return canon


def run_global_etl() -> dict:
    """Execute full 5-city ETL pipeline and persist canonical compressed dataset + monthly index + FX JSON."""
    os.makedirs(DATA_DIR, exist_ok=True)
    extracted_at = datetime.now(timezone.utc).isoformat()

    fx_meta = fetch_live_fx_rates()
    fx = fx_meta["rates"]
    with open(FX_PATH, "w", encoding="utf-8") as f:
        json.dump(fx_meta, f, indent=2)

    dxb_canon, m_dxb = extract_dubai(fx, extracted_at)
    sgp_canon, m_sgp, sg_yield = extract_singapore(fx, extracted_at)
    nyc_canon, m_nyc = extract_nyc(fx, extracted_at)
    lon_canon, m_lon = extract_london(fx, extracted_at)
    jkt_canon = extract_jakarta(fx, extracted_at)

    global_canon = pd.concat([dxb_canon, sgp_canon, nyc_canon, lon_canon, jkt_canon], ignore_index=True)
    global_canon.to_csv(CANONICAL_PATH, index=False, compression="gzip")

    monthly_idx = pd.concat([m_dxb, m_sgp, m_nyc, m_lon], ignore_index=True)
    monthly_idx["date"] = pd.to_datetime(monthly_idx["date"]).dt.strftime("%Y-%m-%d")
    monthly_idx.to_csv(MONTHLY_INDEX_PATH, index=False)

    sg_yield.to_csv(SG_RENT_SUMMARY_PATH, index=False)

    summary = {
        "total_canonical_records": int(len(global_canon)),
        "by_city": global_canon["city"].value_counts().to_dict(),
        "monthly_index_rows": int(len(monthly_idx)),
        "fx_as_of": fx_meta["as_of"],
    }
    print(f"\n[DONE] Saved {len(global_canon):,} unified 5-city records to {CANONICAL_PATH} ({os.path.getsize(CANONICAL_PATH)/1e6:.2f} MB)!")
    return summary


if __name__ == "__main__":
    run_global_etl()
