# KHOR GLOBAL — Unified Data Dictionary & Provenance Specification

This document describes the canonical 5-city schema (`data/global_canonical.csv.gz`), supporting live-ingested global tables, and the 5 relational Dubai deep-dive tables.

---

## 1. Credible Data Sources & Provenance Matrix

| Hub | Code | Provenance Category | Authoritative Source & Identifier | Spatial Granularity | Temporal Coverage |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **Singapore** | `SGP` | Official Government Deed (Live API) | `data.gov.sg` — HDB Resale Flat Prices (`d_8b84c4ee58e3cfc0ece0d773c8ca6abc`) & Official Town Rental Medians (`d_c9f57187485a850908655db0e8cfe651`) | 26 HDB Towns | Monthly deeds (50-month history + live 2026) |
| **New York City** | `NYC` | Official Government Deed (Live API) | NYC Open Data — Department of Finance Rolling Sales (`data.cityofnewyork.us/resource/usep-8jbt.json`) | 5 Boroughs | Trailing rolling 9–12 months |
| **London** | `LON` | Official Government Deed (Registry CSV) | UK HM Land Registry — Price Paid Data (`pp-2025.csv` & monthly update, filtered to `GREATER LONDON`) | 33 London Boroughs | 67-month index + latest 15,000 deeds |
| **Dubai** | `DXB` | Open Market Listings & Panels | Kaggle `sergionefedov/dubai-real-estate-sales-and-rentals-20202026` (5 relational tables, 93,439 rows) | 52 Zones / Communities | 2020-01 to 2026-04 |
| **Jakarta (Jabodetabek)** | `JKT` | Open Market Asking Listings | Kaggle `nafisbarizki/daftar-harga-rumah-jabodetabek` (Rumah123, 3,553 rows × 27 raw features) | 9 Cities / Regencies | Cross-sectional snapshot |
| **Foreign Exchange** | `FX` | Official Central Bank Reference | European Central Bank via `api.frankfurter.app` + CBUAE `AED` peg (`3.6725`) | `USD`, `AED`, `SGD`, `GBP`, `IDR` | Live snapshot (`data/fx_rates.json`) |

---

## 2. Canonical 5-City Schema (`data/global_canonical.csv.gz`)

| Column | Type | Description | Structural Missingness Notes |
| :--- | :--- | :--- | :--- |
| `record_id` | `string` | Unique prefixed record key (`DXB-...`, `SGP-...`, etc.) | 100% populated |
| `city` / `city_code` | `string` | Standardized city name and 3-letter IATA/ISO hub code | 100% populated |
| `country` | `string` | Sovereign jurisdiction (`UAE`, `Singapore`, `United Kingdom`, `United States`, `Indonesia`) | 100% populated |
| `district` | `string` | Sub-city neighborhood, town, borough, or regency | 100% populated |
| `date` | `date` | Transaction or listing date (`YYYY-MM-DD`) | `NaT` for Jakarta cross-sectional snapshot |
| `price_local` / `currency` | `float` / `string` | Original local-currency transaction or asking price | 100% populated |
| `price_usd` | `float` | Price normalized to USD via live ECB FX ledger | 100% populated, strictly `> 0` |
| `area_sqft` | `float` | Interior floor area converted to square feet | `NaN` for `LON` (omitted by UK HM Land Registry PPD) |
| `price_per_sqft_usd` | `float` | Derived `price_usd / area_sqft` | `NaN` for `LON` |
| `bedrooms` | `float` | Standardized bedroom count | `NaN` for `LON` and `NYC` (omitted by source registries) |
| `property_type` | `string` | Harmonized class (`Apartment / Flat`, `Villa / House`, `Townhouse / Terraced`, `Other Residential`) | 100% populated |
| `tenure` | `string` | Legal ownership class (`Freehold`, `Leasehold`, `Unknown`) | 100% populated |
| `year_built` | `float` | Year of construction or HDB lease commencement | `NaN` for `LON`; 59.1% populated for `JKT` |
| `lat` / `lon` | `float` | WGS-84 geographic coordinates validated per city bounding box | 100% populated |
| `source_type` / `source_name` | `string` | Explicit provenance tag distinguishing official deeds from open listings | 100% populated |

---

## 3. Supporting Global & City Deep-Dive Tables

- **`data/global_monthly_index.csv`**: Monthly median USD price index across timestamped markets (`DXB`, `SGP`, `LON`, `NYC`) powering momentum charts and Cross-Border Markowitz `SLSQP` covariance.
- **`data/sg_rental_yields.csv`**: Empirical town-level gross rental yields across 25 Singapore HDB towns (`median_annual_rent_sgd / median_resale_price_sgd * 100`) joined directly from live `data.gov.sg` rental and resale APIs.
- **Dubai 5-Table Relational Suite** (`kagglehub` cache):
  1. `secondary_sales.csv` (50,000 rows × 29 cols): Resale residential listings with floor, view, Burj Khalifa distance, Metro walking time, and coordinates.
  2. `off_plan.csv` (12,000 rows × 28 cols): Developer launches (`developer_tier`, `launch_year`, `handover_year`, `payment_plan`).
  3. `rentals.csv` (25,000 rows × 24 cols): Yearly and short-term rental listings.
  4. `area_prices_monthly.csv` (6,384 rows × 14 cols): Monthly community panels with secondary/off-plan/rental USD/sqft and `cbuae_base_rate_pct`.
  5. `metro_stations.csv` (55 rows × 6 cols): Dubai Red & Green Line metro coordinates.
- **Jakarta Raw Landed Suite** (`jabodetabek_house_price.csv`, 3,553 rows × 27 cols): Preserves `land_size_m2`, `building_size_m2`, `certificate` (SHM/HGB/PPJB), `electricity`, `floors`, `carports`, `garages`, and `property_condition` for dedicated Jakarta Hedonic OLS research.
