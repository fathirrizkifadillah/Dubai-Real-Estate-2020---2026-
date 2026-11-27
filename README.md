# KHOR GLOBAL — Cross-Border Real Estate Intelligence & Quantitative Decision Platform (2020–2026)

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Multipage_App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![CI Status](https://img.shields.io/badge/CI-GitHub_Actions-2088FF?logo=githubactions&logoColor=white)](.github/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-10b981.svg)](LICENSE)

**KHOR GLOBAL** adalah platform analitik properti lintas negara dan *Decision Support System* (DSS) yang membandingkan **5 pasar properti global** dalam satu skema kanonik berbasis USD (konversi kurs *live* ECB) serta menyediakan *deep-dive* ekonometrika & risiko mendalam untuk pasar Dubai:

> **Dubai (`DXB`)** · **Singapore (`SGP`)** · **London (`LON`)** · **New York City (`NYC`)** · **Jakarta / Jabodetabek (`JKT`)**

Platform ini menggabungkan **pipeline ETL multi-sumber** (3 registri akta pemerintah resmi + 2 pasar *listing* terbuka), **Automated Valuation Model (AVM) terpadu 5 kota** dengan interval ketidakpastian `Q10`–`Q90`, **simulator arbitrase pajak lintas yurisdiksi (`Foreign Investor` vs. `Local Resident`)**, **optimasi portofolio Markowitz (`SLSQP`) berbasis kovarians empiris**, serta aplikasi **Streamlit 10 halaman** yang telah diuji otomatis dengan `pytest` dan headless `AppTest`.

---

## Ringkasan Cepat untuk Recruiter & Pembaca Teknis

| Dimensi | Implementasi Terverifikasi di Repositori |
| :--- | :--- |
| **Cakupan Data Global** | **62.833 catatan terstandardisasi** di 5 kota (`data/global_canonical.csv.gz`) + **93.439 catatan relasional** khusus *deep-dive* Dubai (`5 tabel`). |
| **Integrasi Sumber *Live*** | API Resmi Pemerintah: **Singapore `data.gov.sg`** (Resale + Rental), **NYC Open Data DOF**, **UK HM Land Registry Price Paid**, dan **ECB Live FX** (`api.frankfurter.app`). |
| **Machine Learning** | Unified 5-City AVM (`HistGradientBoostingRegressor` + `Q10`/`Q90`), Dubai Secondary & Off-Plan AVM, Leakage-Free Deal Classifier, K-Means Zone Clustering. |
| **Kuantitatif & Ekonometrika** | Global Markowitz Mean-Variance Optimizer (`scipy.optimize` SLSQP), `HC3`-Robust Hedonic OLS (Breusch-Pagan & VIF), Global Moran's *I*, 2D DSCR Stress Testing. |
| **Rekayasa & Kualitas** | Validasi kontrak data otomatis (`data_validation.py`), `models/metrics.json` sebagai *single source of truth*, 10 halaman Streamlit multipage, Docker multi-stage non-root, GitHub Actions CI. |

---

## 1. Sumber Data, Provenance & Keterbatasan Struktural

Seluruh data dinormalisasi ke USD menggunakan snapshot kurs ECB (`2026-11-26`: `AED=3.6725`, `SGD=1.2905`, `GBP=0.76314`, `IDR=18,394` di [data/fx_rates.json](data/fx_rates.json)). Proyek ini membedakan secara tegas antara **akta transaksi resmi pemerintah** dan **harga penawaran (*asking listings*)**:

| Hub | Kode | Baris Kanonik | Distrik | Median Harga (USD) | Median USD/sqft | Jenis Sumber (*Provenance*) | Sumber Data |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| **New York City** | `NYC` | 14.306 | 5 | `$988,000` | `$540` | **Official Government Deed (Live API)** | NYC Open Data — DOF Rolling Sales (`usep-8jbt`) |
| **Dubai** | `DXB` | 15.000 *(+93.4k deep-dive)* | 52 | `$737,000` | `$392` | **Open Market Listings & Panels** | Kaggle: `sergionefedov/dubai-real-estate-sales-and-rentals-20202026` |
| **London** | `LON` | 15.000 | 33 | `$655,188` | *N/A* | **Official Government Deed (Registry CSV)** | UK HM Land Registry — Price Paid Data (Greater London) |
| **Singapore** | `SGP` | 15.000 | 26 | `$494,382` | `$466` | **Official Government Deed (Live API)** | Singapore `data.gov.sg` — HDB Resale & Rental APIs |
| **Jakarta (Jabodetabek)** | `JKT` | 3.527 | 9 | `$81,548` | `$72` | **Open Market Asking Listings** | Kaggle: `nafisbarizki/daftar-harga-rumah-jabodetabek` (Rumah123) |

### Transparansi Keterbatasan Skema Lintas Negara
- **London (`LON`):** UK HM Land Registry Price Paid Data **tidak menyertakan luas lantai (`area_sqft`)** dan jumlah kamar tidur. Nilai ini dipertahankan sebagai `NaN` (tidak diimputasi paksa) dan ditangani secara native oleh percabangan `HistGradientBoostingRegressor`.
- **New York City (`NYC`):** NYC DOF Rolling Sales tidak mencatat jumlah kamar tidur (`bedrooms = NaN`) dan mencakup jendela bergulir 9–12 bulan terakhir.
- **Jakarta (`JKT`):** Dataset Rumah123 Jabodetabek bersifat *cross-sectional snapshot* tanpa tanggal transaksi (`date = NaT`), sehingga disertakan dalam Global AVM, Arbitrase Pajak, dan Peta Spasial, namun dikecualikan dari kovarians deret waktu bulanan Markowitz (yang menggunakan 4 kota bertanggal: `DXB`, `SGP`, `LON`, `NYC`).
- **Dubai (`DXB`):** Nama zona historis seperti `Mohammed Bin Rashid` dan `MBR City` berdampingan pada sumber mentah; auditor kualitas data (`data_validation.py`) mendeteksi dan menandainya (`WARN`) tanpa memutasi data mentah secara diam-diam.

---

## 2. Temuan Terverifikasi & Skor Model

Seluruh angka di bawah bersumber langsung dari [models/metrics.json](models/metrics.json) (dihasilkan oleh [train_models.py](train_models.py)) dan notebook tereksekusi [main.ipynb](main.ipynb).

### A. Unified Global 5-City AVM (Holdout $n = 12{,}565$)
Satu model `HistGradientBoostingRegressor` (target `log1p(price_usd)`) dibandingkan terhadap *baseline* **City-Median Dummy** (`R² = 0.024`, `MdAPE = 34.8%`):

| Cakupan Evaluasi | Holdout `n` | `R²` | `MAE (USD)` | `MAPE` | `MdAPE` | `PE20` *(±20%)* | `Q10–Q90 Cov.` | Catatan Struktural |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Global 5-City Aggregate** | **12.565** | **0.622** | **`$251,043`** | **22.7%** | **13.0%** | **65.4%** | **77.7%** | Melampaui City-Median Dummy (`R² = 0.024`) |
| Dubai (`DXB`) | 3.000 | **0.940** | `$170,957` | 14.5% | 11.6% | 74.1% | 74.8% | Fitur luas, kamar, koordinat lengkap |
| Singapore (`SGP`) | 3.000 | **0.903** | `$39,107` | 7.0% | 5.5% | 96.1% | 74.3% | Akta HDB resmi sangat terstandardisasi |
| Jakarta (`JKT`) | 703 | **0.719** | `$55,963` | 26.9% | 16.6% | 55.9% | 79.4% | Dispersi tinggi antara perumahan & klaster premium |
| New York City (`NYC`) | 2.862 | **0.431** | `$574,466` | 37.5% | 21.3% | 47.7% | 79.7% | Heterogenitas tinggi & `bedrooms` kosong di DOF |
| London (`LON`) | 3.000 | **0.311** | `$280,231` | 31.5% | 22.6% | 45.2% | 81.7% | **Tanpa `area_sqft`** di UK HM Land Registry PPD |

### B. Model & Diagnostik *Deep-Dive* Dubai Flagship

| Komponen / Model | Split / Konfigurasi | Metrik Utama | Perbandingan Baseline & Kejujuran Evaluasi |
| :--- | :--- | :--- | :--- |
| **Secondary AVM (HistGBR)** | Temporal split (cutoff `2025-01-31`, test `9.928`) | `R² = 0.829` · `MAPE = 22.0%` · `MAE = $298,633` | Mengungguli Ridge (`MAPE = 24.5%`) & Dummy Median (`R² = -0.196`) |
| **Off-Plan AVM (Random Forest)** | Temporal split (cutoff `2025-04-06`, test `2.400`) | `R² = 0.851` · `MAPE = 16.6%` · `PE20 = 65.8%` | `MAPE` lebih rendah dibanding Ridge (`20.5%`) |
| **Deal Screener Classifier** | Temporal split, **tanpa fitur *leakage* harga pasar** | `Acc = 90.90%` · `Macro F1 = 78.26%` · `AUC = 0.972` | Mengungguli Stratified Dummy (`Acc = 34.3%`, `F1 = 25.5%`); diverifikasi responsif terhadap perubahan harga |
| **Hedonic OLS (`HC3` Robust)** | Sampel `10.000`, `reference_view = "community"` | `R² = 0.871` · `F = 4,185` · `Max VIF = 17.2` | Breusch-Pagan `p = 9.13e-105` → standar error `HC3` wajib dipakai |
| **Spatial Autocorrelation** | 52 zona Dubai, 999 permutasi | Global Moran's *I* = `0.1584` (`z = 7.01`, `p = 0.001`) | Mengonfirmasi pengelompokan spasial harga yang signifikan secara statistik |
| **Zone Clustering (K-Means)** | 52 zona, `k = 4` | Silhouette = `0.346` · Davies-Bouldin = `0.997` | Pemetaan 4 klaster strategis pasar (Yield vs. Prime Capital) |
| **Macro Prophet CV (365 hari)** | Expanding CV (`initial=1095d`, `horizon=365d`) | `MAPE = 6.89%` · `RMSE = $41.5/sqft` | **Naive Persistence lebih akurat (`MAPE = 3.77%`)** — proyeksi Prophet disajikan murni sebagai skenario ilustratif, bukan prediksi terjamin |

---

## 3. Cuplikan Visualisasi Riset (`main.ipynb`)

Seluruh grafik berikut dihasilkan langsung saat menjalankan [main.ipynb](main.ipynb) dari sel pertama hingga terakhir tanpa error:

| Benchmark Harga & USD/sqft 5 Kota | Arbitrase Pajak: *Foreign Investor* vs. *Local Resident* |
| :---: | :---: |
| ![5-City Price Benchmark](plots/global_5city_price_benchmark.png) | ![Cross-Border Tax Arbitrage](plots/global_tax_arbitrage.png) |
| **Cross-Border Markowitz Frontier & Korelasi** | **Perbandingan Akurasi Global AVM per Kota** |
| ![Global Markowitz Frontier](plots/global_markowitz_frontier.png) | ![Global AVM Benchmarks](plots/global_avm_benchmarks.png) |

---

## 4. Arsitektur Aplikasi Streamlit (10 Halaman Multipage)

Aplikasi dibangun dengan Streamlit modern (`st.navigation`, `st.Page`, `@st.cache_data`, `@st.cache_resource`, `st.segmented_control`, dan pemilih 5 mata uang *live*: `USD`, `AED`, `SGD`, `GBP`, `IDR`):

1. **Global 5-City Intelligence**
   - `app_pages/00_global_arena.py` — Peta & KPI lintas 5 kota, tabel provenance, distribusi harga/sqft, dan *empirical yield* 25 kota HDB Singapura.
   - `app_pages/01_global_valuation.py` — Kalkulator Valuasi Global 5-Kota dengan pita ketidakpastian `Q10`–`Q90`, *waterfall* atribusi fitur lokal aditif, dan *deal screening*.
   - `app_pages/02_global_portfolio_dss.py` — Simulator Arbitrase Pajak (`Foreign Investor` vs. `Local Resident`), Global Markowitz Efficient Frontier (`SLSQP`), dan matriks korelasi lintas negara.
2. **Dubai Flagship Deep-Dive**
   - `app_pages/01_spatial_overview.py` — Peta spasial interaktif, Global Moran's *I*, dan elastisitas Hedonic OLS (`HC3`).
   - `app_pages/02_yields_clusters.py` — Analisis *rental yield*, klasterisasi K-Means 52 zona, dan perbandingan sewa *short-term* vs. *yearly*.
   - `app_pages/03_developer_pipeline.py` — Analisis *off-plan pipeline*, jadwal serah terima, dan premi pengembang berbasis regresi hedonik.
   - `app_pages/04_valuation_screener.py` — Valuasi Secondary & Off-Plan Dubai, atribusi fitur lokal, serta *deal screener* responsif harga.
   - `app_pages/05_portfolio_dss.py` — Optimasi Markowitz antar-zona Dubai, simulator *Buy-to-Let*, heatmap 2D DSCR *stress testing*, dan indikator indikatif Golden Visa (`AED 2M`).
   - `app_pages/06_macro_forecasting.py` — Dinamika suku bunga CBUAE dan proyeksi tren makro Prophet dengan pengungkapan *baseline* Naive Persistence.
3. **Governance & Audit**
   - `app_pages/07_data_governance.py` — *Scorecard* kontrak kualitas data 5 kota + 5 tabel Dubai, kurs ECB *live*, dan audit *metrics ledger*.

---

## 5. Cara Menjalankan Proyek (Reproduksi Penuh)

```bash
# 1. Clone repositori & masuk ke direktori proyek
git clone https://github.com/fathirrizkifadillah/Dubai-Real-Estate-2020---2026-.git
cd Dubai-Real-Estate-2020---2026-

# 2. Buat virtual environment & install dependensi
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate
pip install -r requirements.txt

# 3. (Opsional) Tarik ulang data live 5 kota (data.gov.sg, NYC DOF, UK Land Registry, ECB FX, Kaggle)
python -m data_connectors.global_etl

# 4. (Opsional) Latih ulang semua model & perbarui models/metrics.json
python train_models.py

# 5. Jalankan unit test & headless Streamlit AppTest (10 halaman)
pytest -v

# 6. Luncurkan dashboard interaktif KHOR GLOBAL
streamlit run app.py
```

### Menjalankan via Docker (Multi-Stage Non-Root)
```bash
docker build -t khor-global:latest .
docker run -p 8501:8501 khor-global:latest
```

---

## 6. Struktur Repositori

```text
.
├── app.py                         # Entrypoint Streamlit multipage (KHOR GLOBAL, 5-currency selector)
├── analytics_core.py              # Engine ekonometrika (HC3 OLS, Moran's I), Markowitz SLSQP, arbitrase pajak, DSCR
├── data_validation.py             # Kontrak kualitas data 5 kota kanonik & 5 tabel Dubai
├── train_models.py                # Pipeline pelatihan reproducible (Global AVM + Dubai Flagship + metrics.json)
├── main.ipynb                     # Notebook riset 5 kota tereksekusi penuh (end-to-end)
├── data_connectors/
│   └── global_etl.py              # ETL multi-sumber live (data.gov.sg, NYC DOF, UK PPD, ECB FX, Kaggle)
├── app_pages/                     # 10 halaman modular Streamlit (Global 5-City + Dubai Deep-Dive + Governance)
├── utils/
│   └── ui_helpers.py              # Caching, konversi 5 mata uang live, & komponen UI bersama
├── data/                          # Artefak kanonik 5 kota (global_canonical.csv.gz, monthly index, SG yields, fx_rates.json)
├── models/                        # Artefak model .joblib, zone_clusters.csv, dan metrics.json
├── plots/                         # Visualisasi riset resolusi tinggi (global_*.png & dubai deep-dive)
├── tests/                         # Unit tests (analytics_core, data_validation) & headless AppTest (10 halaman)
├── .github/workflows/ci.yml       # Continuous Integration (py_compile + pytest)
├── Dockerfile                     # Multi-stage hardened container (non-root appuser + healthcheck)
└── requirements.txt               # Dependensi Python
```

---

## 7. Disclaimer Analitik & Regulasi

- **Bukan Nasihat Keuangan / Hukum:** Seluruh tarif pajak masuk (seperti Singapore ABSD/BSD, UK SDLT, Dubai 4% DLD, NYC Transfer/Mansion Tax, maupun BPHTB/PPh Final Indonesia) serta ambang batas seperti **UAE Golden Visa (`AED 2.000.000`)** digunakan sebagai **proksi indikatif untuk simulasi skenario**, bukan penentuan kepatuhan hukum, kelayakan visa, atau keputusan kredit resmi.
- **Asosiasi vs. Kausalitas:** Koefisien *Hedonic OLS* dan atribusi fitur lokal mengukur **asosiasi kondisional** pada data observasional dan tidak membuktikan hubungan kausal secara eksperimental.
- **Skenario Portofolio & Proyeksi:** Hasil Markowitz `SLSQP`, *Buy-to-Let Cash Flow*, DSCR *stress test*, dan tren Prophet bergantung pada asumsi *hold period*, *vacancy*, suku bunga, serta kovarians historis yang tidak menjamin kinerja di masa depan.
