# KHOR GLOBAL — Cross-Border Real Estate Intelligence & Machine Learning Platform (2020–2026)

[![Python 3.11](https://img.shields.io/badge/Python-3.11-1D4ED8?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-6--Page_Editorial_UI-0F766E?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![CI](https://img.shields.io/badge/CI-GitHub_Actions-0F172A?logo=githubactions&logoColor=white)](.github/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-475569.svg)](LICENSE)

**KHOR GLOBAL** adalah platform sistem cerdas properti lintas negara berbasis **Python** yang memadukan **Supervised Learning (Multi-City Deal Classification & Quantile Valuation AVM)**, **Unsupervised Learning (Global Micro-Market Clustering)**, **ekonometrika spasial per kota**, serta **Decision Support System (DSS)** finansial di **5 pasar properti dunia**:

> **Dubai (`DXB`)** · **Jakarta / Jabodetabek (`JKT`)** · **Singapore (`SGP`)** · **London (`LON`)** · **New York City (`NYC`)**

Seluruh data dinormalisasi ke USD menggunakan kurs *live* Bank Sentral Eropa (ECB), divalidasi dengan kontrak kualitas data otomatis, dianalisis mendalam melalui **notebook riset 10 chapter** ([main.ipynb](main.ipynb)), dan disajikan lewat **aplikasi web Streamlit 6 halaman** dengan desain *Editorial Light Architectural Blueprint* serta pengujian otomatis (`pytest` + headless `AppTest`).

---

## Ringkasan Cepat (Arsitektur & Hasil Terverifikasi)

| Pilar Sistem | Implementasi & Metrik Terverifikasi (`models/metrics.json`) |
| :--- | :--- |
| **Multi-Source Live ETL** | **62.833 catatan kanonik 5 kota** (3 registri akta pemerintah resmi *live*: `data.gov.sg`, `NYC Open Data DOF`, `UK HM Land Registry` + 2 pasar *listing* terbuka: `Dubai`, `Jabodetabek`) + **93.439 baris relasional Dubai** & **3.553 × 27 fitur mentah Jabodetabek**. |
| **Supervised Classification** | **Global 5-City Deal Classifier** (`Undervalued` / `Fair Value` / `Overpriced`, bebas *leakage*): `HistGradientBoosting` mencapai **Acc `92.68%` · Macro F1 `92.36%` · ROC-AUC `0.988`** (mengungguli `RandomForest 89.24%`, `LogisticRegression 76.22%`, & `StratifiedDummy 40.47%`). Plus Dubai Walk-Forward Classifier (**Acc `90.90%` · AUC `0.972`**). |
| **Unsupervised Clustering** | **Global 5-City Micro-Market Clustering** (**125 distrik lintas 5 kota**, `k = 4` terverifikasi *Elbow & Silhouette sweep `k=2..8`*): `K-Means` (**Silhouette `0.334` · DBI `1.189` · CH `43.4`**) mengungguli `Agglomerative Ward` (`0.309`) & `GMM` (`0.315`). Plus klasterisasi **52 zona Dubai** (`Silhouette 0.346`). |
| **Valuation AVM (`Q10–Q90`)** | **Global 5-City Unified AVM** (`TargetEncoder + HistGBR`): **R² `0.624` · MdAPE `12.9%` · Q10–Q90 Coverage `77.8%`** (vs City-Median Dummy `R² 0.024`), dengan atribusi fitur lokal aditif (*2-path Shapley*). |
| **Deep Research 5 Kota** | **HC3 Hedonic OLS & Global Moran's *I*** terpisah untuk masing-masing kota: `DXB` (`R² 0.871`), `JKT` (`R² 0.880`, tanah vs bangunan), `SGP` (`R² 0.883`, *99-yr lease decay* `-1.22%/thn`), `LON` (`R² 0.488`, *Simpson's Paradox* & premi murni Freehold `+52.5%`), dan `NYC` (`R² 0.469`, stok 200 tahun `1824–2025`). |
| **Quantitative DSS & Engineering** | Arbitrase pajak 5 negara (*Foreign Investor* vs *Local Resident*), Markowitz Efficient Frontier (`SLSQP`), 2D DSCR Stress Matrix, paket modular `core/`, CLI 1 perintah `manage.py`, Docker non-root, dan **20/20 test lulus**. |

---

## 1. Sumber Data Kredibel & Keterbatasan Struktural

Seluruh catatan distandardisasi ke USD memakai snapshot kurs ECB (`2026-11-26`: `AED=3.6725`, `SGD=1.2905`, `GBP=0.76314`, `IDR=18,394` di [data/fx_rates.json](data/fx_rates.json)). Rincian skema lengkap tersedia di [docs/DATA_DICTIONARY.md](docs/DATA_DICTIONARY.md).

| Hub | Kode | Baris | Distrik | Median (USD) | Median USD/sqft | Kategori Provenance | Sumber Resmi |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| **New York City** | `NYC` | 14.306 | 5 | `$988,000` | `$540` | **Official Government Deed (Live API)** | NYC Open Data — DOF Rolling Sales (`usep-8jbt`) |
| **Dubai** | `DXB` | 15.000 *(+93.4k)* | 52 | `$737,000` | `$392` | **Open Market Listings & Panels** | Kaggle: `sergionefedov/dubai-real-estate-sales-and-rentals-20202026` |
| **London** | `LON` | 15.000 | 33 | `$655,188` | *N/A* | **Official Government Deed (Registry CSV)** | UK HM Land Registry — Price Paid Data (Greater London) |
| **Singapore** | `SGP` | 15.000 | 26 | `$494,382` | `$466` | **Official Government Deed (Live API)** | Singapore `data.gov.sg` — HDB Resale & 25-Town Rental APIs |
| **Jakarta (Jabodetabek)** | `JKT` | 3.527 *(3.553 raw)* | 9 | `$81,548` | `$72` | **Open Market Asking Listings** | Kaggle: `nafisbarizki/daftar-harga-rumah-jabodetabek` (Rumah123) |

> **Transparansi Skema:** UK HM Land Registry (`LON`) tidak menyediakan luas lantai (`area_sqft = NaN`) sehingga ditangani secara native oleh `HistGradientBoosting`; NYC DOF (`NYC`) tidak mencatat jumlah kamar tidur (`bedrooms = NaN`); dataset Jakarta (`JKT`) bersifat *cross-sectional* (`date = NaT`) sehingga dikecualikan dari kovarians deret waktu bulanan Markowitz.

---

## 2. Temuan Kunci EDA Gabungan & Riset Mendalam Per 5 Kota

Seluruh angka di bawah diverifikasi dari eksekusi 10 chapter di [main.ipynb](main.ipynb) (`15/15` sel kode, `0` error):

### A. Riset Mendalam Ekonometrika & Spasial Per Kota (`core/econometrics.py`)

| Kota | Model `HC3` Hedonic OLS | Global Moran's *I* | Temuan Utama Terverifikasi |
| :--- | :--- | :--- | :--- |
| **Dubai (`DXB`)** | `R² = 0.871` (`n = 10.000`, ref `community`) | `I = 0.1584` (`z = 7.01`, `p = 0.001`) | Premi *sea view* & *freehold* tinggi; harga naik searah suku bunga CBUAE (*Spearman* `ρ = +0.869`); sewa *short-term* vs *yearly* tidak berbeda signifikan secara agregat (`p = 0.544`). |
| **Jakarta (`JKT`)** | `R² = 0.880` (`n = 3.503`, ref `Bekasi`) | `I = 0.0847` (`z = 2.99`, `p = 0.013`, 90 kec.) | Elastisitas **luas tanah (`β = 0.596`)** melampaui **luas bangunan (`β = 0.545`)**; premi lokasi terkontrol tertinggi di Jakarta Pusat (`+145.2%`), Jakarta Utara (`+128.1%`), & Jakarta Selatan (`+90.8%`). |
| **Singapore (`SGP`)** | `R² = 0.883` (`n = 15.000`, ref `Woodlands`) | `I = 0.0792` (`z = 3.48`, `p = 0.007`, 26 towns) | **Kurva *99-Year Lease Decay* terkontrol = `-1.22%` per tahun usia flat** (`p < 1e-300`); median *empirical gross yield* 25 HDB towns **`5.99%`** (`4.10%` Bukit Timah – `7.76%` Jurong West). |
| **London (`LON`)** | `R² = 0.488` (`n = 15.000`, 33 Borough FE) | `I = 0.0862` (`z = 3.98`, `p = 0.004`, 33 boros) | **Audit *Simpson's Paradox***: 99.1% flat adalah *Leasehold* & 97.8% rumah *Freehold*, namun setelah dikontrol tipe bangunan & borough, premi murni *Freehold* tetap **`+52.5%`** (`p = 4.22e-42`). |
| **New York (`NYC`)** | `R² = 0.469` (`n = 14.286`, ref `Staten Isl.`) | 5 Borough FE (`p < 1e-18`) | Premi Manhattan **`+183.7%`** & Brooklyn **`+44.1%`**; properti *Pre-War (`<1940`)* mencatat premi **`+2.7%`** (`p = 0.002`); premi agregat Kondo berbalik `-21.3%` setelah dikontrol borough (*Simpson's Paradox*). |

---

## 3. Skor Machine Learning (Classification, Clustering & Valuation)

Seluruh metrik bersumber dari [models/metrics.json](models/metrics.json) (dihasilkan oleh [train_models.py](train_models.py)):

### A. Supervised Classification — Global 5-City Deal Classifier (`n = 12.565` Holdout)
| Algoritma | Holdout Accuracy | Macro F1 | Macro ROC-AUC | Catatan |
| :--- | :---: | :---: | :---: | :--- |
| **`HistGradientBoostingClassifier` (Primary)** | **`92.68%`** | **`92.36%`** | **`0.988`** | Native NaN handling; responsif penuh terhadap perubahan harga |
| `RandomForestClassifier` | `89.24%` | `88.73%` | `0.976` | Median imputation + ordinal encoding |
| `LogisticRegression` | `76.22%` | `76.12%` | `0.920` | Baseline linear terstandardisasi |
| `StratifiedDummy` (Baseline) | `40.47%` | `32.97%` | `0.497` | Pembanding acak berstrata |

### B. Unsupervised Clustering — Global 5-City Micro-Market Clustering (`125` Distrik, `k = 4`)
| Algoritma (`k = 4`) | Silhouette Score (↑) | Davies-Bouldin Index (↓) | Calinski-Harabasz (↑) |
| :--- | :---: | :---: | :---: |
| **`K-Means` (Primary)** | **`0.334`** | **`1.189`** | **`43.4`** |
| `Gaussian Mixture (GMM)` | `0.315` | `1.360` | `38.0` |
| `Agglomerative (Ward)` | `0.309` | `1.256` | `39.6` |

### C. Global 5-City Unified AVM (`TargetEncoder + HistGBR`, `n = 12.565` Holdout)
| Cakupan | Holdout `n` | `R²` | `MAE (USD)` | `MAPE` | `MdAPE` | `PE20` *(±20%)* | `Q10–Q90 Cov.` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Global 5-City Aggregate** | **12.565** | **0.624** | **`$250,350`** | **22.7%** | **12.9%** | **65.4%** | **77.8%** |
| Dubai (`DXB`) | 3.000 | **0.941** | `$169,289` | 14.5% | 11.7% | 74.3% | 74.2% |
| Singapore (`SGP`) | 3.000 | **0.903** | `$38,944` | 7.0% | 5.6% | 96.1% | 75.5% |
| Jakarta (`JKT`) | 703 | **0.674** | `$57,802` | 27.6% | 17.1% | 54.8% | 79.1% |
| New York City (`NYC`) | 2.862 | **0.431** | `$574,117` | 37.5% | 21.0% | 47.6% | 79.7% |
| London (`LON`) *(tanpa `area_sqft`)* | 3.000 | **0.322** | `$279,301` | 31.4% | 22.6% | 44.7% | 81.9% |

*(Baseline City-Median Dummy: `R² = 0.024`, `MdAPE = 34.8%`. Untuk Dubai macro time-series CV 365 hari, Naive Persistence `MAPE = 3.77%` mengungguli Prophet `MAPE = 6.89%` sehingga proyeksi Prophet disajikan murni sebagai skenario ilustratif.)*

---

## 4. Galeri Visualisasi (Terorganisir di `plots/`)

Seluruh **36 grafik** tersimpan rapi ke dalam `plots/global_eda/`, `plots/cities/{dubai,jakarta,singapore,london,nyc}/`, dan `plots/models/`:

| Combined 5-City EDA (`global_eda/`) | Global 5-City Classification (`models/`) |
| :---: | :---: |
| ![Distributions & ECDF](plots/global_eda/03_distributions_ecdf_outliers.png) | ![Global Classifier Comparison](plots/models/global_classifier_comparison.png) |
| **Global 125-District Clustering (`models/`)** | **Cross-Border Tax Arbitrage (`models/`)** |
| ![Global Clustering PCA](plots/models/global_clustering_pca.png) | ![Cross-Border Tax Arbitrage](plots/models/global_tax_arbitrage.png) |
| **Jakarta: Tanah vs. Bangunan `HC3` OLS (`cities/jakarta/`)** | **Singapore: Harga vs. Official Yield (`cities/singapore/`)** |
| ![Jakarta Hedonic OLS](plots/cities/jakarta/02_land_vs_building_hedonic_ols.png) | ![Singapore Quadrant](plots/cities/singapore/01_price_vs_yield_quadrant.png) |
| **London: Audit *Simpson's Paradox* (`cities/london/`)** | **NYC: Vintage 200 Tahun & Inversi (`cities/nyc/`)** |
| ![London Simpsons Paradox](plots/cities/london/02_simpsons_paradox_freehold.png) | ![NYC Vintage Inversion](plots/cities/nyc/02_200yr_vintage_and_inversion.png) |

---

## 5. Cara Menjalankan Proyek (1 Perintah via `manage.py`)

```bash
# 1. Clone repositori & masuk ke direktori proyek
git clone https://github.com/fathirrizkifadillah/Dubai-Real-Estate-2020---2026-.git
cd Dubai-Real-Estate-2020---2026-

# 2. Setup virtual environment & install dependensi
python -m venv .venv
.venv\Scripts\Activate.ps1       # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# 3. Jalankan dashboard interaktif 6 halaman (Editorial Light UI)
python manage.py app

# Perintah tambahan (ETL, Training, Notebook, Testing)
python manage.py etl             # Refresh API live 5 kota + ECB FX
python manage.py train           # Latih ulang 8 pipeline ML & models/metrics.json
python manage.py notebook        # Eksekusi ulang 10-chapter main.ipynb end-to-end
python manage.py test            # Syntax check + 20 unit & headless AppTest
```

### Menjalankan via Docker
```bash
docker compose up --build
```

---

## 6. Struktur Repositori

```text
.
├── app.py                         # Entrypoint Streamlit 6-halaman (Editorial Light Blueprint, 5 mata uang live)
├── manage.py                      # CLI 1 perintah (app | etl | train | notebook | test | all)
├── main.ipynb                     # Notebook riset 10-chapter tereksekusi penuh (15 sel kode, 0 error)
├── train_models.py                # Pipeline pelatihan reproducible (8 model ML + plots/models + metrics.json)
├── data_validation.py             # Kontrak kualitas data 5 kota kanonik & 5 tabel Dubai
├── analytics_core.py              # Facade kompatibilitas ke paket modular core/
├── core/
│   ├── formatting.py              # Konversi kurs, unit area, & notasi signifikansi
│   ├── econometrics.py            # Moran's I & HC3 Hedonic OLS untuk DXB, JKT, SGP, LON, NYC
│   ├── finance_dss.py             # KPR EMI, Buy-to-Let, 2D DSCR, Markowitz Dubai, Deal Screener, Shapley
│   └── global_dss.py              # Arbitrase pajak 5 negara & Cross-Border Markowitz SLSQP
├── data_connectors/
│   └── global_etl.py              # ETL multi-sumber live (data.gov.sg, NYC DOF, UK PPD, ECB FX, Kaggle)
├── app_pages/                     # 6 halaman modular Streamlit (01_global_overview .. 06_data_governance)
├── utils/ui_helpers.py            # Caching, 5-currency live FX, & tema Plotly Editorial Light
├── data/                          # Artefak kanonik 5 kota & snapshot kurs ECB (fx_rates.json)
├── models/                        # Artefak .joblib terkompresi, klaster CSV, & metrics.json
├── plots/                         # 36 grafik terorganisir (global_eda/ | cities/{5 kota}/ | models/)
├── docs/DATA_DICTIONARY.md        # Kamus data terpadu 5 kota + 5 tabel relasional Dubai
├── tests/                         # 20 unit test & headless AppTest 6 halaman
├── .github/workflows/ci.yml       # Continuous Integration (py_compile + pytest)
├── Dockerfile & docker-compose.yml
└── requirements.txt
```

---

## 7. Disclaimer Analitik & Regulasi

- **Bukan Nasihat Keuangan / Hukum:** Seluruh tarif pajak masuk (Singapore ABSD/BSD, UK SDLT, Dubai 4% DLD, NYC Transfer/Mansion Tax, BPHTB/PPh Final Indonesia) serta ambang batas **UAE Golden Visa (`AED 2.000.000`)** adalah **proksi indikatif untuk simulasi skenario**, bukan penentuan kepatuhan hukum, kelayakan visa, atau keputusan kredit.
- **Asosiasi vs. Kausalitas:** Koefisien *Hedonic OLS* dan atribusi fitur lokal mengukur **asosiasi kondisional** pada data observasional, bukan kausalitas eksperimental.
- **Simulasi & Proyeksi:** Hasil Markowitz `SLSQP`, DSCR *stress test*, dan tren Prophet bergantung pada asumsi *hold period*, suku bunga, serta kovarians historis yang tidak menjamin kinerja masa depan.
