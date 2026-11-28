"""
Reproducible Training, Evaluation & Artifact Pipeline for KHOR GLOBAL (DXB · SGP · LON · NYC · JKT).
Trains and evaluates:
  1. Dubai Secondary Resale AVM (HistGBR + Q10/Q90 Quantile Intervals + Baselines)
  2. Dubai Off-Plan Estimator (Compressed Random Forest + Ridge Baseline)
  3. Dubai Leakage-Free Deal Screener (HistGBR + TimeSeriesSplit CV + Diagnostic Plots)
  4. Dubai 52-Zone K-Means Clustering (k=4 + PCA)
  5. Dubai Macro Meta Prophet Rolling-Origin CV vs Naive Persistence
  6. Global 5-City Unified AVM (TargetEncoder + HistGBR + Q10/Q90 + Per-City Metrics)
  7. Global 5-City Deal Classifier (HistGB vs Random Forest vs Logistic Regression vs Dummy + Per-City F1)
  8. Global 5-City Micro-Market Clustering (Elbow/Silhouette k=2..8 + K-Means vs Agglomerative vs GMM)

Exports all model artifacts to models/, diagnostic plots to plots/models/, and
single-source-of-truth metrics ledger to models/metrics.json.
"""

from __future__ import annotations
import json
import os
import warnings
from datetime import datetime, timezone

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    calinski_harabasz_score,
    classification_report,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import TimeSeriesSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, TargetEncoder, label_binarize

import analytics_core as core
import data_validation as dv

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
MODELS_DIR = "models"
PLOTS_MODELS_DIR = os.path.join("plots", "models")

# Crisp Editorial Light Blueprint visual theme for all saved model diagnostics
LIGHT_THEME = {
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "axes.edgecolor": "#CBD5E1",
    "axes.labelcolor": "#0F172A",
    "text.color": "#0F172A",
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.alpha": 0.85,
    "font.family": "DejaVu Sans",
}
CITY_COLORS = {
    "DXB": "#B45309",
    "SGP": "#0F766E",
    "LON": "#1D4ED8",
    "NYC": "#6D28D9",
    "JKT": "#C2410C",
}


def load_raw_datasets() -> dict[str, pd.DataFrame]:
    """Load all 5 Dubai deep-dive CSV tables from local kagglehub cache (downloading if absent)."""
    cache_dir = os.path.expanduser(
        r"~/.cache/kagglehub/datasets/sergionefedov/dubai-real-estate-sales-and-rentals-20202026/versions/2"
    )
    if os.path.exists(cache_dir):
        path = cache_dir
    else:
        import kagglehub
        path = kagglehub.dataset_download("sergionefedov/dubai-real-estate-sales-and-rentals-20202026")

    datasets = {
        "area_prices_monthly": pd.read_csv(os.path.join(path, "area_prices_monthly.csv")),
        "metro_stations": pd.read_csv(os.path.join(path, "metro_stations.csv")),
        "off_plan": pd.read_csv(os.path.join(path, "off_plan.csv")),
        "rentals": pd.read_csv(os.path.join(path, "rentals.csv")),
        "secondary_sales": pd.read_csv(os.path.join(path, "secondary_sales.csv")),
    }
    datasets["area_prices_monthly"]["date"] = pd.to_datetime(datasets["area_prices_monthly"]["year_month"], errors="coerce")
    for tbl in ["off_plan", "rentals", "secondary_sales"]:
        datasets[tbl]["date_listed"] = pd.to_datetime(datasets[tbl]["date_listed"], errors="coerce")
    return datasets


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Standardized real estate AVM metrics: MAE, MAPE, MdAPE, PE10, PE20, R², Error Band."""
    abs_err = np.abs(y_true - y_pred)
    pct_err = abs_err / np.maximum(y_true, 1.0)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mape": float(mean_absolute_percentage_error(y_true, y_pred)),
        "mdape": float(np.median(pct_err)),
        "pe10": float(np.mean(pct_err <= 0.10)),
        "pe20": float(np.mean(pct_err <= 0.20)),
        "error_band": float(np.percentile(abs_err, 68)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def build_reference_row(df_train: pd.DataFrame, num_cols: list[str], cat_cols: list[str]) -> pd.DataFrame:
    """Create median/mode reference property row from training data for local attribution baselines."""
    ref: dict[str, object] = {}
    for c in num_cols:
        med = df_train[c].median()
        ref[c] = float(med) if pd.notna(med) else np.nan
    for c in cat_cols:
        mode_vals = df_train[c].dropna().mode()
        ref[c] = mode_vals.iloc[0] if len(mode_vals) > 0 else df_train[c].iloc[0]
    return pd.DataFrame([ref])


def train_secondary_avm(df_sec: pd.DataFrame) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """[1/8] Train Dubai Secondary Resale AVM (point + Q10/Q90 quantile intervals) and baselines."""
    print("[1/8] Training Dubai Secondary Resale AVM + Quantile Intervals...")
    num_cols = ["area_sqft", "bedrooms", "to_burj_khalifa_km", "metro_distance_min"]
    cat_cols = ["property_category", "zone", "condition", "furnishing", "view", "is_freehold"]
    features = num_cols + cat_cols

    df = df_sec.dropna(subset=features + ["price_usd", "date_listed"]).copy()
    df = df[(df["price_usd"] >= 50_000) & (df["area_sqft"] >= 200)].sort_values("date_listed").reset_index(drop=True)

    split_idx = int(len(df) * 0.80)
    train_df, test_df = df.iloc[:split_idx].copy(), df.iloc[split_idx:].copy()
    cutoff_str = str(test_df["date_listed"].min())
    X_train, y_train_log = train_df[features], np.log1p(train_df["price_usd"].values)
    X_test, y_test_usd = test_df[features], test_df["price_usd"].values

    def _make_pre():
        return ColumnTransformer([
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ])

    dummy = DummyRegressor(strategy="median").fit(X_train, y_train_log)
    dummy_metrics = regression_metrics(y_test_usd, np.expm1(dummy.predict(X_test)))

    ridge_pipe = Pipeline([("pre", _make_pre()), ("model", Ridge(alpha=10.0))]).fit(X_train, y_train_log)
    ridge_metrics = regression_metrics(y_test_usd, np.expm1(ridge_pipe.predict(X_test)))

    hgb_pipe = Pipeline([
        ("pre", _make_pre()),
        ("model", HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06, max_leaf_nodes=45, random_state=RANDOM_STATE)),
    ]).fit(X_train, y_train_log)
    hgb_metrics = regression_metrics(y_test_usd, np.expm1(hgb_pipe.predict(X_test)))

    q10_pipe = Pipeline([
        ("pre", _make_pre()),
        ("model", HistGradientBoostingRegressor(loss="quantile", quantile=0.10, max_iter=200, learning_rate=0.06, random_state=RANDOM_STATE)),
    ]).fit(X_train, y_train_log)
    q90_pipe = Pipeline([
        ("pre", _make_pre()),
        ("model", HistGradientBoostingRegressor(loss="quantile", quantile=0.90, max_iter=200, learning_rate=0.06, random_state=RANDOM_STATE)),
    ]).fit(X_train, y_train_log)

    q10_u, q90_u = np.expm1(q10_pipe.predict(X_test)), np.expm1(q90_pipe.predict(X_test))
    empirical_coverage = float(np.mean((y_test_usd >= q10_u) & (y_test_usd <= q90_u)))

    artifact = {
        "pipeline": hgb_pipe, "q10_pipeline": q10_pipe, "q90_pipeline": q90_pipe,
        "reference_row": build_reference_row(train_df, num_cols, cat_cols),
        "features": features, "cutoff": cutoff_str,
        "train_rows": int(len(train_df)), "test_rows": int(len(test_df)),
        "q10_q90_coverage": empirical_coverage, **hgb_metrics,
        "baselines": {"dummy_median": dummy_metrics, "ridge_linear": ridge_metrics},
    }
    joblib.dump(artifact, os.path.join(MODELS_DIR, "secondary_valuation_model.joblib"), compress=5)
    print(f"    Secondary HGB -> R²={hgb_metrics['r2']:.3f} | MAPE={hgb_metrics['mape']:.1%} | MAE=${hgb_metrics['mae']:,.0f} | Cov={empirical_coverage:.1%}")
    return artifact, train_df, test_df


def train_offplan_avm(df_off: pd.DataFrame) -> dict:
    """[2/8] Train Compact Dubai Off-Plan Estimator (depth-pruned RF + Ridge baseline)."""
    print("[2/8] Training Compact Dubai Off-Plan Launch Estimator...")
    num_cols = ["area_sqft", "bedrooms", "launch_year", "handover_year", "metro_distance_min", "to_burj_khalifa_km"]
    cat_cols = ["property_category", "zone", "developer_tier", "view", "payment_plan"]
    features = num_cols + cat_cols

    df = df_off.dropna(subset=features + ["price_usd", "date_listed"]).copy()
    df = df[(df["price_usd"] >= 50_000) & (df["area_sqft"] >= 200)].sort_values("date_listed").reset_index(drop=True)

    split_idx = int(len(df) * 0.80)
    train_df, test_df = df.iloc[:split_idx].copy(), df.iloc[split_idx:].copy()
    X_train, y_train_log = train_df[features], np.log1p(train_df["price_usd"].values)
    X_test, y_test_usd = test_df[features], test_df["price_usd"].values

    def _make_pre():
        return ColumnTransformer([
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ])

    ridge_pipe = Pipeline([("pre", _make_pre()), ("model", Ridge(alpha=10.0))]).fit(X_train, y_train_log)
    ridge_metrics = regression_metrics(y_test_usd, np.expm1(ridge_pipe.predict(X_test)))

    rf_pipe = Pipeline([
        ("pre", _make_pre()),
        ("model", RandomForestRegressor(
            n_estimators=120, max_depth=16, min_samples_leaf=4, n_jobs=-1, random_state=RANDOM_STATE
        )),
    ]).fit(X_train, y_train_log)
    rf_metrics = regression_metrics(y_test_usd, np.expm1(rf_pipe.predict(X_test)))

    artifact = {
        "pipeline": rf_pipe, "reference_row": build_reference_row(train_df, num_cols, cat_cols),
        "features": features, "cutoff": str(test_df["date_listed"].min()),
        "train_rows": int(len(train_df)), "test_rows": int(len(test_df)),
        **rf_metrics, "baselines": {"ridge_linear": ridge_metrics},
    }
    out_path = os.path.join(MODELS_DIR, "offplan_valuation_package.joblib")
    joblib.dump(artifact, out_path, compress=6)
    size_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"    Off-Plan RF (compact {size_mb:.2f} MB) -> R²={rf_metrics['r2']:.3f} | MAPE={rf_metrics['mape']:.1%} | MAE=${rf_metrics['mae']:,.0f}")
    return artifact


def train_dubai_deal_classifier(sec_artifact: dict, train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    """[3/8] Train Dubai Leakage-Free Deal Screener + Editorial Light Diagnostic Plots in plots/models/."""
    print("[3/8] Training Dubai Leakage-Free Deal Screener + Diagnostic Plots...")
    corridor_pct = 15.0
    avm_features = sec_artifact["features"]
    avm_pipe = sec_artifact["pipeline"]

    def _assign_label(actual_usd: np.ndarray, fair_usd: np.ndarray) -> np.ndarray:
        gap = (actual_usd - fair_usd) / np.maximum(fair_usd, 1.0) * 100.0
        return np.where(gap <= -corridor_pct, "Undervalued", np.where(gap >= corridor_pct, "Overpriced", "Fair Value"))

    zone_psf_map = train_df.groupby("zone")["price_per_sqft_usd"].median().to_dict()
    global_psf = float(train_df["price_per_sqft_usd"].median())

    def _build_clf_df(df_in: pd.DataFrame, z_map: dict, g_psf: float) -> pd.DataFrame:
        out = df_in[avm_features].copy()
        out["asking_price_psf"] = df_in["price_usd"].values / np.maximum(df_in["area_sqft"].values, 1.0)
        hist_z_psf = df_in["zone"].map(z_map).fillna(g_psf).values
        out["psf_vs_hist_zone_median"] = out["asking_price_psf"].values / np.maximum(hist_z_psf, 1.0)
        return out

    num_clf = ["area_sqft", "bedrooms", "to_burj_khalifa_km", "metro_distance_min", "asking_price_psf", "psf_vs_hist_zone_median"]
    cat_clf = ["property_category", "zone", "condition", "furnishing", "view", "is_freehold"]
    clf_features = num_clf + cat_clf

    def _make_clf_pipe():
        pre = ColumnTransformer([
            ("num", StandardScaler(), num_clf),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_clf),
        ])
        return Pipeline([
            ("preprocessor", pre),
            ("classifier", HistGradientBoostingClassifier(class_weight="balanced", learning_rate=0.07, max_iter=250, random_state=RANDOM_STATE)),
        ])

    tscv = TimeSeriesSplit(n_splits=3)
    cv_records = []
    for fold_idx, (tr_idx, va_idx) in enumerate(tscv.split(train_df), start=1):
        tr_sub, va_sub = train_df.iloc[tr_idx], train_df.iloc[va_idx]
        fold_z_map = tr_sub.groupby("zone")["price_per_sqft_usd"].median().to_dict()
        fold_g_psf = float(tr_sub["price_per_sqft_usd"].median())

        avm_pre = ColumnTransformer([
            ("num", StandardScaler(), ["area_sqft", "bedrooms", "to_burj_khalifa_km", "metro_distance_min"]),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_clf),
        ])
        fold_avm = Pipeline([
            ("pre", avm_pre),
            ("model", HistGradientBoostingRegressor(max_iter=200, learning_rate=0.06, random_state=RANDOM_STATE)),
        ]).fit(tr_sub[avm_features], np.log1p(tr_sub["price_usd"].values))

        y_tr_f = _assign_label(tr_sub["price_usd"].values, np.expm1(fold_avm.predict(tr_sub[avm_features])))
        y_va_f = _assign_label(va_sub["price_usd"].values, np.expm1(fold_avm.predict(va_sub[avm_features])))
        fold_clf = _make_clf_pipe().fit(_build_clf_df(tr_sub, fold_z_map, fold_g_psf)[clf_features], y_tr_f)
        preds_va = fold_clf.predict(_build_clf_df(va_sub, fold_z_map, fold_g_psf)[clf_features])
        cv_records.append({
            "Fold": f"Fold {fold_idx}", "Train_Size": int(len(tr_sub)), "Test_Size": int(len(va_sub)),
            "Accuracy": float(accuracy_score(y_va_f, preds_va)),
            "Macro_F1": float(f1_score(y_va_f, preds_va, average="macro")),
        })

    y_train_final = _assign_label(train_df["price_usd"].values, np.expm1(avm_pipe.predict(train_df[avm_features])))
    y_test_final = _assign_label(test_df["price_usd"].values, np.expm1(avm_pipe.predict(test_df[avm_features])))
    X_train_final = _build_clf_df(train_df, zone_psf_map, global_psf)[clf_features]
    X_test_final = _build_clf_df(test_df, zone_psf_map, global_psf)[clf_features]

    clf_pipe = _make_clf_pipe().fit(X_train_final, y_train_final)
    y_pred = clf_pipe.predict(X_test_final)
    y_proba = clf_pipe.predict_proba(X_test_final)
    classes = list(clf_pipe.classes_)

    acc = float(accuracy_score(y_test_final, y_pred))
    macro_f1 = float(f1_score(y_test_final, y_pred, average="macro"))
    y_test_bin = label_binarize(y_test_final, classes=classes)
    macro_auc = float(roc_auc_score(y_test_bin, y_proba, average="macro", multi_class="ovr"))

    dummy_pred = DummyClassifier(strategy="stratified", random_state=RANDOM_STATE).fit(X_train_final, y_train_final).predict(X_test_final)
    dummy_acc = float(accuracy_score(y_test_final, dummy_pred))
    dummy_f1 = float(f1_score(y_test_final, dummy_pred, average="macro"))

    artifact = {
        "pipeline": clf_pipe, "accuracy": acc, "macro_f1": macro_f1, "macro_roc_auc": macro_auc,
        "dummy_accuracy": dummy_acc, "dummy_macro_f1": dummy_f1, "classes": classes,
        "features": clf_features, "num_features": num_clf, "cat_features": cat_clf,
        "corridor_pct": corridor_pct,
        "zone_median_psf_map": {str(k): float(v) for k, v in zone_psf_map.items()},
        "global_median_psf": global_psf, "test_rows": int(len(test_df)),
        "cv_performance": cv_records,
        "classification_report_str": classification_report(y_test_final, y_pred, digits=4),
    }
    joblib.dump(artifact, os.path.join(MODELS_DIR, "investment_deal_classifier.joblib"), compress=5)
    print(f"    Dubai Deal Screener -> Acc={acc:.2%} | Macro F1={macro_f1:.2%} | ROC-AUC={macro_auc:.4f}")

    # Save crisp editorial-light plots into plots/models/
    plt.rcParams.update(LIGHT_THEME)

    fig, ax = plt.subplots(figsize=(6.2, 5.0), dpi=180)
    ConfusionMatrixDisplay(confusion_matrix(y_test_final, y_pred, labels=classes), display_labels=classes).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Dubai Deal Classifier — Chronological Holdout Confusion Matrix", fontsize=10.5, fontweight="bold", pad=10)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_MODELS_DIR, "dubai_classifier_confusion_matrix.png"), dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 5.0), dpi=180)
    c_map = {"Fair Value": "#1D4ED8", "Overpriced": "#B91C1C", "Undervalued": "#0F766E"}
    for i, cls in enumerate(classes):
        fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_proba[:, i])
        ax.plot(fpr, tpr, color=c_map.get(cls, "#334155"), lw=2.2, label=f"{cls} (AUC = {roc_auc_score(y_test_bin[:, i], y_proba[:, i]):.3f})")
    ax.plot([0, 1], [0, 1], "--", color="#94A3B8", lw=1.1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Dubai Deal Classifier — One-vs-Rest ROC Curves", fontsize=10.5, fontweight="bold", pad=10)
    ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    ax.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_MODELS_DIR, "dubai_classifier_roc_curves.png"), dpi=180)
    plt.close(fig)

    cv_df = pd.DataFrame(cv_records)
    fig, ax = plt.subplots(figsize=(6.2, 4.4), dpi=180)
    x_pos = np.arange(len(cv_df) + 1)
    ax.plot(x_pos, list(cv_df["Accuracy"] * 100) + [acc * 100], marker="o", color="#1D4ED8", lw=2.2, label="Accuracy (%)")
    ax.plot(x_pos, list(cv_df["Macro_F1"] * 100) + [macro_f1 * 100], marker="s", color="#0F766E", lw=2.2, label="Macro F1 (%)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(list(cv_df["Fold"]) + ["Final Holdout"])
    ax.set_ylabel("Score (%)")
    ax.set_title("Dubai Deal Classifier — TimeSeriesSplit Walk-Forward CV", fontsize=10.5, fontweight="bold", pad=10)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    ax.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_MODELS_DIR, "dubai_classifier_time_series_cv.png"), dpi=180)
    plt.close(fig)

    perm = permutation_importance(clf_pipe, X_test_final.iloc[:min(2000, len(X_test_final))], y_test_final[:min(2000, len(X_test_final))], n_repeats=5, random_state=RANDOM_STATE, n_jobs=-1)
    imp_df = pd.DataFrame({"feature": clf_features, "importance": perm.importances_mean}).sort_values("importance", ascending=True)
    fig, ax = plt.subplots(figsize=(6.2, 4.6), dpi=180)
    ax.barh(imp_df["feature"], imp_df["importance"], color="#1D4ED8", alpha=0.88)
    ax.set_xlabel("Mean Accuracy Decrease")
    ax.set_title("Dubai Deal Classifier — Permutation Feature Importance", fontsize=10.5, fontweight="bold", pad=10)
    ax.grid(axis="x")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_MODELS_DIR, "dubai_classifier_feature_importance.png"), dpi=180)
    plt.close(fig)

    return artifact


def train_dubai_zone_clusters(df_sec: pd.DataFrame, df_area: pd.DataFrame) -> dict:
    """[4/8] Cluster Dubai 52 zones via K-Means (k=4) + PCA(2) and export models/zone_clusters.csv."""
    print("[4/8] Computing Dubai 52-Zone K-Means (k=4) + PCA Clusters...")
    recent_area = df_area[df_area["date"] >= "2024-01-01"].copy()
    recent_area["gross_yield_pct"] = (recent_area["rental_price_per_sqft_annual_usd"] / recent_area["secondary_price_per_sqft_usd"]) * 100.0

    sec_agg = df_sec.groupby("zone").agg(
        median_price_sqft=("price_per_sqft_usd", "median"),
        freehold_share=("is_freehold", "mean"),
        annual_volume=("id", "count"),
        median_burj_km=("to_burj_khalifa_km", "median"),
    ).reset_index()
    sec_agg["annual_volume"] = sec_agg["annual_volume"] / 6.3
    area_agg = recent_area.groupby("zone").agg(gross_yield_pct=("gross_yield_pct", "mean")).reset_index()
    z_df = pd.merge(sec_agg, area_agg, on="zone", how="inner").dropna()

    feat_cols = ["median_price_sqft", "gross_yield_pct", "annual_volume", "freehold_share", "median_burj_km"]
    X_scaled = StandardScaler().fit_transform(z_df[feat_cols].values)
    km = KMeans(n_clusters=4, random_state=RANDOM_STATE, n_init=20)
    labels = km.fit_predict(X_scaled)
    sil = float(silhouette_score(X_scaled, labels))
    dbi = float(davies_bouldin_score(X_scaled, labels))
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    pcs = pca.fit_transform(X_scaled)

    z_df["cluster_id"], z_df["pca1"], z_df["pca2"] = labels, pcs[:, 0], pcs[:, 1]
    summary = z_df.groupby("cluster_id").agg(p=("median_price_sqft", "mean"), y=("gross_yield_pct", "mean"), f=("freehold_share", "mean"))
    sorted_by_price = summary.sort_values("p", ascending=False).index.tolist()
    label_map = {sorted_by_price[0]: "Tier 1: Prime Luxury Core"}
    rem = sorted_by_price[1:]
    best_y = summary.loc[rem].sort_values("y", ascending=False).index[0]
    label_map[best_y] = "Tier 2: High-Yield Cash-Flow Corridor"
    rem2 = [c for c in rem if c != best_y]
    low_f = summary.loc[rem2].sort_values("f", ascending=True).index[0]
    label_map[low_f] = "Tier 4: Traditional / Non-Freehold Districts"
    for c in rem2:
        label_map.setdefault(c, "Tier 3: Balanced Mid-Market Growth")

    z_df["cluster_label"] = z_df["cluster_id"].map(label_map)
    z_df.to_csv(os.path.join(MODELS_DIR, "zone_clusters.csv"), index=False)
    print(f"    Dubai K-Means (k=4) on {len(z_df)} zones -> Silhouette={sil:.3f} | DBI={dbi:.3f}")
    return {"n_zones": int(len(z_df)), "k": 4, "silhouette_score": sil, "davies_bouldin_index": dbi, "pca_explained_variance": [float(v) for v in pca.explained_variance_ratio_]}


def evaluate_prophet_cv(df_area: pd.DataFrame) -> dict:
    """[5/8] Rolling-origin Prophet CV vs Naive Persistence baseline."""
    print("[5/8] Evaluating Meta Prophet Rolling-Origin CV vs Naive Persistence...")
    from prophet import Prophet
    from prophet.diagnostics import cross_validation, performance_metrics

    monthly = (
        df_area.groupby("date")["secondary_price_per_sqft_usd"].median().reset_index()
        .sort_values("date").rename(columns={"date": "ds", "secondary_price_per_sqft_usd": "y"})
    )
    m = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False, changepoint_prior_scale=0.05)
    m.fit(monthly)
    df_cv = cross_validation(m, initial="1095 days", period="180 days", horizon="365 days")
    df_p = performance_metrics(df_cv)

    hist_base = monthly.rename(columns={"ds": "history_date", "y": "naive_yhat"}).sort_values("history_date")
    base_eval = pd.merge_asof(df_cv[["ds", "cutoff", "y"]].sort_values("cutoff"), hist_base, left_on="cutoff", right_on="history_date", direction="backward").dropna(subset=["naive_yhat"])

    prophet_rmse, prophet_mape = float(df_p["rmse"].mean()), float(df_p["mape"].mean())
    naive_rmse = float(np.sqrt(np.mean((base_eval["y"] - base_eval["naive_yhat"]) ** 2)))
    naive_mape = float(np.mean(np.abs((base_eval["y"] - base_eval["naive_yhat"]) / base_eval["y"])))
    print(f"    Prophet CV -> MAPE={prophet_mape:.2%} vs Naive={naive_mape:.2%}")
    return {
        "prophet_rmse_usd_sqft": prophet_rmse, "prophet_mape": prophet_mape,
        "naive_persistence_rmse_usd_sqft": naive_rmse, "naive_persistence_mape": naive_mape,
        "prophet_beats_naive_mape": bool(prophet_mape < naive_mape),
        "cv_config": {"initial": "1095 days", "period": "180 days", "horizon": "365 days"},
    }


def train_global_5city_avm() -> tuple[dict, pd.DataFrame, pd.DataFrame, dict]:
    """
    [6/8] Train upgraded Global 5-City Unified AVM with native leakage-free 5-fold TargetEncoder
    + OrdinalEncoder + HistGradientBoostingRegressor + Q10/Q90 quantile intervals.
    """
    canon_path = os.path.join("data", "global_canonical.csv.gz")
    if not os.path.exists(canon_path):
        from data_connectors.global_etl import run_global_etl
        run_global_etl()

    print("[6/8] Training Upgraded Global 5-City Unified AVM (TargetEncoder + HistGBR)...")
    gdf = pd.read_csv(canon_path)
    num_cols = ["area_sqft", "bedrooms", "year_built", "lat", "lon"]
    cat_cols = ["city_code", "district", "property_type", "tenure"]
    features = num_cols + cat_cols

    gdf = gdf.dropna(subset=["price_usd", "city_code", "district"]).copy()
    gdf = gdf[gdf["price_usd"] >= 10_000].reset_index(drop=True)

    train_parts, test_parts = [], []
    for _, grp in gdf.groupby("city_code"):
        if grp["date"].notna().mean() > 0.8:
            g_sorted = grp.sort_values("date").reset_index(drop=True)
            cut = int(len(g_sorted) * 0.80)
            train_parts.append(g_sorted.iloc[:cut])
            test_parts.append(g_sorted.iloc[cut:])
        else:
            tr, te = train_test_split(grp, test_size=0.20, random_state=RANDOM_STATE)
            train_parts.append(tr)
            test_parts.append(te)

    train_df = pd.concat(train_parts, ignore_index=True)
    test_df = pd.concat(test_parts, ignore_index=True)
    X_train, y_train_log = train_df[features], np.log1p(train_df["price_usd"].values)
    X_test, y_test_usd = test_df[features], test_df["price_usd"].values

    def _make_global_pre():
        return ColumnTransformer([
            ("num", "passthrough", num_cols),
            ("te", TargetEncoder(target_type="continuous", smooth="auto", cv=5, random_state=RANDOM_STATE), ["district", "city_code", "property_type", "tenure"]),
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat_cols),
        ])

    # Ordinal categorical columns start after 5 num + 4 target-encoded cols = index 9..12
    cat_indices = list(range(len(num_cols) + len(cat_cols), len(num_cols) + 2 * len(cat_cols)))

    city_medians = train_df.groupby("city_code")["price_usd"].median().to_dict()
    dummy_metrics = regression_metrics(y_test_usd, test_df["city_code"].map(city_medians).values)

    hgb_pipe = Pipeline([
        ("pre", _make_global_pre()),
        ("model", HistGradientBoostingRegressor(
            categorical_features=cat_indices,
            max_iter=420, learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=20,
            random_state=RANDOM_STATE,
        )),
    ]).fit(X_train, y_train_log)
    pred_usd = np.expm1(hgb_pipe.predict(X_test))
    global_metrics = regression_metrics(y_test_usd, pred_usd)

    q10_pipe = Pipeline([
        ("pre", _make_global_pre()),
        ("model", HistGradientBoostingRegressor(
            loss="quantile", quantile=0.10, categorical_features=cat_indices,
            max_iter=240, learning_rate=0.055, max_leaf_nodes=45, random_state=RANDOM_STATE,
        )),
    ]).fit(X_train, y_train_log)
    q90_pipe = Pipeline([
        ("pre", _make_global_pre()),
        ("model", HistGradientBoostingRegressor(
            loss="quantile", quantile=0.90, categorical_features=cat_indices,
            max_iter=240, learning_rate=0.055, max_leaf_nodes=45, random_state=RANDOM_STATE,
        )),
    ]).fit(X_train, y_train_log)

    q10_u, q90_u = np.expm1(q10_pipe.predict(X_test)), np.expm1(q90_pipe.predict(X_test))
    cov_global = float(np.mean((y_test_usd >= q10_u) & (y_test_usd <= q90_u)))

    per_city_metrics, city_ref_rows = {}, {}
    test_eval = test_df[["city_code", "city"]].copy()
    test_eval["y_true"], test_eval["y_pred"] = y_test_usd, pred_usd
    test_eval["in_band"] = (y_test_usd >= q10_u) & (y_test_usd <= q90_u)

    for code, grp in test_eval.groupby("city_code"):
        cm = regression_metrics(grp["y_true"].values, grp["y_pred"].values)
        cm["q10_q90_coverage"] = float(grp["in_band"].mean())
        cm["test_rows"] = int(len(grp))
        cm["city"] = str(grp["city"].iloc[0])
        per_city_metrics[str(code)] = cm
        city_ref_rows[str(code)] = build_reference_row(train_df[train_df["city_code"] == code], num_cols, cat_cols)
        print(f"    [{code}] {cm['city']:22s} -> R²={cm['r2']:.3f} | MAPE={cm['mape']:.1%} | MdAPE={cm['mdape']:.1%} | PE20={cm['pe20']:.1%}")

    artifact = {
        "pipeline": hgb_pipe, "q10_pipeline": q10_pipe, "q90_pipeline": q90_pipe,
        "features": features, "num_features": num_cols, "cat_features": cat_cols,
        "city_reference_rows": city_ref_rows,
        "train_rows": int(len(train_df)), "test_rows": int(len(test_df)),
        "q10_q90_coverage": cov_global, **global_metrics,
        "dummy_city_median_baseline": dummy_metrics, "per_city": per_city_metrics,
    }
    joblib.dump(artifact, os.path.join(MODELS_DIR, "global_valuation_model.joblib"), compress=5)
    print(f"    Global 5-City AVM -> R²={global_metrics['r2']:.3f} | MAPE={global_metrics['mape']:.1%} | MdAPE={global_metrics['mdape']:.1%} | Cov={cov_global:.1%}")

    # Plot Global AVM per-city benchmarks
    plt.rcParams.update(LIGHT_THEME)
    pc_df = pd.DataFrame([{"Code": k, "R2": v["r2"], "MdAPE": v["mdape"] * 100.0} for k, v in per_city_metrics.items()]).sort_values("R2", ascending=False)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6), dpi=180)
    b1 = axes[0].bar(pc_df["Code"], pc_df["R2"], color=[CITY_COLORS[c] for c in pc_df["Code"]], width=0.52)
    axes[0].axhline(dummy_metrics["r2"], color="#B91C1C", linestyle="--", lw=1.4, label=f"City-Median Dummy R² ({dummy_metrics['r2']:.3f})")
    axes[0].set_ylim(0, 1.08)
    axes[0].set_title("Global 5-City AVM — Holdout R² by Hub", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Out-of-Sample R²")
    axes[0].legend(frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    axes[0].grid(axis="y")
    for bar, v in zip(b1, pc_df["R2"]):
        axes[0].text(bar.get_x() + bar.get_width() / 2, v + 0.025, f"{v:.3f}", ha="center", fontsize=9, fontweight="bold")

    b2 = axes[1].bar(pc_df["Code"], pc_df["MdAPE"], color=[CITY_COLORS[c] for c in pc_df["Code"]], width=0.52)
    axes[1].axhline(dummy_metrics["mdape"] * 100, color="#B91C1C", linestyle="--", lw=1.4, label=f"Dummy MdAPE ({dummy_metrics['mdape']*100:.1f}%)")
    axes[1].set_ylim(0, max(pc_df["MdAPE"].max(), dummy_metrics["mdape"] * 100) * 1.18)
    axes[1].set_title("Global 5-City AVM — Median Abs. % Error (MdAPE)", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("MdAPE (%) — Lower is Better")
    axes[1].legend(frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    axes[1].grid(axis="y")
    for bar, v in zip(b2, pc_df["MdAPE"]):
        axes[1].text(bar.get_x() + bar.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", fontsize=9, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_MODELS_DIR, "global_avm_benchmarks.png"), dpi=180, bbox_inches="tight")
    plt.close(fig)

    metrics_out = {
        "train_rows": artifact["train_rows"], "test_rows": artifact["test_rows"],
        "q10_q90_coverage": cov_global, **global_metrics,
        "dummy_city_median_baseline": dummy_metrics, "per_city": per_city_metrics,
    }
    return metrics_out, train_df, test_df, artifact


def train_global_deal_classifier(global_avm_art: dict, train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    """
    [7/8] Train Global 5-City Deal Classifier (Undervalued / Fair Value / Overpriced) comparing
    HistGradientBoostingClassifier, RandomForestClassifier, LogisticRegression, and Stratified Dummy.
    Strictly leakage-free: uses training-only smoothed district price priors and observable listing attributes.
    """
    print("[7/8] Training Global 5-City Deal Classifier (3-Model Benchmark + Per-City F1)...")
    corridor_pct = 15.0
    avm_features = global_avm_art["features"]
    avm_pipe = global_avm_art["pipeline"]

    def _assign_label(actual_usd: np.ndarray, fair_usd: np.ndarray) -> np.ndarray:
        gap = (actual_usd - fair_usd) / np.maximum(fair_usd, 1.0) * 100.0
        return np.where(gap <= -corridor_pct, "Undervalued", np.where(gap >= corridor_pct, "Overpriced", "Fair Value"))

    # Training-only reference medians (ZERO test leakage)
    city_med_price = train_df.groupby("city_code")["price_usd"].median().to_dict()
    dist_med_price = train_df.groupby(["city_code", "district"])["price_usd"].median().to_dict()
    city_med_psf = train_df.groupby("city_code")["price_per_sqft_usd"].median().to_dict()

    def _build_global_clf_df(df_in: pd.DataFrame) -> pd.DataFrame:
        out = df_in[avm_features].copy()
        ask = df_in["price_usd"].values.astype(float)
        out["asking_price_usd"] = ask
        out["log_asking_price"] = np.log1p(ask)
        dist_prior = [
            dist_med_price.get((c, d), city_med_price.get(c, 500_000.0))
            for c, d in zip(df_in["city_code"], df_in["district"])
        ]
        out["asking_vs_train_district_median"] = ask / np.maximum(np.array(dist_prior, dtype=float), 1.0)
        area = df_in["area_sqft"].values.astype(float)
        ask_psf = np.where(np.isfinite(area) & (area > 0), ask / np.maximum(area, 1.0), np.nan)
        c_psf = np.array([city_med_psf.get(c, np.nan) for c in df_in["city_code"]], dtype=float)
        out["asking_psf_vs_train_city_median"] = np.where(np.isfinite(ask_psf) & np.isfinite(c_psf) & (c_psf > 0), ask_psf / c_psf, np.nan)
        return out

    num_clf = ["asking_price_usd", "log_asking_price", "asking_vs_train_district_median", "asking_psf_vs_train_city_median", "area_sqft", "bedrooms", "year_built", "lat", "lon"]
    cat_clf = ["city_code", "district", "property_type", "tenure"]
    clf_features = num_clf + cat_clf

    y_train = _assign_label(train_df["price_usd"].values, np.expm1(avm_pipe.predict(train_df[avm_features])))
    y_test = _assign_label(test_df["price_usd"].values, np.expm1(avm_pipe.predict(test_df[avm_features])))
    X_train = _build_global_clf_df(train_df)[clf_features]
    X_test = _build_global_clf_df(test_df)[clf_features]

    # Model 1: HistGradientBoostingClassifier (native NaN handling)
    hgb_pre = ColumnTransformer([
        ("num", "passthrough", num_clf),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat_clf),
    ])
    cat_idx = list(range(len(num_clf), len(num_clf) + len(cat_clf)))
    hgb_clf = Pipeline([
        ("pre", hgb_pre),
        ("clf", HistGradientBoostingClassifier(
            categorical_features=cat_idx, class_weight="balanced",
            max_iter=300, learning_rate=0.06, max_leaf_nodes=45, random_state=RANDOM_STATE,
        )),
    ]).fit(X_train, y_train)

    # Model 2: RandomForestClassifier (median imputation + ordinal)
    rf_pre = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num_clf),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat_clf),
    ])
    rf_clf = Pipeline([
        ("pre", rf_pre),
        ("clf", RandomForestClassifier(
            n_estimators=120, max_depth=16, min_samples_leaf=4, class_weight="balanced",
            n_jobs=-1, random_state=RANDOM_STATE,
        )),
    ]).fit(X_train, y_train)

    # Model 3: LogisticRegression (scaled + one-hot linear baseline)
    lr_pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_clf),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=15, sparse_output=False), cat_clf),
    ])
    lr_clf = Pipeline([
        ("pre", lr_pre),
        ("clf", LogisticRegression(max_iter=500, class_weight="balanced", random_state=RANDOM_STATE)),
    ]).fit(X_train, y_train)

    # Baseline: Stratified Dummy
    dummy_clf = DummyClassifier(strategy="stratified", random_state=RANDOM_STATE).fit(X_train, y_train)

    classes = list(hgb_clf.classes_)
    y_test_bin = label_binarize(y_test, classes=classes)

    model_comparison = {}
    for name, mdl in [
        ("HistGradientBoosting", hgb_clf),
        ("RandomForest", rf_clf),
        ("LogisticRegression", lr_clf),
        ("StratifiedDummy", dummy_clf),
    ]:
        yp = mdl.predict(X_test)
        ypr = mdl.predict_proba(X_test)
        # Align probability columns to classes order
        if list(mdl.classes_) != classes:
            idx_order = [list(mdl.classes_).index(c) for c in classes]
            ypr = ypr[:, idx_order]
        auc = float(roc_auc_score(y_test_bin, ypr, average="macro", multi_class="ovr"))
        model_comparison[name] = {
            "accuracy": float(accuracy_score(y_test, yp)),
            "macro_f1": float(f1_score(y_test, yp, average="macro")),
            "macro_roc_auc": auc,
        }
        print(f"    Global Clf [{name:20s}] -> Acc={model_comparison[name]['accuracy']:.2%} | Macro F1={model_comparison[name]['macro_f1']:.2%} | AUC={auc:.3f}")

    # Primary model diagnostics (HistGradientBoosting) + per-city breakdown
    y_pred = hgb_clf.predict(X_test)
    y_proba = hgb_clf.predict_proba(X_test)
    per_city_clf = {}
    for code in sorted(test_df["city_code"].unique()):
        mask = (test_df["city_code"].values == code)
        yt_c, yp_c, ypr_c = y_test[mask], y_pred[mask], y_proba[mask]
        yb_c = label_binarize(yt_c, classes=classes)
        try:
            auc_c = float(roc_auc_score(yb_c, ypr_c, average="macro", multi_class="ovr"))
        except Exception:
            auc_c = float("nan")
        per_city_clf[str(code)] = {
            "test_rows": int(mask.sum()),
            "accuracy": float(accuracy_score(yt_c, yp_c)),
            "macro_f1": float(f1_score(yt_c, yp_c, average="macro")),
            "macro_roc_auc": auc_c,
        }

    artifact = {
        "pipeline": hgb_clf,
        "classes": classes,
        "features": clf_features,
        "num_features": num_clf,
        "cat_features": cat_clf,
        "corridor_pct": corridor_pct,
        "city_median_price_map": {str(k): float(v) for k, v in city_med_price.items()},
        "district_median_price_map": {f"{k[0]}|{k[1]}": float(v) for k, v in dist_med_price.items()},
        "city_median_psf_map": {str(k): float(v) for k, v in city_med_psf.items() if pd.notna(v)},
        "model_comparison": model_comparison,
        "per_city": per_city_clf,
        "test_rows": int(len(test_df)),
        "classification_report_str": classification_report(y_test, y_pred, digits=4),
        **model_comparison["HistGradientBoosting"],
    }
    joblib.dump(artifact, os.path.join(MODELS_DIR, "global_deal_classifier.joblib"), compress=5)

    # Plots in plots/models/
    plt.rcParams.update(LIGHT_THEME)

    # 1. Model Comparison + Per-City F1
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.8), dpi=180)
    m_names = list(model_comparison.keys())
    x = np.arange(len(m_names))
    w = 0.26
    axes[0].bar(x - w, [model_comparison[m]["accuracy"] * 100 for m in m_names], width=w, color="#1D4ED8", label="Accuracy (%)")
    axes[0].bar(x, [model_comparison[m]["macro_f1"] * 100 for m in m_names], width=w, color="#0F766E", label="Macro F1 (%)")
    axes[0].bar(x + w, [model_comparison[m]["macro_roc_auc"] * 100 for m in m_names], width=w, color="#B45309", label="ROC-AUC (×100)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(m_names, rotation=15, ha="right")
    axes[0].set_ylim(0, 108)
    axes[0].set_ylabel("Score (%)")
    axes[0].set_title("Global 5-City Classifier — 3-Algorithm vs Dummy Benchmark", fontsize=10.8, fontweight="bold")
    axes[0].legend(frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.5)
    axes[0].grid(axis="y")

    pc_codes = sorted(per_city_clf.keys(), key=lambda c: per_city_clf[c]["macro_f1"], reverse=True)
    b2 = axes[1].bar(pc_codes, [per_city_clf[c]["macro_f1"] * 100 for c in pc_codes], color=[CITY_COLORS[c] for c in pc_codes], width=0.52)
    axes[1].set_ylim(0, 105)
    axes[1].set_ylabel("Macro F1 Score (%)")
    axes[1].set_title("Primary HistGB Classifier — Holdout Macro F1 by City", fontsize=10.8, fontweight="bold")
    axes[1].grid(axis="y")
    for bar, c in zip(b2, pc_codes):
        v = per_city_clf[c]["macro_f1"] * 100
        axes[1].text(bar.get_x() + bar.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", fontsize=9, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_MODELS_DIR, "global_classifier_comparison.png"), dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 2. Confusion Matrix + Multi-Class ROC Curves
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=180)
    ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred, labels=classes, normalize="true"), display_labels=classes).plot(
        ax=axes[0], cmap="Blues", colorbar=False, values_format=".2f"
    )
    axes[0].set_title("Global Classifier — Normalized Holdout Confusion Matrix", fontsize=10.8, fontweight="bold")

    c_map = {"Fair Value": "#1D4ED8", "Overpriced": "#B91C1C", "Undervalued": "#0F766E"}
    for i, cls in enumerate(classes):
        fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_proba[:, i])
        axes[1].plot(fpr, tpr, color=c_map.get(cls, "#334155"), lw=2.2, label=f"{cls} (AUC = {roc_auc_score(y_test_bin[:, i], y_proba[:, i]):.3f})")
    axes[1].plot([0, 1], [0, 1], "--", color="#94A3B8", lw=1.1)
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].set_title("Global Classifier — One-vs-Rest ROC Curves", fontsize=10.8, fontweight="bold")
    axes[1].legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    axes[1].grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_MODELS_DIR, "global_classifier_confusion_roc.png"), dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 3. Permutation Feature Importance
    samp_n = min(2500, len(X_test))
    perm = permutation_importance(hgb_clf, X_test.iloc[:samp_n], y_test[:samp_n], n_repeats=5, random_state=RANDOM_STATE, n_jobs=-1)
    imp_df = pd.DataFrame({"feature": clf_features, "importance": perm.importances_mean}).sort_values("importance", ascending=True)
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=180)
    ax.barh(imp_df["feature"], imp_df["importance"], color="#1D4ED8", alpha=0.88)
    ax.set_xlabel("Mean Accuracy Decrease (Holdout Permutation)")
    ax.set_title("Global 5-City Deal Classifier — Permutation Feature Importance", fontsize=10.8, fontweight="bold")
    ax.grid(axis="x")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_MODELS_DIR, "global_classifier_feature_importance.png"), dpi=180, bbox_inches="tight")
    plt.close(fig)

    return {
        "accuracy": artifact["accuracy"],
        "macro_f1": artifact["macro_f1"],
        "macro_roc_auc": artifact["macro_roc_auc"],
        "corridor_pct": corridor_pct,
        "test_rows": artifact["test_rows"],
        "model_comparison": model_comparison,
        "per_city": per_city_clf,
    }


def train_global_district_clusters() -> dict:
    """
    [8/8] Unsupervised Micro-Market Clustering across all ~125 Global Districts (DXB, SGP, LON, NYC, JKT).
    Evaluates Elbow/Silhouette sweep (k=2..8) and benchmarks K-Means vs Agglomerative Hierarchical vs GMM.
    """
    print("[8/8] Running Global 5-City District Clustering (Elbow k=2..8 + 3-Algorithm Comparison)...")
    gdf = pd.read_csv(os.path.join("data", "global_canonical.csv.gz"))

    rows = []
    for (code, city, dist), grp in gdf.groupby(["city_code", "city", "district"]):
        if len(grp) < 15:
            continue
        p = grp["price_usd"].dropna().values
        q10, q25, q50, q75, q90 = np.percentile(p, [10, 25, 50, 75, 90])
        rows.append({
            "city_code": code,
            "city": city,
            "district": dist,
            "n_records": int(len(grp)),
            "median_price_usd": float(q50),
            "median_psf_usd": float(grp["price_per_sqft_usd"].median()) if grp["price_per_sqft_usd"].notna().any() else np.nan,
            "log_median_price": float(np.log10(q50)),
            "p90_p10_ratio": float(np.clip(q90 / max(q10, 1.0), 1.0, 25.0)),
            "iqr_to_median": float(np.clip((q75 - q25) / max(q50, 1.0), 0.0, 4.0)),
            "freehold_share": float((grp["tenure"] == "Freehold").mean()),
            "apartment_share": float((grp["property_type"] == "Apartment / Flat").mean()),
            "log_volume": float(np.log1p(len(grp))),
            "lat": float(grp["lat"].median()),
            "lon": float(grp["lon"].median()),
        })
    cdf = pd.DataFrame(rows)
    feat_cols = ["log_median_price", "p90_p10_ratio", "iqr_to_median", "freehold_share", "apartment_share", "log_volume"]
    scaler = StandardScaler()
    X_sc = scaler.fit_transform(cdf[feat_cols].values)

    # Sweep k=2..8 for Elbow + Silhouette justification
    k_sweep = []
    for k in range(2, 9):
        km_k = KMeans(n_clusters=k, n_init=25, random_state=RANDOM_STATE)
        lbl_k = km_k.fit_predict(X_sc)
        k_sweep.append({
            "k": k,
            "inertia": float(km_k.inertia_),
            "silhouette": float(silhouette_score(X_sc, lbl_k)),
            "davies_bouldin": float(davies_bouldin_score(X_sc, lbl_k)),
        })

    # 3-Algorithm comparison at k=4
    k_opt = 4
    km4 = KMeans(n_clusters=k_opt, n_init=30, random_state=RANDOM_STATE)
    lbl_km = km4.fit_predict(X_sc)
    lbl_agg = AgglomerativeClustering(n_clusters=k_opt, linkage="ward").fit_predict(X_sc)
    lbl_gmm = GaussianMixture(n_components=k_opt, covariance_type="full", random_state=RANDOM_STATE).fit_predict(X_sc)

    algo_comp = {}
    for name, lbl in [("K-Means", lbl_km), ("Agglomerative (Ward)", lbl_agg), ("Gaussian Mixture (GMM)", lbl_gmm)]:
        algo_comp[name] = {
            "silhouette": float(silhouette_score(X_sc, lbl)),
            "davies_bouldin": float(davies_bouldin_score(X_sc, lbl)),
            "calinski_harabasz": float(calinski_harabasz_score(X_sc, lbl)),
        }
        print(f"    Global Clust [{name:22s}] -> Silhouette={algo_comp[name]['silhouette']:.3f} | DBI={algo_comp[name]['davies_bouldin']:.3f} | CH={algo_comp[name]['calinski_harabasz']:.1f}")

    # Assign semantic cluster personas deterministically using K-Means (highest interpretability + centroids)
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    pcs = pca.fit_transform(X_sc)
    cdf["cluster_id"] = lbl_km
    cdf["agg_cluster_id"] = lbl_agg
    cdf["gmm_cluster_id"] = lbl_gmm
    cdf["pca1"], cdf["pca2"] = pcs[:, 0], pcs[:, 1]

    c_prof = cdf.groupby("cluster_id").agg(
        med_p=("median_price_usd", "median"),
        fh=("freehold_share", "mean"),
        apt=("apartment_share", "mean"),
        disp=("p90_p10_ratio", "mean"),
    )
    by_price = c_prof.sort_values("med_p", ascending=False).index.tolist()
    persona_map = {}
    persona_map[by_price[0]] = "Segment A: Global Prime & Ultra-Luxury Freehold"
    rem = by_price[1:]
    # Highest apartment / lowest freehold -> Regulated Urban Leasehold & Mass Flat Hubs (e.g. SGP HDB / Inner Flats)
    reg_id = c_prof.loc[rem].sort_values("fh", ascending=True).index[0]
    persona_map[reg_id] = "Segment B: Regulated Leasehold & Urban Flat Hubs"
    rem2 = [c for c in rem if c != reg_id]
    # Highest dispersion or lowest price among remaining -> Emerging / High-Dispersion Growth Belts
    emg_id = c_prof.loc[rem2].sort_values("med_p", ascending=True).index[0]
    persona_map[emg_id] = "Segment D: Accessible & Emerging Commuter Belts"
    for c in rem2:
        persona_map.setdefault(c, "Segment C: Core Metropolitan Freehold & Mixed Hubs")

    cdf["cluster_label"] = cdf["cluster_id"].map(persona_map)
    cdf.to_csv(os.path.join(MODELS_DIR, "global_district_clusters.csv"), index=False)
    joblib.dump({"scaler": scaler, "kmeans": km4, "pca": pca, "features": feat_cols, "persona_map": persona_map}, os.path.join(MODELS_DIR, "global_cluster_model.joblib"), compress=5)

    # Plots in plots/models/
    plt.rcParams.update(LIGHT_THEME)

    # 1. Elbow + Silhouette Sweep & 3-Algorithm Benchmark
    ks_df = pd.DataFrame(k_sweep)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4), dpi=180)
    axes[0].plot(ks_df["k"], ks_df["inertia"], marker="o", color="#1D4ED8", lw=2.2)
    axes[0].axvline(k_opt, color="#B45309", linestyle="--", lw=1.3, label=f"Selected k={k_opt}")
    axes[0].set_title("Elbow Method (Within-Cluster Inertia)", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("Number of Clusters (k)")
    axes[0].set_ylabel("Inertia")
    axes[0].legend(frameon=True, facecolor="#FFFFFF")
    axes[0].grid(True)

    axes[1].plot(ks_df["k"], ks_df["silhouette"], marker="s", color="#0F766E", lw=2.2)
    axes[1].axvline(k_opt, color="#B45309", linestyle="--", lw=1.3, label=f"Selected k={k_opt}")
    axes[1].set_title("Silhouette Score Sweep (k=2..8)", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("Number of Clusters (k)")
    axes[1].set_ylabel("Silhouette Score (Higher = Better)")
    axes[1].legend(frameon=True, facecolor="#FFFFFF")
    axes[1].grid(True)

    a_names = list(algo_comp.keys())
    x = np.arange(len(a_names))
    axes[2].bar(x - 0.18, [algo_comp[a]["silhouette"] for a in a_names], width=0.34, color="#0F766E", label="Silhouette (↑)")
    axes[2].bar(x + 0.18, [algo_comp[a]["davies_bouldin"] for a in a_names], width=0.34, color="#B45309", label="Davies-Bouldin (↓)")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(["K-Means", "Agglomerative", "GMM"])
    axes[2].set_title("3-Algorithm Clustering Benchmark (k=4)", fontsize=10.5, fontweight="bold")
    axes[2].set_ylabel("Index Value")
    axes[2].legend(frameon=True, facecolor="#FFFFFF", fontsize=8.5)
    axes[2].grid(axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_MODELS_DIR, "global_clustering_selection.png"), dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 2. PCA 2D Cluster Map across ~125 Global Districts
    fig, ax = plt.subplots(figsize=(11.5, 6.2), dpi=180)
    cl_palette = {
        "Segment A: Global Prime & Ultra-Luxury Freehold": "#B45309",
        "Segment B: Regulated Leasehold & Urban Flat Hubs": "#0F766E",
        "Segment C: Core Metropolitan Freehold & Mixed Hubs": "#1D4ED8",
        "Segment D: Accessible & Emerging Commuter Belts": "#C2410C",
    }
    city_markers = {"DXB": "o", "SGP": "s", "LON": "^", "NYC": "D", "JKT": "P"}
    for cl_lbl, grp_cl in cdf.groupby("cluster_label"):
        for code, grp_c in grp_cl.groupby("city_code"):
            ax.scatter(
                grp_c["pca1"], grp_c["pca2"],
                c=cl_palette.get(cl_lbl, "#475569"),
                marker=city_markers.get(code, "o"),
                s=65, alpha=0.82, edgecolors="#FFFFFF", linewidths=0.6,
            )
    # Build clean legend for segments + cities
    from matplotlib.lines import Line2D
    seg_handles = [Line2D([0], [0], marker="o", color="w", markerfacecolor=col, markersize=9, label=lbl) for lbl, col in cl_palette.items()]
    city_handles = [Line2D([0], [0], marker=m, color="w", markerfacecolor="#334155", markersize=8, label=code) for code, m in city_markers.items()]
    leg1 = ax.legend(handles=seg_handles, title="Global Market Segments (Color)", loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.5)
    ax.add_artist(leg1)
    ax.legend(handles=city_handles, title="City Hub (Shape)", loc="lower right", ncol=5, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.5)

    # Annotate landmark districts cleanly
    landmarks = ["Manhattan", "Emirates Hills", "Kensington And Chelsea", "Bukit Timah", "Jakarta Selatan", "Bekasi", "International City", "Woodlands", "Staten Island"]
    for _, r in cdf[cdf["district"].isin(landmarks)].iterrows():
        ax.annotate(f"{r['district']} ({r['city_code']})", (r["pca1"] + 0.08, r["pca2"] + 0.06), fontsize=8, fontweight="bold", color="#0F172A")

    ax.set_xlabel(f"Principal Component 1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)")
    ax.set_ylabel(f"Principal Component 2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)")
    ax.set_title(f"Global 5-City Micro-Market Clustering ({len(cdf)} Districts across DXB · SGP · LON · NYC · JKT)", fontsize=11.5, fontweight="bold", pad=10)
    ax.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_MODELS_DIR, "global_clustering_pca.png"), dpi=180, bbox_inches="tight")
    plt.close(fig)

    return {
        "n_districts": int(len(cdf)),
        "k": k_opt,
        "features": feat_cols,
        "pca_explained_variance": [float(v) for v in pca.explained_variance_ratio_],
        "k_sweep": k_sweep,
        "algorithm_comparison": algo_comp,
        "primary_algorithm": "K-Means",
        **algo_comp["K-Means"],
    }


def main() -> None:
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(PLOTS_MODELS_DIR, exist_ok=True)

    datasets = load_raw_datasets()
    dq_df = dv.validate_dataset_contracts(datasets)
    print(f"Data Validation Complete: {(dq_df['Status'] == 'FAIL').sum()} FAIL, {(dq_df['Status'] == 'WARN').sum()} WARN")

    sec_art, train_sec, test_sec = train_secondary_avm(datasets["secondary_sales"])
    off_art = train_offplan_avm(datasets["off_plan"])
    clf_art = train_dubai_deal_classifier(sec_art, train_sec, test_sec)
    clust_metrics = train_dubai_zone_clusters(datasets["secondary_sales"], datasets["area_prices_monthly"])
    prophet_metrics = evaluate_prophet_cv(datasets["area_prices_monthly"])
    global_avm_metrics, g_train, g_test, g_avm_art = train_global_5city_avm()
    global_clf_metrics = train_global_deal_classifier(g_avm_art, g_train, g_test)
    global_clust_metrics = train_global_district_clusters()

    gdf = pd.read_csv(os.path.join("data", "global_canonical.csv.gz"))
    global_manifest = {}
    for code, grp in gdf.groupby("city_code"):
        d_valid = grp["date"].dropna()
        span = f"{d_valid.min()} to {d_valid.max()}" if len(d_valid) > 0 else "Cross-sectional snapshot"
        global_manifest[str(code)] = {
            "city": str(grp["city"].iloc[0]), "country": str(grp["country"].iloc[0]),
            "currency": str(grp["currency"].iloc[0]), "rows": int(len(grp)),
            "districts": int(grp["district"].nunique()),
            "median_price_usd": float(grp["price_usd"].median()),
            "median_psf_usd": float(grp["price_per_sqft_usd"].median()) if grp["price_per_sqft_usd"].notna().any() else None,
            "temporal_coverage": span, "source_type": str(grp["source_type"].iloc[0]),
            "source_name": str(grp["source_name"].iloc[0]),
        }

    moran_res = core.compute_spatial_moran_i(datasets["secondary_sales"])
    sec_enrich = core.engineer_secondary_features(datasets["secondary_sales"], df_rentals=datasets["rentals"])
    hedonic_res = core.run_hedonic_price_decomposition(sec_enrich, sample_size=10000, random_state=RANDOM_STATE)

    manifest = {}
    for name, df in datasets.items():
        date_col = "date_listed" if "date_listed" in df.columns else ("date" if "date" in df.columns else None)
        temporal = f"{str(df[date_col].min())[:10]} to {str(df[date_col].max())[:10]}" if date_col else "Static Network"
        manifest[name] = {"rows": int(len(df)), "cols": int(df.shape[1]), "temporal_coverage": temporal}

    metrics_ledger = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "global_manifest": global_manifest,
        "global_5city_avm": global_avm_metrics,
        "global_deal_classifier": global_clf_metrics,
        "global_district_clustering": global_clust_metrics,
        "dataset_manifest": manifest,
        "secondary_avm": {k: sec_art[k] for k in ["mae", "mape", "mdape", "pe10", "pe20", "error_band", "r2", "q10_q90_coverage", "cutoff", "train_rows", "test_rows", "baselines"]},
        "offplan_avm": {k: off_art[k] for k in ["mae", "mape", "mdape", "pe10", "pe20", "error_band", "r2", "cutoff", "train_rows", "test_rows", "baselines"]},
        "deal_classifier": {k: clf_art[k] for k in ["accuracy", "macro_f1", "macro_roc_auc", "dummy_accuracy", "dummy_macro_f1", "corridor_pct", "test_rows", "cv_performance"]},
        "clustering": clust_metrics,
        "prophet_cv": prophet_metrics,
        "spatial_moran_i": moran_res,
        "hedonic_ols": {k: hedonic_res[k] for k in ["n_obs", "rsquared", "rsquared_adj", "fvalue", "cov_type", "reference_view", "bp_pvalue", "max_vif"]},
    }

    with open(os.path.join(MODELS_DIR, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics_ledger, f, indent=2)

    print("\nAll 8 global & city ML pipelines, plots/models/*, and models/metrics.json built successfully!")


if __name__ == "__main__":
    main()
