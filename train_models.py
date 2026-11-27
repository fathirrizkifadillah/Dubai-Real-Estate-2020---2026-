"""
Reproducible End-to-End ML Training & Evaluation Pipeline for KHOR DXB.
Generates all serialized model artifacts in models/, diagnostic plots in plots/,
and an authoritative models/metrics.json consumed dynamically by the dashboard.

Usage:
    python train_models.py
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
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, label_binarize
from sklearn.cluster import KMeans

import analytics_core as core
import data_validation as dv

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
MODELS_DIR = "models"
PLOTS_DIR = "plots"


def load_raw_datasets() -> dict[str, pd.DataFrame]:
    """Load the 5 Dubai real estate tables via local kagglehub cache or automatic download."""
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
    for k in ["off_plan", "rentals", "secondary_sales"]:
        datasets[k]["date_listed"] = pd.to_datetime(datasets[k]["date_listed"], errors="coerce")
    return datasets


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute industry-standard AVM accuracy metrics on original USD scale."""
    abs_err = np.abs(y_true - y_pred)
    ape = abs_err / np.maximum(y_true, 1.0)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mape": float(np.mean(ape)),
        "mdape": float(np.median(ape)),
        "pe10": float(np.mean(ape <= 0.10)),
        "pe20": float(np.mean(ape <= 0.20)),
        "error_band": float(np.percentile(abs_err, 80)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def build_reference_row(df_train: pd.DataFrame, num_cols: list[str], cat_cols: list[str]) -> pd.DataFrame:
    """Create a canonical median/mode reference property from the training set for attribution."""
    ref = {}
    for c in num_cols:
        ref[c] = float(df_train[c].median())
    for c in cat_cols:
        mode_vals = df_train[c].dropna().mode()
        ref[c] = mode_vals.iloc[0] if len(mode_vals) > 0 else df_train[c].iloc[0]
    return pd.DataFrame([ref])


def train_secondary_avm(df_sec: pd.DataFrame) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Train Secondary Resale AVM (point + Q10/Q90 quantile intervals) and baselines on chronological 80/20 split."""
    print("[1/5] Training Secondary Resale AVM + Quantile Intervals...")
    num_cols = ["area_sqft", "bedrooms", "to_burj_khalifa_km", "metro_distance_min"]
    cat_cols = ["property_category", "zone", "condition", "furnishing", "view", "is_freehold"]
    features = num_cols + cat_cols

    df = df_sec.dropna(subset=features + ["price_usd", "date_listed"]).copy()
    df = df[(df["price_usd"] >= 50_000) & (df["area_sqft"] >= 200)].sort_values("date_listed").reset_index(drop=True)

    split_idx = int(len(df) * 0.80)
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()
    cutoff_str = str(test_df["date_listed"].min())

    X_train, y_train_log = train_df[features], np.log1p(train_df["price_usd"].values)
    X_test, y_test_usd = test_df[features], test_df["price_usd"].values

    def _make_pre():
        return ColumnTransformer([
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ])

    # Baselines on identical chronological holdout
    dummy = DummyRegressor(strategy="median").fit(X_train, y_train_log)
    dummy_metrics = regression_metrics(y_test_usd, np.expm1(dummy.predict(X_test)))

    ridge_pipe = Pipeline([("pre", _make_pre()), ("model", Ridge(alpha=10.0))]).fit(X_train, y_train_log)
    ridge_metrics = regression_metrics(y_test_usd, np.expm1(ridge_pipe.predict(X_test)))

    # Point Estimate Model
    hgb_pipe = Pipeline([
        ("pre", _make_pre()),
        ("model", HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06, max_leaf_nodes=45, random_state=RANDOM_STATE)),
    ]).fit(X_train, y_train_log)
    hgb_pred_usd = np.expm1(hgb_pipe.predict(X_test))
    hgb_metrics = regression_metrics(y_test_usd, hgb_pred_usd)

    # Quantile Intervals (Q10 & Q90 -> 80% heteroskedastic prediction interval)
    q10_pipe = Pipeline([
        ("pre", _make_pre()),
        ("model", HistGradientBoostingRegressor(loss="quantile", quantile=0.10, max_iter=200, learning_rate=0.06, random_state=RANDOM_STATE)),
    ]).fit(X_train, y_train_log)
    q90_pipe = Pipeline([
        ("pre", _make_pre()),
        ("model", HistGradientBoostingRegressor(loss="quantile", quantile=0.90, max_iter=200, learning_rate=0.06, random_state=RANDOM_STATE)),
    ]).fit(X_train, y_train_log)

    q10_pred_usd = np.expm1(q10_pipe.predict(X_test))
    q90_pred_usd = np.expm1(q90_pipe.predict(X_test))
    empirical_coverage = float(np.mean((y_test_usd >= q10_pred_usd) & (y_test_usd <= q90_pred_usd)))

    ref_row = build_reference_row(train_df, num_cols, cat_cols)

    artifact = {
        "pipeline": hgb_pipe,
        "q10_pipeline": q10_pipe,
        "q90_pipeline": q90_pipe,
        "reference_row": ref_row,
        "features": features,
        "cutoff": cutoff_str,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "q10_q90_coverage": empirical_coverage,
        **hgb_metrics,
        "baselines": {
            "dummy_median": dummy_metrics,
            "ridge_linear": ridge_metrics,
        },
    }
    joblib.dump(artifact, os.path.join(MODELS_DIR, "secondary_valuation_model.joblib"), compress=3)
    print(f"    Secondary HGB -> R²={hgb_metrics['r2']:.3f} | MAPE={hgb_metrics['mape']:.1%} | MAE=${hgb_metrics['mae']:,.0f} | Q10-Q90 Cov={empirical_coverage:.1%}")
    return artifact, train_df, test_df


def train_offplan_avm(df_off: pd.DataFrame) -> dict:
    """Train Off-Plan Valuation Estimator + Ridge baseline on chronological 80/20 split."""
    print("[2/5] Training Off-Plan Launch Estimator...")
    num_cols = ["area_sqft", "bedrooms", "launch_year", "handover_year", "metro_distance_min", "to_burj_khalifa_km"]
    cat_cols = ["property_category", "zone", "developer_tier", "view", "payment_plan"]
    features = num_cols + cat_cols

    df = df_off.dropna(subset=features + ["price_usd", "date_listed"]).copy()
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

    ridge_pipe = Pipeline([("pre", _make_pre()), ("model", Ridge(alpha=10.0))]).fit(X_train, y_train_log)
    ridge_metrics = regression_metrics(y_test_usd, np.expm1(ridge_pipe.predict(X_test)))

    rf_pipe = Pipeline([
        ("pre", _make_pre()),
        ("model", RandomForestRegressor(n_estimators=180, min_samples_leaf=3, n_jobs=-1, random_state=RANDOM_STATE)),
    ]).fit(X_train, y_train_log)
    rf_metrics = regression_metrics(y_test_usd, np.expm1(rf_pipe.predict(X_test)))

    ref_row = build_reference_row(train_df, num_cols, cat_cols)

    artifact = {
        "pipeline": rf_pipe,
        "reference_row": ref_row,
        "features": features,
        "cutoff": cutoff_str,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        **rf_metrics,
        "baselines": {"ridge_linear": ridge_metrics},
    }
    joblib.dump(artifact, os.path.join(MODELS_DIR, "offplan_valuation_package.joblib"), compress=3)
    print(f"    Off-Plan RF -> R²={rf_metrics['r2']:.3f} | MAPE={rf_metrics['mape']:.1%} | MAE=${rf_metrics['mae']:,.0f}")
    return artifact


def train_deal_classifier(sec_artifact: dict, train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    """
    Train leakage-free Deal Opportunity Screener (HistGradientBoostingClassifier)
    using observable listing features (including asking_price_psf relative to historical training-only
    zone median PSF). Target labels (±15% corridor) are derived strictly from the training-only AVM benchmark.
    """
    print("[3/5] Training Leakage-Free Deal Opportunity Screener + Generating Diagnostic Plots...")
    corridor_pct = 15.0
    avm_features = sec_artifact["features"]
    avm_pipe = sec_artifact["pipeline"]

    def _assign_label(actual_usd: np.ndarray, fair_usd: np.ndarray) -> np.ndarray:
        gap = (actual_usd - fair_usd) / np.maximum(fair_usd, 1.0) * 100.0
        return np.where(gap <= -corridor_pct, "Undervalued", np.where(gap >= corridor_pct, "Overpriced", "Fair Value"))

    # Historical zone median PSF computed STRICTLY on train_df (zero future leakage)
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

    # Out-of-fold labels on train_df using 3-fold expanding TimeSeriesSplit (prevents in-sample AVM overfitting)
    tscv = TimeSeriesSplit(n_splits=3)
    cv_records = []
    # Fit fold-specific AVM & zone medians inside each fold
    for fold_idx, (tr_idx, va_idx) in enumerate(tscv.split(train_df), start=1):
        tr_sub, va_sub = train_df.iloc[tr_idx], train_df.iloc[va_idx]
        fold_z_map = tr_sub.groupby("zone")["price_per_sqft_usd"].median().to_dict()
        fold_g_psf = float(tr_sub["price_per_sqft_usd"].median())

        # Fold-local AVM to generate leakage-free validation labels
        avm_pre = ColumnTransformer([
            ("num", StandardScaler(), ["area_sqft", "bedrooms", "to_burj_khalifa_km", "metro_distance_min"]),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_clf),
        ])
        fold_avm = Pipeline([
            ("pre", avm_pre),
            ("model", HistGradientBoostingRegressor(max_iter=200, learning_rate=0.06, random_state=RANDOM_STATE)),
        ]).fit(tr_sub[avm_features], np.log1p(tr_sub["price_usd"].values))

        y_tr_fold = _assign_label(tr_sub["price_usd"].values, np.expm1(fold_avm.predict(tr_sub[avm_features])))
        y_va_fold = _assign_label(va_sub["price_usd"].values, np.expm1(fold_avm.predict(va_sub[avm_features])))

        X_tr_fold = _build_clf_df(tr_sub, fold_z_map, fold_g_psf)[clf_features]
        X_va_fold = _build_clf_df(va_sub, fold_z_map, fold_g_psf)[clf_features]

        fold_clf = _make_clf_pipe().fit(X_tr_fold, y_tr_fold)
        preds_va = fold_clf.predict(X_va_fold)
        cv_records.append({
            "Fold": f"Fold {fold_idx}",
            "Train_Size": int(len(tr_sub)),
            "Test_Size": int(len(va_sub)),
            "Accuracy": float(accuracy_score(y_va_fold, preds_va)),
            "Macro_F1": float(f1_score(y_va_fold, preds_va, average="macro")),
        })

    # Final training on full train_df, evaluation on chronological unseen 20% test_df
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
    report_str = classification_report(y_test_final, y_pred, digits=4)

    # Dummy baseline
    dummy_clf = DummyClassifier(strategy="stratified", random_state=RANDOM_STATE).fit(X_train_final, y_train_final)
    dummy_pred = dummy_clf.predict(X_test_final)
    dummy_acc = float(accuracy_score(y_test_final, dummy_pred))
    dummy_f1 = float(f1_score(y_test_final, dummy_pred, average="macro"))

    artifact = {
        "pipeline": clf_pipe,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "macro_roc_auc": macro_auc,
        "dummy_accuracy": dummy_acc,
        "dummy_macro_f1": dummy_f1,
        "classes": classes,
        "features": clf_features,
        "num_features": num_clf,
        "cat_features": cat_clf,
        "corridor_pct": corridor_pct,
        "zone_median_psf_map": {str(k): float(v) for k, v in zone_psf_map.items()},
        "global_median_psf": global_psf,
        "test_rows": int(len(test_df)),
        "cv_performance": cv_records,
        "classification_report_str": report_str,
    }
    joblib.dump(artifact, os.path.join(MODELS_DIR, "investment_deal_classifier.joblib"), compress=3)
    print(f"    Deal Screener -> Acc={acc:.2%} | Macro F1={macro_f1:.2%} | ROC-AUC={macro_auc:.4f} (Dummy Acc={dummy_acc:.1%})")

    # Regenerate diagnostic plots cleanly matching the new leakage-free classifier
    plt.style.use("dark_background")

    # 1. Confusion Matrix
    fig, ax = plt.subplots(figsize=(6.5, 5.2), dpi=160)
    cm = confusion_matrix(y_test_final, y_pred, labels=classes)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Holdout Confusion Matrix (Chronological Test Set)", color="#f8fafc", fontsize=11, pad=12)
    fig.patch.set_facecolor("#090d16")
    ax.set_facecolor("#111726")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "classification_confusion_matrix.png"), dpi=160)
    plt.close(fig)

    # 2. Multiclass ROC Curves
    fig, ax = plt.subplots(figsize=(6.5, 5.2), dpi=160)
    colors = ["#38bdf8", "#ef4444", "#10b981"]
    for i, cls in enumerate(classes):
        fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_proba[:, i])
        auc_i = roc_auc_score(y_test_bin[:, i], y_proba[:, i])
        ax.plot(fpr, tpr, color=colors[i % len(colors)], lw=2, label=f"{cls} (AUC = {auc_i:.3f})")
    ax.plot([0, 1], [0, 1], "w--", alpha=0.35, lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("One-vs-Rest ROC Curves (Chronological Holdout)", color="#f8fafc", fontsize=11)
    ax.legend(loc="lower right", facecolor="#111726", edgecolor="#1e293b")
    fig.patch.set_facecolor("#090d16")
    ax.set_facecolor("#111726")
    ax.grid(alpha=0.15)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "classification_roc_curves.png"), dpi=160)
    plt.close(fig)

    # 3. TimeSeriesSplit CV Progression
    cv_df = pd.DataFrame(cv_records)
    fig, ax = plt.subplots(figsize=(6.5, 4.5), dpi=160)
    x_pos = np.arange(len(cv_df) + 1)
    labels = list(cv_df["Fold"]) + ["Final Holdout"]
    accs = list(cv_df["Accuracy"] * 100) + [acc * 100]
    f1s = list(cv_df["Macro_F1"] * 100) + [macro_f1 * 100]
    ax.plot(x_pos, accs, marker="o", color="#c5a880", lw=2.2, label="Accuracy (%)")
    ax.plot(x_pos, f1s, marker="s", color="#38bdf8", lw=2.2, label="Macro F1 (%)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Score (%)")
    ax.set_title("Expanding-Window TimeSeriesSplit Walk-Forward Progression", color="#f8fafc", fontsize=11)
    ax.legend(facecolor="#111726", edgecolor="#1e293b")
    fig.patch.set_facecolor("#090d16")
    ax.set_facecolor("#111726")
    ax.grid(alpha=0.15)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "classification_time_series_cv.png"), dpi=160)
    plt.close(fig)

    # 4. Permutation Feature Importance (sampled for speed)
    sample_n = min(2000, len(X_test_final))
    perm = permutation_importance(
        clf_pipe, X_test_final.iloc[:sample_n], y_test_final[:sample_n],
        n_repeats=5, random_state=RANDOM_STATE, n_jobs=-1
    )
    imp_df = pd.DataFrame({"feature": clf_features, "importance": perm.importances_mean}).sort_values("importance", ascending=True)
    fig, ax = plt.subplots(figsize=(6.5, 4.8), dpi=160)
    ax.barh(imp_df["feature"], imp_df["importance"], color="#c5a880")
    ax.set_xlabel("Mean Accuracy Decrease")
    ax.set_title("Permutation Feature Importance (Leakage-Free Holdout)", color="#f8fafc", fontsize=11)
    fig.patch.set_facecolor("#090d16")
    ax.set_facecolor("#111726")
    ax.grid(axis="x", alpha=0.15)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "classification_feature_importance.png"), dpi=160)
    plt.close(fig)

    return artifact


def train_zone_clusters(df_sec: pd.DataFrame, df_area: pd.DataFrame) -> dict:
    """Cluster Dubai zones via K-Means (k=4) + PCA(2) and export models/zone_clusters.csv."""
    print("[4/5] Computing K-Means (k=4) + PCA District Clusters...")
    recent_area = df_area[df_area["date"] >= "2024-01-01"].copy()
    recent_area["gross_yield_pct"] = (
        recent_area["rental_price_per_sqft_annual_usd"] / recent_area["secondary_price_per_sqft_usd"]
    ) * 100.0

    sec_agg = df_sec.groupby("zone").agg(
        median_price_sqft=("price_per_sqft_usd", "median"),
        freehold_share=("is_freehold", "mean"),
        annual_volume=("id", "count"),
        median_burj_km=("to_burj_khalifa_km", "median"),
    ).reset_index()
    sec_agg["annual_volume"] = sec_agg["annual_volume"] / 6.3

    area_agg = recent_area.groupby("zone").agg(
        gross_yield_pct=("gross_yield_pct", "mean"),
    ).reset_index()

    z_df = pd.merge(sec_agg, area_agg, on="zone", how="inner").dropna()
    feat_cols = ["median_price_sqft", "gross_yield_pct", "annual_volume", "freehold_share", "median_burj_km"]
    X_scaled = StandardScaler().fit_transform(z_df[feat_cols].values)

    km = KMeans(n_clusters=4, random_state=RANDOM_STATE, n_init=20)
    labels = km.fit_predict(X_scaled)
    sil = float(silhouette_score(X_scaled, labels))
    dbi = float(davies_bouldin_score(X_scaled, labels))

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    pcs = pca.fit_transform(X_scaled)
    z_df["cluster_id"] = labels
    z_df["pca1"] = pcs[:, 0]
    z_df["pca2"] = pcs[:, 1]

    # Assign semantic archetype labels deterministically by cluster mean price/yield
    summary = z_df.groupby("cluster_id").agg(p=("median_price_sqft", "mean"), y=("gross_yield_pct", "mean"), f=("freehold_share", "mean"))
    sorted_by_price = summary.sort_values("p", ascending=False).index.tolist()
    label_map = {}
    label_map[sorted_by_price[0]] = "Tier 1: Prime Luxury Core"
    remaining = sorted_by_price[1:]
    # Highest yield among remaining -> High-Yield Cash-Flow Engine
    best_yield_id = summary.loc[remaining].sort_values("y", ascending=False).index[0]
    label_map[best_yield_id] = "Tier 2: High-Yield Cash-Flow Corridor"
    rem2 = [c for c in remaining if c != best_yield_id]
    # Lowest freehold share -> Traditional / Non-Freehold Heritage
    low_fh_id = summary.loc[rem2].sort_values("f", ascending=True).index[0]
    label_map[low_fh_id] = "Tier 4: Traditional / Non-Freehold Districts"
    for c in rem2:
        if c not in label_map:
            label_map[c] = "Tier 3: Balanced Mid-Market Growth"

    z_df["cluster_label"] = z_df["cluster_id"].map(label_map)
    z_df.to_csv(os.path.join(MODELS_DIR, "zone_clusters.csv"), index=False)
    print(f"    K-Means (k=4) on {len(z_df)} zones -> Silhouette={sil:.3f} | Davies-Bouldin={dbi:.3f}")
    return {
        "n_zones": int(len(z_df)),
        "k": 4,
        "silhouette_score": sil,
        "davies_bouldin_index": dbi,
        "pca_explained_variance": [float(v) for v in pca.explained_variance_ratio_],
    }


def evaluate_prophet_cv(df_area: pd.DataFrame) -> dict:
    """Run rolling-origin Prophet CV vs Naive Persistence baseline and record exact verified metrics."""
    print("[5/5] Evaluating Meta Prophet Rolling-Origin CV vs Naive Persistence...")
    from prophet import Prophet
    from prophet.diagnostics import cross_validation, performance_metrics

    monthly = (
        df_area.groupby("date")["secondary_price_per_sqft_usd"]
        .median()
        .reset_index()
        .sort_values("date")
        .rename(columns={"date": "ds", "secondary_price_per_sqft_usd": "y"})
    )
    m = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False, changepoint_prior_scale=0.05)
    m.fit(monthly)
    df_cv = cross_validation(m, initial="1095 days", period="180 days", horizon="365 days")
    df_p = performance_metrics(df_cv)

    hist_base = monthly.rename(columns={"ds": "history_date", "y": "naive_yhat"}).sort_values("history_date")
    base_eval = pd.merge_asof(
        df_cv[["ds", "cutoff", "y"]].sort_values("cutoff"),
        hist_base,
        left_on="cutoff",
        right_on="history_date",
        direction="backward",
    ).dropna(subset=["naive_yhat"])

    prophet_rmse = float(df_p["rmse"].mean())
    prophet_mape = float(df_p["mape"].mean())
    naive_rmse = float(np.sqrt(np.mean((base_eval["y"] - base_eval["naive_yhat"]) ** 2)))
    naive_mape = float(np.mean(np.abs((base_eval["y"] - base_eval["naive_yhat"]) / base_eval["y"])))

    print(f"    Prophet CV -> RMSE=${prophet_rmse:.2f}/sqft | MAPE={prophet_mape:.2%} || Naive Persistence -> RMSE=${naive_rmse:.2f} | MAPE={naive_mape:.2%}")
    return {
        "prophet_rmse_usd_sqft": prophet_rmse,
        "prophet_mape": prophet_mape,
        "naive_persistence_rmse_usd_sqft": naive_rmse,
        "naive_persistence_mape": naive_mape,
        "prophet_beats_naive_mape": bool(prophet_mape < naive_mape),
        "cv_config": {"initial": "1095 days", "period": "180 days", "horizon": "365 days"},
    }


def train_global_5city_avm() -> dict:
    """
    Train a unified Global 5-City AVM (DXB · SGP · LON · NYC · JKT) on data/global_canonical.csv.gz.
    Uses HistGradientBoostingRegressor with native NaN handling (cleanly accommodating structural
    schema differences like London HM Land Registry lacking floor area and NYC lacking bedroom counts).
    Computes both global and per-city holdout accuracy metrics + Q10/Q90 prediction intervals.
    """
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import OrdinalEncoder

    canon_path = os.path.join("data", "global_canonical.csv.gz")
    if not os.path.exists(canon_path):
        print("[!] data/global_canonical.csv.gz not found; running global ETL first...")
        from data_connectors.global_etl import run_global_etl
        run_global_etl()

    print("[6/6] Training Global 5-City Unified AVM (DXB · SGP · LON · NYC · JKT)...")
    gdf = pd.read_csv(canon_path)
    num_cols = ["area_sqft", "bedrooms", "year_built", "lat", "lon"]
    cat_cols = ["city_code", "district", "property_type", "tenure"]
    features = num_cols + cat_cols

    gdf = gdf.dropna(subset=["price_usd", "city_code", "district"]).copy()
    gdf = gdf[gdf["price_usd"] >= 10_000].reset_index(drop=True)

    # Stratified 80/20 holdout per city (chronological for dated cities, random stratified for cross-sectional JKT)
    train_parts, test_parts = [], []
    for code, grp in gdf.groupby("city_code"):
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
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat_cols),
        ])

    cat_indices = list(range(len(num_cols), len(num_cols) + len(cat_cols)))

    # Dummy per-city median baseline
    city_medians = train_df.groupby("city_code")["price_usd"].median().to_dict()
    dummy_preds = test_df["city_code"].map(city_medians).values
    dummy_metrics = regression_metrics(y_test_usd, dummy_preds)

    hgb_pipe = Pipeline([
        ("pre", _make_global_pre()),
        ("model", HistGradientBoostingRegressor(
            categorical_features=cat_indices,
            max_iter=350, learning_rate=0.06, max_leaf_nodes=63,
            random_state=RANDOM_STATE,
        )),
    ]).fit(X_train, y_train_log)
    pred_usd = np.expm1(hgb_pipe.predict(X_test))
    global_metrics = regression_metrics(y_test_usd, pred_usd)

    q10_pipe = Pipeline([
        ("pre", _make_global_pre()),
        ("model", HistGradientBoostingRegressor(
            loss="quantile", quantile=0.10, categorical_features=cat_indices,
            max_iter=220, learning_rate=0.06, max_leaf_nodes=45, random_state=RANDOM_STATE,
        )),
    ]).fit(X_train, y_train_log)
    q90_pipe = Pipeline([
        ("pre", _make_global_pre()),
        ("model", HistGradientBoostingRegressor(
            loss="quantile", quantile=0.90, categorical_features=cat_indices,
            max_iter=220, learning_rate=0.06, max_leaf_nodes=45, random_state=RANDOM_STATE,
        )),
    ]).fit(X_train, y_train_log)

    q10_u, q90_u = np.expm1(q10_pipe.predict(X_test)), np.expm1(q90_pipe.predict(X_test))
    cov_global = float(np.mean((y_test_usd >= q10_u) & (y_test_usd <= q90_u)))

    # Per-city holdout breakdown & per-city reference rows for local attribution waterfall!
    per_city_metrics = {}
    city_ref_rows = {}
    test_eval = test_df[["city_code", "city"]].copy()
    test_eval["y_true"] = y_test_usd
    test_eval["y_pred"] = pred_usd
    test_eval["in_band"] = (y_test_usd >= q10_u) & (y_test_usd <= q90_u)

    for code, grp in test_eval.groupby("city_code"):
        cm = regression_metrics(grp["y_true"].values, grp["y_pred"].values)
        cm["q10_q90_coverage"] = float(grp["in_band"].mean())
        cm["test_rows"] = int(len(grp))
        cm["city"] = str(grp["city"].iloc[0])
        per_city_metrics[str(code)] = cm
        tr_city = train_df[train_df["city_code"] == code]
        city_ref_rows[str(code)] = build_reference_row(tr_city, num_cols, cat_cols)
        print(f"    [{code}] {cm['city']:22s} -> R²={cm['r2']:.3f} | MAPE={cm['mape']:.1%} | MdAPE={cm['mdape']:.1%} | PE20={cm['pe20']:.1%} (n={cm['test_rows']:,})")

    artifact = {
        "pipeline": hgb_pipe,
        "q10_pipeline": q10_pipe,
        "q90_pipeline": q90_pipe,
        "features": features,
        "num_features": num_cols,
        "cat_features": cat_cols,
        "city_reference_rows": city_ref_rows,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "q10_q90_coverage": cov_global,
        **global_metrics,
        "dummy_city_median_baseline": dummy_metrics,
        "per_city": per_city_metrics,
    }
    joblib.dump(artifact, os.path.join(MODELS_DIR, "global_valuation_model.joblib"), compress=3)
    print(f"    Global 5-City AVM -> R²={global_metrics['r2']:.3f} | MAPE={global_metrics['mape']:.1%} | Q10-Q90 Cov={cov_global:.1%}")
    return {
        "train_rows": artifact["train_rows"],
        "test_rows": artifact["test_rows"],
        "q10_q90_coverage": cov_global,
        **global_metrics,
        "dummy_city_median_baseline": dummy_metrics,
        "per_city": per_city_metrics,
    }


def main() -> None:
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)

    datasets = load_raw_datasets()
    dq_df = dv.validate_dataset_contracts(datasets)
    print(f"Data Validation Complete: {(dq_df['Status'] == 'FAIL').sum()} FAIL, {(dq_df['Status'] == 'WARN').sum()} WARN")

    sec_art, train_sec, test_sec = train_secondary_avm(datasets["secondary_sales"])
    off_art = train_offplan_avm(datasets["off_plan"])
    clf_art = train_deal_classifier(sec_art, train_sec, test_sec)
    clust_metrics = train_zone_clusters(datasets["secondary_sales"], datasets["area_prices_monthly"])
    prophet_metrics = evaluate_prophet_cv(datasets["area_prices_monthly"])
    global_avm_metrics = train_global_5city_avm()

    # Global 5-city canonical manifest
    gdf = pd.read_csv(os.path.join("data", "global_canonical.csv.gz"))
    global_manifest = {}
    for code, grp in gdf.groupby("city_code"):
        d_valid = grp["date"].dropna()
        span = f"{d_valid.min()} to {d_valid.max()}" if len(d_valid) > 0 else "Cross-sectional snapshot"
        global_manifest[str(code)] = {
            "city": str(grp["city"].iloc[0]),
            "country": str(grp["country"].iloc[0]),
            "currency": str(grp["currency"].iloc[0]),
            "rows": int(len(grp)),
            "districts": int(grp["district"].nunique()),
            "median_price_usd": float(grp["price_usd"].median()),
            "median_psf_usd": float(grp["price_per_sqft_usd"].median()) if grp["price_per_sqft_usd"].notna().any() else None,
            "temporal_coverage": span,
            "source_type": str(grp["source_type"].iloc[0]),
            "source_name": str(grp["source_name"].iloc[0]),
        }

    # Spatial Moran's I & Hedonic OLS summary for metrics ledger
    moran_res = core.compute_spatial_moran_i(datasets["secondary_sales"])
    sec_enrich = core.engineer_secondary_features(datasets["secondary_sales"], df_rentals=datasets["rentals"])
    hedonic_res = core.run_hedonic_price_decomposition(sec_enrich, sample_size=10000, random_state=RANDOM_STATE)

    manifest = {}
    for name, df in datasets.items():
        date_col = "date_listed" if "date_listed" in df.columns else ("date" if "date" in df.columns else None)
        if date_col:
            dmin = str(df[date_col].min())[:10]
            dmax = str(df[date_col].max())[:10]
            temporal = f"{dmin} to {dmax}"
        else:
            temporal = "Static Network"
        manifest[name] = {"rows": int(len(df)), "cols": int(df.shape[1]), "temporal_coverage": temporal}

    metrics_ledger = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "global_manifest": global_manifest,
        "global_5city_avm": global_avm_metrics,
        "dataset_manifest": manifest,
        "secondary_avm": {
            k: sec_art[k] for k in ["mae", "mape", "mdape", "pe10", "pe20", "error_band", "r2", "q10_q90_coverage", "cutoff", "train_rows", "test_rows", "baselines"]
        },
        "offplan_avm": {
            k: off_art[k] for k in ["mae", "mape", "mdape", "pe10", "pe20", "error_band", "r2", "cutoff", "train_rows", "test_rows", "baselines"]
        },
        "deal_classifier": {
            k: clf_art[k] for k in ["accuracy", "macro_f1", "macro_roc_auc", "dummy_accuracy", "dummy_macro_f1", "corridor_pct", "test_rows", "cv_performance"]
        },
        "clustering": clust_metrics,
        "prophet_cv": prophet_metrics,
        "spatial_moran_i": moran_res,
        "hedonic_ols": {
            "n_obs": hedonic_res["n_obs"],
            "rsquared": hedonic_res["rsquared"],
            "rsquared_adj": hedonic_res["rsquared_adj"],
            "fvalue": hedonic_res["fvalue"],
            "cov_type": hedonic_res["cov_type"],
            "reference_view": hedonic_res["reference_view"],
            "bp_pvalue": hedonic_res["bp_pvalue"],
            "max_vif": hedonic_res["max_vif"],
        },
    }

    with open(os.path.join(MODELS_DIR, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics_ledger, f, indent=2)

    print("\nAll global & city models, plots, and models/metrics.json generated successfully!")


if __name__ == "__main__":
    main()
