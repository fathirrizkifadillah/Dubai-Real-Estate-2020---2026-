"""Page 6: Macro Price Forecasting (Meta Prophet) & Honest Rolling-Origin Backtest Diagnostics."""

from __future__ import annotations
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.ui_helpers import (
    cached_prophet_forecast,
    convert_r,
    fmt_r,
    get_display_prefs,
    load_market_data,
    load_metrics_ledger,
    style_plotly_fig,
)

area_prices, _, _, _, _ = load_market_data()
metrics_ledger = load_metrics_ledger()
prefs = get_display_prefs()
curr_label, unit_label = prefs["curr_label"], prefs["unit_label"]

st.markdown("Macro scenario extrapolations fitted on city-wide monthly median secondary resale records via Meta Prophet.")
st.divider()

forecast_horizon = st.slider("Forecast Horizon (Months)", min_value=6, max_value=36, value=24, key="fc_horizon")

if st.button("Compute Forecast Simulation", type="primary", width="content") or st.session_state.get("fc_active"):
    st.session_state["fc_active"] = True
    with st.spinner("Fitting Meta Prophet additive trend model..."):
        monthly_trend, forecast = cached_prophet_forecast(area_prices, forecast_horizon)

    monthly_plot = monthly_trend.copy()
    monthly_plot["plot_y"] = convert_r(monthly_plot["secondary_price_per_sqft_usd"])
    future_part = forecast.iloc[-forecast_horizon:].copy()
    future_part["plot_yhat"] = convert_r(future_part["yhat"])
    future_part["plot_upper"] = convert_r(future_part["yhat_upper"])
    future_part["plot_lower"] = convert_r(future_part["yhat_lower"])

    fig_fc = go.Figure()
    fig_fc.add_trace(go.Scatter(
        x=monthly_plot["date"], y=monthly_plot["plot_y"],
        mode="lines+markers", name="Historical Actual", line=dict(color="#38bdf8", width=2.5),
    ))
    fig_fc.add_trace(go.Scatter(
        x=future_part["ds"], y=future_part["plot_yhat"],
        mode="lines", name=f"Projected ({forecast_horizon}m)", line=dict(color="#c5a880", width=2.5),
    ))
    fig_fc.add_trace(go.Scatter(
        x=pd.concat([future_part["ds"], future_part["ds"][::-1]]),
        y=pd.concat([future_part["plot_upper"], future_part["plot_lower"][::-1]]),
        fill="toself", fillcolor="rgba(197, 168, 128, 0.14)",
        line=dict(color="rgba(255,255,255,0)"), name="95% Uncertainty Band",
    ))
    style_plotly_fig(fig_fc, height=410, title=f"Secondary Market Price Rate Extrapolation ({curr_label}/{unit_label})", margin_t=38)
    fig_fc.update_layout(
        xaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.06)"),
        yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.06)", title=f"Rate ({curr_label}/{unit_label})"),
        hovermode="x unified",
    )
    st.plotly_chart(fig_fc, width="stretch")

    latest_val = float(monthly_trend.iloc[-1]["secondary_price_per_sqft_usd"])
    end_val = float(forecast.iloc[-1]["yhat"])
    change_pct = ((end_val - latest_val) / latest_val) * 100.0

    c1, c2, c3 = st.columns(3)
    with c1:
        with st.container(border=True):
            st.metric("Latest Actual Rate", fmt_r(latest_val), "Observed Baseline", delta_color="off")
    with c2:
        with st.container(border=True):
            st.metric(f"Projected Rate (+{forecast_horizon}m)", fmt_r(end_val), "Extrapolated Scenario", delta_color="off")
    with c3:
        with st.container(border=True):
            st.metric("Projected Trajectory Change", f"{change_pct:+.1f}%", "Non-Guaranteed Extrapolation", delta_color="normal" if change_pct >= 0 else "inverse")

    st.divider()
    st.subheader("Rolling-Origin Backtesting Diagnostics (Verified from `models/metrics.json`)")
    pr_m = metrics_ledger.get("prophet_cv", {})
    if pr_m:
        p_rmse = pr_m["prophet_rmse_usd_sqft"]
        p_mape = pr_m["prophet_mape"]
        n_rmse = pr_m["naive_persistence_rmse_usd_sqft"]
        n_mape = pr_m["naive_persistence_mape"]
        beats = pr_m.get("prophet_beats_naive_mape", False)

        diag_df = pd.DataFrame([
            {
                "Model": "Meta Prophet (Additive Seasonality)",
                "CV RMSE": fmt_r(p_rmse),
                "CV MAPE": f"{p_mape:.2%}",
                "Evaluation": "Captures trend & annual seasonality; higher variance during regime shifts",
            },
            {
                "Model": "Naive Persistence Baseline (Last Observed)",
                "CV RMSE": fmt_r(n_rmse),
                "CV MAPE": f"{n_mape:.2%}",
                "Evaluation": "Strong benchmark for smooth/autocorrelated real estate indices",
            },
        ])
        st.dataframe(diag_df, hide_index=True, width="stretch")

        if not beats:
            st.warning(
                f"In rolling-origin cross-validation (3-year initial window, 180-day step, 365-day horizon), "
                f"the Naive Persistence baseline ({n_mape:.2%} MAPE) outperformed Meta Prophet ({p_mape:.2%} MAPE). "
                "Treat long-range extrapolations strictly as exploratory macro scenarios, not deterministic price forecasts.",
                title="Honest Baseline Reality Check",
            )
    else:
        st.info("Run `python train_models.py` to populate rolling-origin CV benchmarks in `models/metrics.json`.")
else:
    st.info("Click **Compute Forecast Simulation** above to fit the macro trend extrapolation and inspect rolling-origin diagnostics.")
