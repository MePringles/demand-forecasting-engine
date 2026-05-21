"""
Demand Forecasting Engine — Streamlit Dashboard

Run:  streamlit run app.py
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from statsmodels.tsa.seasonal import seasonal_decompose

warnings.filterwarnings("ignore")

# ── Path setup ────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from utils.metrics import evaluate_all
from utils.preprocessor import load_data, train_test_split_ts

# Optional model imports
try:
    from models.arima_model import ARIMAForecaster
    ARIMA_AVAILABLE = True
except Exception:
    ARIMA_AVAILABLE = False

try:
    from models.prophet_model import ProphetForecaster
    PROPHET_AVAILABLE = True
except Exception:
    PROPHET_AVAILABLE = False

try:
    from models.lstm_model import LSTMForecaster
    LSTM_AVAILABLE = True
except Exception:
    LSTM_AVAILABLE = False

DATA_PATH = ROOT / "data" / "demand_data.csv"

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Demand Forecasting Engine",
    page_icon="📦",
    layout="wide",
)

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.title("⚙️ Configuration")

st.sidebar.subheader("Select Models")
run_arima = st.sidebar.checkbox(
    "ARIMA (baseline)",
    value=True,
    disabled=not ARIMA_AVAILABLE,
    help="Not available — statsmodels not installed." if not ARIMA_AVAILABLE else "",
)
run_prophet = st.sidebar.checkbox(
    "Facebook Prophet",
    value=PROPHET_AVAILABLE,
    disabled=not PROPHET_AVAILABLE,
    help="Not available — prophet not installed." if not PROPHET_AVAILABLE else "",
)
run_lstm = st.sidebar.checkbox(
    "LSTM (PyTorch)",
    value=False,
    disabled=not LSTM_AVAILABLE,
    help="Not available — torch not installed." if not LSTM_AVAILABLE else "",
)

test_days = st.sidebar.slider(
    "Test period (days)",
    min_value=30,
    max_value=120,
    value=90,
    step=10,
    help="Number of trailing days held out for evaluation.",
)

run_btn = st.sidebar.button("🚀 Run Forecast", use_container_width=True, type="primary")

# ── Header ────────────────────────────────────────────────────────────────────
st.title("📦 Demand Forecasting Engine")
st.markdown(
    "_Comparative time series forecasting — ARIMA · Prophet · LSTM_",
)

# ── Load data ─────────────────────────────────────────────────────────────────
@st.cache_data
def get_data() -> pd.DataFrame:
    return load_data(str(DATA_PATH))

try:
    df = get_data()
except FileNotFoundError:
    st.error(
        f"Data file not found at `{DATA_PATH}`. "
        "Run `python data/generate_data.py` first."
    )
    st.stop()

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_forecast, tab_compare, tab_explore = st.tabs(
    ["📈 Forecast", "📊 Model Comparison", "🔍 Data Explorer"]
)

# ─────────────────────────────────────────────────────────────────────────────
# Session-state: store results so they persist across tab switches
# ─────────────────────────────────────────────────────────────────────────────
if "results" not in st.session_state:
    st.session_state["results"] = {}
if "test_actual" not in st.session_state:
    st.session_state["test_actual"] = None


# ─────────────────────────────────────────────────────────────────────────────
# Run Forecast
# ─────────────────────────────────────────────────────────────────────────────
if run_btn:
    selected = {
        "ARIMA": run_arima and ARIMA_AVAILABLE,
        "Prophet": run_prophet and PROPHET_AVAILABLE,
        "LSTM": run_lstm and LSTM_AVAILABLE,
    }

    if not any(selected.values()):
        st.warning("Please select at least one model and make sure it is installed.")
    else:
        train_df, test_df = train_test_split_ts(df, test_days=test_days)
        actual = test_df["demand"].values
        st.session_state["test_actual"] = test_df["demand"]

        results: dict = {}

        with st.spinner("Running models… this may take a moment for LSTM."):
            # ARIMA
            if selected["ARIMA"]:
                try:
                    arima = ARIMAForecaster()
                    arima.fit(train_df["demand"])
                    preds = arima.predict(steps=test_days)
                    results["ARIMA"] = {
                        "preds": preds,
                        "metrics": evaluate_all(actual, preds, "ARIMA"),
                    }
                except Exception as e:
                    st.error(f"ARIMA failed: {e}")

            # Prophet
            if selected["Prophet"]:
                try:
                    prophet = ProphetForecaster()
                    prophet.fit(train_df)
                    forecast_df = prophet.predict(periods=test_days)
                    preds = forecast_df["yhat"].values
                    results["Prophet"] = {
                        "preds": preds,
                        "lower": forecast_df["yhat_lower"].values,
                        "upper": forecast_df["yhat_upper"].values,
                        "metrics": evaluate_all(actual, preds, "Prophet"),
                    }
                except Exception as e:
                    st.error(f"Prophet failed: {e}")

            # LSTM
            if selected["LSTM"]:
                try:
                    lstm = LSTMForecaster(sequence_length=30)
                    lstm_log = []
                    # Capture print output for display
                    import io, contextlib
                    buf = io.StringIO()
                    with contextlib.redirect_stdout(buf):
                        lstm.fit(train_df["demand"].values, epochs=50)
                    preds = lstm.predict(steps=test_days)
                    results["LSTM"] = {
                        "preds": preds,
                        "metrics": evaluate_all(actual, preds, "LSTM"),
                        "train_log": buf.getvalue(),
                    }
                except Exception as e:
                    st.error(f"LSTM failed: {e}")

        st.session_state["results"] = results
        st.session_state["test_actual"] = test_df["demand"]
        st.success("Forecast complete! Browse the tabs above.")


# ─────────────────────────────────────────────────────────────────────────────
# Tab 1 — Forecast
# ─────────────────────────────────────────────────────────────────────────────
with tab_forecast:
    results = st.session_state.get("results", {})
    test_actual_series = st.session_state.get("test_actual", None)

    if not results:
        st.info("Configure models in the sidebar and click **Run Forecast** to see results.")
    else:
        fig = go.Figure()

        # Historical demand (last 180 days of training for context)
        train_df, _ = train_test_split_ts(df, test_days=test_days)
        context = train_df["demand"].iloc[-180:]
        fig.add_trace(
            go.Scatter(
                x=context.index,
                y=context.values,
                name="Historical",
                line=dict(color="#636EFA", width=1.5),
                opacity=0.6,
            )
        )

        # Actual test demand
        fig.add_trace(
            go.Scatter(
                x=test_actual_series.index,
                y=test_actual_series.values,
                name="Actual (test)",
                line=dict(color="#2CA02C", width=2),
            )
        )

        colours = {"ARIMA": "#EF553B", "Prophet": "#FF7F0E", "LSTM": "#AB63FA"}

        for model_name, res in results.items():
            colour = colours.get(model_name, "#17BECF")
            fig.add_trace(
                go.Scatter(
                    x=test_actual_series.index,
                    y=res["preds"],
                    name=f"{model_name} forecast",
                    line=dict(color=colour, width=2, dash="dash"),
                )
            )
            if "lower" in res and "upper" in res:
                fig.add_trace(
                    go.Scatter(
                        x=list(test_actual_series.index) + list(test_actual_series.index[::-1]),
                        y=list(res["upper"]) + list(res["lower"][::-1]),
                        fill="toself",
                        fillcolor=f"rgba(255,127,14,0.15)",
                        line=dict(color="rgba(255,255,255,0)"),
                        name=f"{model_name} 95% CI",
                        showlegend=True,
                    )
                )

        fig.update_layout(
            title="Demand Forecast vs Actual",
            xaxis_title="Date",
            yaxis_title="Orders (demand)",
            hovermode="x unified",
            height=500,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig, use_container_width=True)

        # Show LSTM training log if available
        if "LSTM" in results and "train_log" in results["LSTM"]:
            with st.expander("LSTM training log"):
                st.text(results["LSTM"]["train_log"])


# ─────────────────────────────────────────────────────────────────────────────
# Tab 2 — Model Comparison
# ─────────────────────────────────────────────────────────────────────────────
with tab_compare:
    results = st.session_state.get("results", {})

    if not results:
        st.info("Run a forecast first to see model comparisons.")
    else:
        metrics_list = [res["metrics"] for res in results.values()]
        metrics_df = pd.DataFrame(metrics_list).set_index("model")
        metrics_df.columns = ["RMSE", "MAPE (%)", "MAE"]

        st.subheader("Metrics Summary")
        st.dataframe(
            metrics_df.style.format("{:.2f}").highlight_min(
                axis=0, color="#d4edda"
            ),
            use_container_width=True,
        )

        # RMSE bar chart
        fig_bar = go.Figure(
            go.Bar(
                x=metrics_df.index.tolist(),
                y=metrics_df["RMSE"].tolist(),
                marker_color=["#EF553B", "#FF7F0E", "#AB63FA"][: len(metrics_df)],
                text=[f"{v:.1f}" for v in metrics_df["RMSE"]],
                textposition="outside",
            )
        )
        fig_bar.update_layout(
            title="RMSE by Model (lower is better)",
            xaxis_title="Model",
            yaxis_title="RMSE",
            height=400,
        )
        st.plotly_chart(fig_bar, use_container_width=True)

        # MAE bar chart
        fig_mae = go.Figure(
            go.Bar(
                x=metrics_df.index.tolist(),
                y=metrics_df["MAE"].tolist(),
                marker_color=["#636EFA", "#19D3F3", "#B6E880"][: len(metrics_df)],
                text=[f"{v:.1f}" for v in metrics_df["MAE"]],
                textposition="outside",
            )
        )
        fig_mae.update_layout(
            title="MAE by Model (lower is better)",
            xaxis_title="Model",
            yaxis_title="MAE",
            height=400,
        )
        st.plotly_chart(fig_mae, use_container_width=True)

        st.markdown(
            """
            **Metric guide**
            - **RMSE** — Root Mean Squared Error. Penalises large errors heavily. Use when big misses are costly.
            - **MAPE** — Mean Absolute Percentage Error. Scale-independent; useful for comparing across datasets.
            - **MAE** — Mean Absolute Error. Robust to outliers; same unit as demand (orders/day).
            """
        )


# ─────────────────────────────────────────────────────────────────────────────
# Tab 3 — Data Explorer
# ─────────────────────────────────────────────────────────────────────────────
with tab_explore:
    st.subheader("Raw Data")
    st.dataframe(df.reset_index().rename(columns={"date": "Date"}), use_container_width=True, height=300)

    st.markdown("---")

    # Seasonality decomposition
    st.subheader("Seasonality Decomposition (STL-style)")
    decomp_series = df["demand"].copy()
    try:
        result = seasonal_decompose(decomp_series, model="multiplicative", period=7, extrapolate_trend="freq")

        fig_decomp = go.Figure()
        components = {
            "Observed": result.observed,
            "Trend": result.trend,
            "Seasonal": result.seasonal,
            "Residual": result.resid,
        }
        colours_d = ["#636EFA", "#EF553B", "#00CC96", "#FFA15A"]
        for (name, series), colour in zip(components.items(), colours_d):
            fig_decomp.add_trace(
                go.Scatter(
                    x=series.index, y=series.values, name=name,
                    line=dict(color=colour, width=1.5),
                )
            )
        fig_decomp.update_layout(
            title="Demand Decomposition",
            xaxis_title="Date",
            yaxis_title="Value",
            height=450,
            hovermode="x unified",
        )
        st.plotly_chart(fig_decomp, use_container_width=True)
    except Exception as e:
        st.warning(f"Decomposition failed: {e}")

    st.markdown("---")

    # Day-of-week average demand
    st.subheader("Average Demand by Day of Week")
    dow_map = {0: "Mon", 1: "Tue", 2: "Wed", 3: "Thu", 4: "Fri", 5: "Sat", 6: "Sun"}
    dow_avg = (
        df.groupby("day_of_week")["demand"]
        .mean()
        .reset_index()
        .assign(day_name=lambda x: x["day_of_week"].map(dow_map))
    )
    fig_dow = go.Figure(
        go.Bar(
            x=dow_avg["day_name"],
            y=dow_avg["demand"].round(1),
            marker_color="#636EFA",
            text=dow_avg["demand"].round(0).astype(int),
            textposition="outside",
        )
    )
    fig_dow.update_layout(
        title="Average Demand by Day of Week",
        xaxis_title="Day",
        yaxis_title="Avg. Orders",
        height=400,
    )
    st.plotly_chart(fig_dow, use_container_width=True)

    # Month-level trend
    st.subheader("Monthly Average Demand")
    monthly_avg = (
        df.groupby("month")["demand"]
        .mean()
        .reset_index()
        .assign(month_name=lambda x: x["month"].apply(
            lambda m: pd.Timestamp(f"2022-{m:02d}-01").strftime("%b")
        ))
    )
    fig_month = go.Figure(
        go.Bar(
            x=monthly_avg["month_name"],
            y=monthly_avg["demand"].round(1),
            marker_color="#EF553B",
            text=monthly_avg["demand"].round(0).astype(int),
            textposition="outside",
        )
    )
    fig_month.update_layout(
        title="Average Demand by Month",
        xaxis_title="Month",
        yaxis_title="Avg. Orders",
        height=400,
    )
    st.plotly_chart(fig_month, use_container_width=True)
