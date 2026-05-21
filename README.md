# Demand Forecasting Engine

> Comparative demand forecasting using ARIMA, Prophet, and LSTM — built for e-commerce order prediction.

Accurate demand forecasting is the backbone of e-commerce operations: it drives inventory decisions, staffing allocation, and promotional planning. A 10% improvement in forecast accuracy can meaningfully reduce both stockouts and holding costs. This project benchmarks three modelling approaches — from a classical statistical baseline to a deep learning model — so you can understand the accuracy-complexity trade-off in a real business context.

---

## Pipeline Overview

```
Raw CSV (730 days)
       │
       ▼
┌──────────────────┐
│  Data Generation │  generate_data.py
│  (weekly, monthly│  trend + noise + promotions
│   seasonality)   │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│Feature Engineering│  preprocessor.py
│  lag_7/14/30      │  rolling means, calendar dummies
│  train/test split │  last 90 days held out
└────────┬──────────┘
         │
    ┌────┴─────────────────┐
    ▼          ▼           ▼
┌────────┐ ┌────────┐ ┌────────┐
│ ARIMA  │ │Prophet │ │  LSTM  │
│(5,1,0) │ │weekly+ │ │PyTorch │
│        │ │yearly  │ │2-layer │
└───┬────┘ └───┬────┘ └───┬────┘
    └──────────┼───────────┘
               ▼
    ┌──────────────────┐
    │    Evaluation     │  metrics.py
    │  RMSE · MAPE · MAE│
    └──────────┬────────┘
               ▼
    ┌──────────────────┐
    │  Streamlit App   │  app.py
    │  Forecast · Compare│
    │  · Data Explorer │
    └──────────────────┘
```

---

## Models

| Model | Strengths | Trade-offs |
|-------|-----------|------------|
| **ARIMA(5,1,0)** | Fast, interpretable, strong statistical foundation. Good baseline for stationary-ish series after differencing. | Assumes linearity; no native multi-seasonality support. |
| **Facebook Prophet** | Handles multiple seasonalities, trend change-points, and holidays. Robust to missing data. | Can overfit on short series; slower than ARIMA. |
| **LSTM (PyTorch)** | Captures long-range non-linear dependencies; no distributional assumptions. | Needs more data and tuning; slow to train; less interpretable. |

---

## Metrics

| Metric | Formula | Why it matters |
|--------|---------|----------------|
| **RMSE** | √(mean((y - ŷ)²)) | Penalises large errors — critical when big demand misses are costly |
| **MAPE** | mean(\|y - ŷ\| / y) × 100 | Scale-independent; comparable across products with different volumes |
| **MAE** | mean(\|y - ŷ\|) | Same unit as demand; robust to outliers; easy to explain to stakeholders |

---

## Project Structure

```
demand-forecasting-engine/
├── app.py                  # Streamlit dashboard
├── requirements.txt
├── .gitignore
├── data/
│   ├── generate_data.py    # Synthetic data generator
│   └── demand_data.csv     # Pre-generated dataset (730 days)
├── models/
│   ├── __init__.py
│   ├── arima_model.py      # ARIMAForecaster (statsmodels)
│   ├── prophet_model.py    # ProphetForecaster (Facebook Prophet)
│   └── lstm_model.py       # LSTMForecaster (PyTorch)
├── utils/
│   ├── __init__.py
│   ├── metrics.py          # rmse, mape, mae, evaluate_all
│   └── preprocessor.py     # load_data, create_features, train_test_split_ts
└── notebooks/              # Exploration notebooks (optional)
```

---

## Setup & Run

### 1. Clone and install dependencies

```bash
git clone https://github.com/<your-username>/demand-forecasting-engine.git
cd demand-forecasting-engine

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

> **Note on Prophet:** On some systems `prophet` requires `pystan` or `cmdstanpy`. If installation fails, try:
> ```bash
> pip install pystan==2.19.1.1
> pip install prophet
> ```

> **Note on PyTorch:** For CPU-only installs (no GPU):
> ```bash
> pip install torch --index-url https://download.pytorch.org/whl/cpu
> ```

### 2. (Optional) Regenerate the dataset

The dataset is already included. To regenerate with a different random seed:

```bash
python data/generate_data.py
```

### 3. Launch the dashboard

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

### 4. Run a forecast

1. Select models in the sidebar (ARIMA is pre-selected as it has no extra dependencies).
2. Adjust the test period slider (default: 90 days).
3. Click **Run Forecast**.
4. Explore the **Forecast**, **Model Comparison**, and **Data Explorer** tabs.

---

## Results

See the interactive dashboard for a live comparison. In typical runs on this synthetic dataset:

- **ARIMA** performs reliably as a baseline with low computational cost.
- **Prophet** captures seasonality most cleanly and provides calibrated confidence intervals.
- **LSTM** approaches Prophet-level accuracy after sufficient training epochs but is significantly slower.

> _For exact numbers, run the app and check the Model Comparison tab._

---

## Dataset

The synthetic dataset mimics real e-commerce demand patterns:

- **730 days** of daily order counts starting 2022-01-01
- **Upward trend** (~15% YoY growth)
- **Weekly seasonality**: weekends ~20% higher
- **Monthly seasonality**: Q4 (Oct–Dec) peaks
- **Promotion spikes**: ~8% of days with +30–50% lift
- **Holiday effects**: Indian public holidays with +10% lift
- **Gaussian noise**: ~5% std dev

---

## License

MIT License — see [LICENSE](LICENSE) for details.
