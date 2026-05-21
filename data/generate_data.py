"""
Synthetic e-commerce demand data generator.

Produces 2 years (730 days) of daily demand with:
  - Upward trend (~15% year-over-year growth)
  - Weekly seasonality (weekends ~20% higher)
  - Monthly seasonality (peaks around festive/shopping months)
  - Occasional promotion spikes (+30-50%)
  - Gaussian noise

Run:  python data/generate_data.py
Output: data/demand_data.csv
"""

import numpy as np
import pandas as pd
from pathlib import Path

SEED = 42
START_DATE = "2022-01-01"
DAYS = 730

# Indian public holidays (simplified subset for 2022-2023)
HOLIDAYS = {
    "2022-01-26", "2022-03-18", "2022-04-14", "2022-04-15",
    "2022-08-15", "2022-10-02", "2022-10-05", "2022-10-24",
    "2022-11-08", "2022-12-25",
    "2023-01-26", "2023-03-07", "2023-04-04", "2023-04-07",
    "2023-08-15", "2023-10-02", "2023-10-24", "2023-11-12",
    "2023-11-27", "2023-12-25",
}


def generate_demand(seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    dates = pd.date_range(start=START_DATE, periods=DAYS, freq="D")
    n = len(dates)

    # --- Base demand ---
    base_demand = 1000.0

    # Upward linear trend: +15% over 2 years
    trend = base_demand + (base_demand * 0.15 * np.arange(n) / n)

    # Weekly seasonality: weekends (Sat=5, Sun=6) get +20%
    dow = dates.dayofweek
    weekly = np.where(dow >= 5, 1.20, 1.0)

    # Monthly seasonality: higher in Oct, Nov, Dec (festive/Q4 shopping)
    month_multipliers = {
        1: 0.92, 2: 0.90, 3: 0.93, 4: 0.94,
        5: 0.97, 6: 0.96, 7: 0.98, 8: 1.00,
        9: 1.03, 10: 1.12, 11: 1.18, 12: 1.15,
    }
    monthly = np.array([month_multipliers[d.month] for d in dates])

    # Gaussian noise (~5% std dev)
    noise = rng.normal(loc=1.0, scale=0.05, size=n)

    demand = trend * weekly * monthly * noise

    # --- Promotions: random ~8% of days get a spike ---
    promotion_mask = rng.random(n) < 0.08
    promotion_multiplier = rng.uniform(1.30, 1.50, size=n)
    demand = np.where(promotion_mask, demand * promotion_multiplier, demand)

    # --- Holiday flag ---
    date_strs = dates.strftime("%Y-%m-%d")
    is_holiday = np.array([1 if d in HOLIDAYS else 0 for d in date_strs])

    # Holidays also boost demand slightly (+10%)
    demand = np.where(is_holiday == 1, demand * 1.10, demand)

    demand = np.clip(demand, a_min=100, a_max=None).round(2)

    df = pd.DataFrame(
        {
            "date": dates,
            "demand": demand,
            "day_of_week": dow,
            "month": dates.month,
            "is_weekend": (dow >= 5).astype(int),
            "is_holiday": is_holiday,
            "promotion_active": promotion_mask.astype(int),
        }
    )
    return df


if __name__ == "__main__":
    output_path = Path(__file__).parent / "demand_data.csv"
    df = generate_demand()
    df.to_csv(output_path, index=False)
    print(f"Saved {len(df)} rows to {output_path}")
    print(df.head(10).to_string(index=False))
    print(f"\nDemand stats:\n{df['demand'].describe().round(2)}")
