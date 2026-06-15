"""Generate a synthetic Superstore-style sales dataset for testing."""
import pandas as pd
import numpy as np
from pathlib import Path

np.random.seed(42)

dates = pd.date_range(start='2018-01-01', end='2021-12-31', freq='D')
n = len(dates)

# Trend + seasonality + noise
trend = np.linspace(1000, 3000, n)
seasonal = 500 * np.sin(2 * np.pi * dates.dayofyear / 365)
noise = np.random.normal(0, 200, n)
sales = trend + seasonal + noise
sales = np.clip(sales, 50, None)

df = pd.DataFrame({
    'Row ID': range(1, n + 1),
    'Order Date': dates.strftime('%d/%m/%Y'),
    'Sales': np.round(sales, 2),
    'Category': np.random.choice(['Furniture', 'Office Supplies', 'Technology'], n),
})

out_path = Path(__file__).parent / 'data' / 'train.csv'
df.to_csv(out_path, index=False)
print(f"Dataset saved to {out_path}  ({len(df):,} rows)")
