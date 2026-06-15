# Time Series Forecasting

Sales forecasting using **ARIMA** and **Holt-Winters** models on monthly aggregated transactional data. The pipeline covers data loading, stationarity testing, automatic model selection, multi-horizon forecasting with confidence intervals, and visual comparison of model fits.

---

## Project Structure

```
time_series_forecasting/
├── data/
│   └── train.csv                  # Input dataset (Order Date + Sales columns)
├── src/
│   ├── data_loader.py             # CSV loading and monthly resampling
│   ├── stationarity.py            # ADF test and first-differencing
│   ├── arima_model.py             # auto_arima selection, ARIMA fit, CI forecast
│   ├── holt_winters_model.py      # Three HW specifications, comparison, residuals
│   └── visualization.py           # Monthly sales plot and seasonal decomposition
├── generate_data.py               # Generates a synthetic dataset for testing
├── main.py                        # Entry point
└── requirements.txt
```

---

## Models

### ARIMA (Auto-ARIMA)
- Uses `pmdarima.auto_arima` with stepwise search to find the best `(p, d, q)(P, D, Q)[12]` order
- Produces a 12-month point forecast with **70%, 80%, and 95% confidence intervals**
- Reports MSE, RMSE, and MAE against fitted values

### Holt-Winters Exponential Smoothing
Three specifications are evaluated side by side:

| Model | Trend | Seasonal |
|---|---|---|
| Fixed Parameters | Additive | Additive |
| Multiplicative Seasonal | Additive | Multiplicative |
| Multiplicative Trend | Multiplicative | Additive |

All models use damped trend (`φ = 0.98`) with fixed smoothing parameters (`α = 0.2`, `β = 0.1`, `γ = 0.1`). The best model is selected by lowest RMSE.

---

## Output Plots

| File | Description |
|---|---|
| `monthly_sales.png` | Historical monthly sales over time |
| `decomposition.png` | Additive seasonal decomposition (trend, seasonal, residual) |
| `arima_forecast.png` | ARIMA 12-month forecast with 70/80/95% CI bands |
| `holt_winters_comparison.png` | Model fits, best-model forecast, and residuals |

---

## Requirements

- Python 3.8+
- pandas, numpy, matplotlib, seaborn
- statsmodels
- pmdarima
- scikit-learn

Install all dependencies:

```bash
pip install -r requirements.txt
```

---

## Usage

### With your own data

Your CSV must have at minimum:
- `Order Date` — date column in `dd/mm/YYYY` format
- `Sales` — numeric sales column

```bash
python3 main.py --data /path/to/your/train.csv
```

### With the synthetic dataset

Generate a synthetic Superstore-style dataset and run the full pipeline:

```bash
python3 generate_data.py
python3 main.py
```

---

## Data Format

```
Row ID,Order Date,Sales,Category
1,03/01/2018,1243.50,Technology
2,04/01/2018,987.20,Office Supplies
...
```

The pipeline groups all rows by month and sums the `Sales` column before modelling.

---

## Repository

[https://github.com/Raafat9966/time_series_forecasting](https://github.com/Raafat9966/time_series_forecasting)
