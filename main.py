"""
Time Series Forecasting — ARIMA + Holt-Winters
Usage:
    python main.py                         # uses data/train.csv
    python main.py --data path/to/file.csv
"""
import argparse
from pathlib import Path

from src.data_loader import load_monthly_sales
from src.visualization import plot_monthly_sales, plot_decomposition
from src.stationarity import make_stationary
from src.arima_model import fit_arima, forecast_and_plot
from src.holt_winters_model import fit_and_compare


def main(csv_path: str):
    print("=" * 60)
    print("Loading data...")
    monthly_sales = load_monthly_sales(csv_path)
    print(monthly_sales.head())
    print(f"\nTotal months: {len(monthly_sales)}")

    print("\n--- Monthly Sales Plot ---")
    plot_monthly_sales(monthly_sales)

    print("\n--- Seasonal Decomposition ---")
    plot_decomposition(monthly_sales)

    print("\n--- Stationarity Check ---")
    make_stationary(monthly_sales)

    print("\n--- ARIMA Model ---")
    arima_results = fit_arima(monthly_sales)
    forecast_df = forecast_and_plot(monthly_sales, arima_results, forecast_periods=12)

    print("\n--- Holt-Winters Model ---")
    hw_results = fit_and_compare(monthly_sales)
    print("\nHolt-Winters Fitted Results (first 5 rows):")
    print(hw_results.head())

    print("\nDone. Plots saved as PNG files in the working directory.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Time Series Forecasting')
    parser.add_argument(
        '--data',
        default=str(Path(__file__).parent / 'data' / 'train.csv'),
        help='Path to the CSV file (default: data/train.csv)',
    )
    args = parser.parse_args()
    main(args.data)
