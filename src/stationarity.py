import pandas as pd
from statsmodels.tsa.stattools import adfuller


def check_stationarity(timeseries: pd.Series) -> bool:
    result = adfuller(timeseries)
    print('Augmented Dickey-Fuller Test Results:')
    print('ADF Statistic:', result[0])
    print('p-value:', result[1])
    print('Critical values:')
    for key, value in result[4].items():
        print(f'\t{key}: {value}')
    return result[1] < 0.05


def make_stationary(monthly_sales: pd.Series) -> pd.Series:
    is_stationary = check_stationarity(monthly_sales)
    print(f"\nTime series is {'stationary' if is_stationary else 'non-stationary'}")
    if not is_stationary:
        sales_diff = monthly_sales.diff().dropna()
        print("\nChecking stationarity of differenced series:")
        check_stationarity(sales_diff)
        return sales_diff
    return monthly_sales
