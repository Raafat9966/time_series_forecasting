import pandas as pd


def load_monthly_sales(csv_path: str) -> pd.Series:
    df = pd.read_csv(csv_path)
    df['Order Date'] = pd.to_datetime(df['Order Date'], format='%d/%m/%Y')
    monthly_sales = df.groupby(
        pd.Grouper(key='Order Date', freq='ME')
    )['Sales'].sum()
    return monthly_sales
