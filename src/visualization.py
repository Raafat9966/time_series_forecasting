import matplotlib.pyplot as plt
import pandas as pd
from statsmodels.tsa.seasonal import seasonal_decompose


def plot_monthly_sales(monthly_sales: pd.Series):
    plt.figure(figsize=(12, 6))
    plt.plot(monthly_sales, label='Monthly Sales')
    plt.title('Monthly Sales Over Time')
    plt.xlabel('Date')
    plt.ylabel('Sales')
    plt.legend()
    plt.tight_layout()
    plt.savefig('monthly_sales.png', dpi=150)
    plt.show()


def plot_decomposition(monthly_sales: pd.Series):
    decomposition = seasonal_decompose(monthly_sales, model='additive')
    fig = decomposition.plot()
    fig.set_size_inches(14, 10)
    plt.tight_layout()
    plt.savefig('decomposition.png', dpi=150)
    plt.show()
