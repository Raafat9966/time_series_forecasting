import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from pmdarima import auto_arima
from sklearn.metrics import mean_squared_error, mean_absolute_error


def fit_arima(monthly_sales: pd.Series):
    auto_model = auto_arima(
        monthly_sales,
        start_p=0, start_q=0,
        max_p=5, max_q=5,
        m=12,
        seasonal=True,
        d=None,
        trace=True,
        error_action='ignore',
        suppress_warnings=True,
        stepwise=True,
    )

    model = ARIMA(
        monthly_sales,
        order=auto_model.order,
        seasonal_order=auto_model.seasonal_order,
    )
    return model.fit()


def forecast_and_plot(monthly_sales: pd.Series, results, forecast_periods: int = 12):
    forecast = results.get_forecast(steps=forecast_periods)
    mean_forecast = forecast.predicted_mean
    conf_int_95 = forecast.conf_int(alpha=0.05)
    conf_int_80 = forecast.conf_int(alpha=0.20)
    conf_int_70 = forecast.conf_int(alpha=0.30)

    plt.figure(figsize=(15, 7))
    plt.plot(monthly_sales, label='Historical Data', color='blue')
    plt.plot(mean_forecast, label='Forecast', color='red', linewidth=2)

    plt.fill_between(mean_forecast.index,
                     conf_int_95.iloc[:, 0], conf_int_95.iloc[:, 1],
                     color='red', alpha=0.1, label='95% CI')
    plt.fill_between(mean_forecast.index,
                     conf_int_80.iloc[:, 0], conf_int_80.iloc[:, 1],
                     color='red', alpha=0.2, label='80% CI')
    plt.fill_between(mean_forecast.index,
                     conf_int_70.iloc[:, 0], conf_int_70.iloc[:, 1],
                     color='red', alpha=0.3, label='70% CI')

    plt.title('Sales Forecast with ARIMA and Multiple Confidence Intervals')
    plt.xlabel('Date')
    plt.ylabel('Sales ($)')
    plt.legend()
    plt.grid(True, alpha=0.3)

    last_forecast = mean_forecast.iloc[-1]
    r95l, r95u = conf_int_95.iloc[-1, 0], conf_int_95.iloc[-1, 1]
    r80l, r80u = conf_int_80.iloc[-1, 0], conf_int_80.iloc[-1, 1]
    r70l, r70u = conf_int_70.iloc[-1, 0], conf_int_70.iloc[-1, 1]

    info_text = (
        f'Final Forecast: ${last_forecast:,.0f}\n\n'
        f'95% CI: ${r95l:,.0f} to ${r95u:,.0f}\n'
        f'80% CI: ${r80l:,.0f} to ${r80u:,.0f}\n'
        f'70% CI: ${r70l:,.0f} to ${r70u:,.0f}'
    )
    plt.text(0.02, 0.98, info_text,
             transform=plt.gca().transAxes,
             verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    plt.tight_layout()
    plt.savefig('arima_forecast.png', dpi=150)
    plt.show()

    print("\nModel Performance Metrics:")
    mse = mean_squared_error(monthly_sales, results.fittedvalues)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(monthly_sales, results.fittedvalues)
    print(f"MSE:  {mse:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"MAE:  {mae:.2f}")

    print("\nForecast Ranges for Final Period:")
    print(f"Point Forecast: ${last_forecast:,.2f}")
    print(f"95% CI: ${r95l:,.2f} to ${r95u:,.2f}")
    print(f"80% CI: ${r80l:,.2f} to ${r80u:,.2f}")
    print(f"70% CI: ${r70l:,.2f} to ${r70u:,.2f}")
    print(f"\nInterval Widths as % of Forecast:")
    print(f"95% CI: ±{((r95u - r95l) / 2 / last_forecast * 100):,.1f}%")
    print(f"80% CI: ±{((r80u - r80l) / 2 / last_forecast * 100):,.1f}%")
    print(f"70% CI: ±{((r70u - r70l) / 2 / last_forecast * 100):,.1f}%")

    forecast_df = pd.DataFrame({
        'Forecast': mean_forecast,
        '95% Lower': conf_int_95.iloc[:, 0],
        '95% Upper': conf_int_95.iloc[:, 1],
        '80% Lower': conf_int_80.iloc[:, 0],
        '80% Upper': conf_int_80.iloc[:, 1],
        '70% Lower': conf_int_70.iloc[:, 0],
        '70% Upper': conf_int_70.iloc[:, 1],
    })
    print("\nDetailed Forecast with Confidence Intervals:")
    print(forecast_df)
    return forecast_df
