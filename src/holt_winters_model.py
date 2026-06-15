import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_squared_error, mean_absolute_error


def _build_specifications(monthly_sales: pd.Series) -> list:
    common_fit_kwargs = dict(
        smoothing_level=0.2,
        smoothing_trend=0.1,
        smoothing_seasonal=0.1,
        damping_trend=0.98,
        optimized=False,
    )
    return [
        {
            'name': 'Fixed Parameters',
            'model': ExponentialSmoothing(
                monthly_sales, seasonal_periods=12,
                trend='add', seasonal='add', damped_trend=True,
            ).fit(**common_fit_kwargs),
        },
        {
            'name': 'Multiplicative Seasonal',
            'model': ExponentialSmoothing(
                monthly_sales, seasonal_periods=12,
                trend='add', seasonal='mul', damped_trend=True,
            ).fit(**common_fit_kwargs),
        },
        {
            'name': 'Multiplicative Trend',
            'model': ExponentialSmoothing(
                monthly_sales, seasonal_periods=12,
                trend='mul', seasonal='add', damped_trend=True,
            ).fit(**common_fit_kwargs),
        },
    ]


def fit_and_compare(monthly_sales: pd.Series) -> pd.DataFrame:
    specifications = _build_specifications(monthly_sales)

    results = []
    for spec in specifications:
        hw = spec['model']
        rmse = np.sqrt(mean_squared_error(monthly_sales, hw.fittedvalues))
        mae = mean_absolute_error(monthly_sales, hw.fittedvalues)
        results.append({'name': spec['name'], 'rmse': rmse, 'mae': mae, 'model': hw})

    best = min(results, key=lambda x: x['rmse'])
    hw_model = best['model']
    hw_forecast = hw_model.forecast(12)
    residuals = monthly_sales - hw_model.fittedvalues

    # --- Visualization ---
    plt.figure(figsize=(15, 12))

    plt.subplot(3, 1, 1)
    plt.plot(monthly_sales.index, monthly_sales, label='Historical Data', color='blue')
    for r in results:
        plt.plot(r['model'].fittedvalues.index, r['model'].fittedvalues,
                 label=f"{r['name']} Fitted", alpha=0.5)
    plt.title('Model Comparison')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(3, 1, 2)
    plt.plot(monthly_sales.index, monthly_sales, label='Historical Data', color='blue')
    plt.plot(hw_forecast.index, hw_forecast,
             label=f'Forecast ({best["name"]})', color='green', linestyle='--')
    plt.title(f'Best Model Forecast: {best["name"]}')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(3, 1, 3)
    plt.plot(monthly_sales.index, residuals, label='Residuals', color='gray')
    plt.axhline(y=0, color='r', linestyle='-', alpha=0.3)
    plt.title('Best Model Residuals')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('holt_winters_comparison.png', dpi=150)
    plt.show()

    # --- Print results ---
    print("\nModel Comparison:")
    for r in results:
        print(f"\n{r['name']}:")
        print(f"  RMSE: ${r['rmse']:.2f}")
        print(f"  MAE:  ${r['mae']:.2f}")

    print(f"\nBest Model: {best['name']}")
    print(f"Best RMSE:  ${best['rmse']:.2f}")

    print("\nBest Model Parameters:")
    p = hw_model.params
    print(f"  Smoothing level (α): {p['smoothing_level']:.3f}")
    print(f"  Trend smoothing (β): {p['smoothing_trend']:.3f}")
    print(f"  Seasonal smoothing (γ): {p['smoothing_seasonal']:.3f}")
    print(f"  Damping parameter (φ): {p['damping_trend']:.3f}")

    final_results = pd.DataFrame({
        'Actual': monthly_sales,
        'Fitted': hw_model.fittedvalues,
        'Residuals': residuals,
    })
    return final_results
