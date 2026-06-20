"""Inference and prediction utilities for Time Series LSTM project."""

from typing import Optional, Dict, Any
import matplotlib.pyplot as plt

from time_series_with_lstm.modeling.train import (
    LSTMUnivariateForecaster,
    LSTMMultivariateForecaster,
    LSTMProbabilisticForecaster,
    LSTMDynamicProbabilisticForecaster,
    LSTMTransferLearner,
)
from time_series_with_lstm.plots import plot_forecast, plot_test_set


def run_univariate_forecast(
    y,
    current_dates,
    lags: int = 18,
    units: int = 36,
    epochs: int = 200,
) -> "Forecaster":
    """
    Run a complete univariate forecast pipeline.

    Args:
        y: Target time series.
        current_dates: Corresponding dates.
        lags: Number of lagged values.
        units: LSTM units.
        epochs: Training epochs.

    Returns:
        Fitted Forecaster with predictions.
    """
    model = LSTMUnivariateForecaster(
        y=y,
        current_dates=current_dates,
        lags=lags,
        units=units,
        epochs=epochs,
    )
    model.find_optimal_transform()
    result = model.run_pipeline()
    plot_forecast(result)
    return result


def run_multivariate_forecast(
    y,
    current_dates,
    exogenous: Dict[str, tuple] = None,
) -> "Forecaster":
    """
    Run a complete multivariate forecast pipeline.

    Args:
        y: Target time series.
        current_dates: Corresponding dates.
        exogenous: Dict of {name: (series, lags)} for exogenous variables.

    Returns:
        Fitted Forecaster with predictions.
    """
    model = LSTMMultivariateForecaster(y=y, current_dates=current_dates)

    if exogenous:
        for name, (series, lags) in exogenous.items():
            model.add_series(series, name=name, lags=lags)

    model.set_grid()
    result = model.tune_and_forecast()

    # Also run naive benchmark
    model.naive_benchmark()

    plot_test_set(result, order_by="TestSetRMSE")
    return result


def run_probabilistic_forecast(
    y,
    current_dates,
    future_dates: int = 13,
    dynamic: bool = False,
) -> "Forecaster":
    """
    Run a complete probabilistic forecast pipeline.

    Args:
        y: Target time series.
        current_dates: Corresponding dates.
        future_dates: Number of periods to forecast.
        dynamic: If True, use dynamic backtest-based intervals.

    Returns:
        Fitted Forecaster with confidence intervals.
    """
    if dynamic:
        model = LSTMDynamicProbabilisticForecaster(
            y=y, current_dates=current_dates, future_dates=future_dates
        )
    else:
        model = LSTMProbabilisticForecaster(
            y=y, current_dates=current_dates, future_dates=future_dates
        )

    model.find_optimal_transform()
    grid = model.create_large_grid()
    result = model.run_pipeline(grid)

    if dynamic:
        pipeline = model.pipeline if hasattr(model, 'pipeline') else None
        if pipeline:
            _, backtest_matrix = model.backtest_residuals(pipeline)
            model.apply_dynamic_intervals(backtest_matrix)

    plot_forecast(result, ci=True)
    return result


def run_transfer_learning(
    y_new,
    current_dates_new,
    source_forecaster: "Forecaster",
    transformer,
    reverter,
    future_dates: int = 24,
) -> "Forecaster":
    """
    Run transfer learning from a source forecaster to new data.

    Args:
        y_new: New target time series.
        current_dates_new: Corresponding dates for new series.
        source_forecaster: Trained Forecaster to transfer from.
        transformer: Fitted transformer from source.
        reverter: Fitted reverter from source.
        future_dates: Forecast horizon for new series.

    Returns:
        Fitted Forecaster with transferred model.
    """
    model = LSTMTransferLearner(
        y=y_new,
        current_dates=current_dates_new,
        future_dates=future_dates,
    )
    model.set_transformer(transformer, reverter)
    result = model.run_pipeline(transfer_from=source_forecaster)

    plot_forecast(result)
    return result