"""Training and forecasting pipelines for all 5 LSTM applications."""

from typing import Optional, Dict, Any, List
from scalecast import Forecaster, Pipeline
from scalecast.util import find_optimal_transformation

from time_series_with_lstm.config import (
    TEST_LENGTH,
    VALIDATION_LENGTH,
    FUTURE_DATES,
    METRICS,
    SEASONAL_PERIOD,
    RNN_GRID_CONFIG,
    CV_FOLDS,
    CV_TEST_LENGTH,
    CONFIDENCE_ALPHA,
)
from time_series_with_lstm.features import gen_rnn_grid, get_early_stopping


class LSTMUnivariateForecaster:
    """
    Univariate time series forecasting with LSTM.
    Uses a single series to predict its own future values.
    """

    def __init__(
        self,
        y,
        current_dates,
        test_length: int = TEST_LENGTH,
        validation_length: int = VALIDATION_LENGTH,
        future_dates: int = FUTURE_DATES,
        metrics: List[str] = None,
        lags: int = 18,
        units: int = 36,
        activation: str = "tanh",
        epochs: int = 200,
    ):
        self.metrics = metrics or METRICS
        self.lags = lags
        self.units = units
        self.activation = activation
        self.epochs = epochs

        self.forecaster = Forecaster(
            y=y,
            current_dates=current_dates,
            test_length=test_length,
            validation_length=validation_length,
            future_dates=future_dates,
            metrics=self.metrics,
        )
        self.transformer = None
        self.reverter = None
        self.pipeline = None

    def find_optimal_transform(self, **kwargs) -> tuple:
        """
        Find the best detrending/deseasonalizing transformation.

        Returns:
            Tuple of (transformer, reverter).
        """
        self.transformer, self.reverter = find_optimal_transformation(
            self.forecaster,
            set_aside_test_set=True,
            return_train_only=True,
            verbose=True,
            m=kwargs.get("m", SEASONAL_PERIOD),
            **kwargs,
        )
        return self.transformer, self.reverter

    def train(self, call_me: str = "lstm_univariate") -> "Forecaster":
        """
        Train the LSTM model and return fitted Forecaster.

        Args:
            call_me: Name for this model.

        Returns:
            Fitted Forecaster object.
        """
        self.forecaster.set_estimator("rnn")
        self.forecaster.manual_forecast(
            lags=self.lags,
            layers_struct=[
                ("LSTM", {"units": self.units, "activation": self.activation}),
            ],
            epochs=self.epochs,
            call_me=call_me,
        )
        return self.forecaster

    def run_pipeline(self) -> "Forecaster":
        """
        Run the full transform → forecast → revert pipeline.

        Returns:
            Fitted Forecaster with predictions.
        """
        self.pipeline = Pipeline(
            steps=[
                ("Transform", self.transformer),
                ("Forecast", self.train),
                ("Revert", self.reverter),
            ]
        )
        return self.pipeline.fit_predict(self.forecaster)


class LSTMMultivariateForecaster:
    """
    Multivariate time series forecasting with LSTM.
    Uses multiple series to predict the main target.
    """

    def __init__(
        self,
        y,
        current_dates,
        future_dates: int = FUTURE_DATES,
        metrics: List[str] = None,
    ):
        self.metrics = metrics or METRICS
        self.future_dates = future_dates

        self.forecaster = Forecaster(
            y=y,
            current_dates=current_dates,
            future_dates=future_dates,
            metrics=self.metrics,
        )
        self.transformer = None
        self.reverter = None
        self.rnn_grid = None

    def add_series(self, series, name: str, lags: int = 13) -> None:
        """
        Add an exogenous series with lags.

        Args:
            series: Additional time series.
            name: Name for this series.
            lags: Number of lagged terms.
        """
        self.forecaster.add_series(series, called=name)
        self.forecaster.add_lagged_terms(name, lags=lags, drop=True)

    def set_grid(self, grid_config: Optional[Dict] = None) -> Dict:
        """
        Set up hyperparameter grid for tuning.

        Args:
            grid_config: Custom grid configuration.

        Returns:
            Grid dictionary.
        """
        config = grid_config or RNN_GRID_CONFIG
        callbacks = get_early_stopping()
        self.rnn_grid = gen_rnn_grid(callbacks=callbacks, **config)
        return self.rnn_grid

    def tune_and_forecast(self, call_me: str = "lstm_multivariate") -> "Forecaster":
        """
        Tune hyperparameters and produce forecasts.

        Args:
            call_me: Name for this model.

        Returns:
            Fitted Forecaster.
        """
        self.forecaster.add_ar_terms(13)
        self.forecaster.set_estimator("rnn")
        self.forecaster.ingest_grid(self.rnn_grid)
        self.forecaster.tune()
        self.forecaster.auto_forecast(call_me=call_me)
        return self.forecaster

    def naive_benchmark(self) -> "Forecaster":
        """Produce a naive forecast for comparison."""
        self.forecaster.set_estimator("naive")
        self.forecaster.manual_forecast()
        return self.forecaster


class LSTMProbabilisticForecaster:
    """
    Probabilistic forecasting with LSTM.
    Produces predictions with confidence intervals.
    """

    def __init__(
        self,
        y,
        current_dates,
        future_dates: int = FUTURE_DATES,
        metrics: List[str] = None,
    ):
        self.metrics = metrics or METRICS
        self.forecaster = Forecaster(
            y=y,
            current_dates=current_dates,
            future_dates=future_dates,
            metrics=self.metrics,
        )
        self.transformer = None
        self.reverter = None
        self.best_params = None

    def find_optimal_transform(self, estimator: str = "lstm", epochs: int = 10, **kwargs) -> tuple:
        """
        Find optimal transformation with estimator check.

        Args:
            estimator: Estimator type for test.
            epochs: Epochs for transformation test.

        Returns:
            Tuple of (transformer, reverter).
        """
        self.transformer, self.reverter = find_optimal_transformation(
            self.forecaster,
            estimator=estimator,
            epochs=epochs,
            set_aside_test_set=True,
            return_train_only=True,
            verbose=True,
            m=kwargs.get("m", SEASONAL_PERIOD),
            **kwargs,
        )
        return self.transformer, self.reverter

    def create_large_grid(self) -> Dict:
        """Create a large hyperparameter grid for probabilistic forecasting."""
        callbacks = get_early_stopping()
        self.rnn_grid = gen_rnn_grid(
            layer_tries=100,
            min_layer_size=1,
            max_layer_size=5,
            units_pool=[100],
            epochs=[100],
            dropout_pool=[0, 0.05],
            validation_split=0.2,
            callbacks=callbacks,
            random_seed=20,
        )
        return self.rnn_grid

    def train(self, grid: Dict, limit_size: int = 10) -> "Forecaster":
        """
        Train with cross-validation and auto feature selection.

        Args:
            grid: Hyperparameter grid.
            limit_size: Max grid combinations to try.

        Returns:
            Fitted Forecaster.
        """
        self.forecaster.auto_Xvar_select(
            try_trend=False,
            try_seasonalities=False,
            max_ar=100,
        )
        self.forecaster.set_estimator("rnn")
        self.forecaster.ingest_grid(grid)
        self.forecaster.limit_grid_size(limit_size)
        self.forecaster.cross_validate(k=CV_FOLDS, test_length=CV_TEST_LENGTH)
        self.forecaster.auto_forecast()
        self.best_params = self.forecaster.best_params
        return self.forecaster

    def run_pipeline(self, grid: Dict) -> "Forecaster":
        """
        Run full probabilistic pipeline.

        Args:
            grid: Hyperparameter grid.

        Returns:
            Fitted Forecaster with intervals.
        """
        pipeline = Pipeline(
            steps=[
                ("Transform", self.transformer),
                ("Forecast", lambda f: self.train(f, grid)),
                ("Revert", self.reverter),
            ]
        )
        return pipeline.fit_predict(self.forecaster, grid=self.rnn_grid)


class LSTMDynamicProbabilisticForecaster(LSTMProbabilisticForecaster):
    """
    Dynamic probabilistic forecasting with backtest-based residual intervals.
    """

    def backtest_residuals(self, pipeline: "Pipeline", alpha: float = None) -> tuple:
        """
        Run backtesting to compute residual matrix.

        Args:
            pipeline: Fitted pipeline.
            alpha: Significance level for intervals.

        Returns:
            Tuple of (backtest_results, backtest_resid_matrix).
        """
        from scalecast.util import backtest_for_resid_matrix, get_backtest_resid_matrix

        alpha = alpha or CONFIDENCE_ALPHA
        backtest_results = backtest_for_resid_matrix(
            self.forecaster,
            pipeline=pipeline,
            alpha=alpha,
            jump_back=12,
            params=self.best_params,
        )
        backtest_resid_matrix = get_backtest_resid_matrix(backtest_results)
        return backtest_results, backtest_resid_matrix

    def apply_dynamic_intervals(self, backtest_resid_matrix, alpha: float = None) -> "Forecaster":
        """
        Overwrite forecast intervals using backtest residual matrix.

        Args:
            backtest_resid_matrix: Matrix from backtesting.
            alpha: Significance level.

        Returns:
            Forecaster with updated intervals.
        """
        from scalecast.util import overwrite_forecast_intervals

        alpha = alpha or CONFIDENCE_ALPHA
        overwrite_forecast_intervals(
            self.forecaster,
            backtest_resid_matrix=backtest_resid_matrix,
            alpha=alpha,
        )
        return self.forecaster


class LSTMTransferLearner:
    """
    Transfer learning for time series.
    Applies a trained model from one series to another.
    """

    def __init__(
        self,
        y,
        current_dates,
        future_dates: int = 24,
    ):
        self.forecaster = Forecaster(
            y=y,
            current_dates=current_dates,
            future_dates=future_dates,
        )
        self.transformer = None
        self.reverter = None

    def set_transformer(self, transformer, reverter) -> None:
        """
        Set the transformer and reverter from a source model.

        Args:
            transformer: Fitted transformer.
            reverter: Fitted reverter.
        """
        self.transformer = transformer
        self.reverter = reverter

    def transfer_forecast(self, transfer_from: "Forecaster") -> "Forecaster":
        """
        Apply transfer learning from a source Forecaster.

        Args:
            transfer_from: Source Forecaster with trained model.

        Returns:
            Fitted Forecaster with transferred model.
        """
        from scalecast.util import infer_apply_Xvar_selection

        self.forecaster = infer_apply_Xvar_selection(
            infer_from=transfer_from, apply_to=self.forecaster
        )
        self.forecaster.transfer_predict(
            transfer_from=transfer_from, model="rnn", model_type="tf"
        )
        return self.forecaster

    def run_pipeline(self, transfer_from: "Forecaster") -> "Forecaster":
        """
        Run transfer learning pipeline.

        Args:
            transfer_from: Source Forecaster.

        Returns:
            Fitted Forecaster.
        """
        pipeline = Pipeline(
            steps=[
                ("Transform", self.transformer),
                ("Transfer Forecast", lambda f: self.transfer_forecast(f, transfer_from)),
                ("Revert", self.reverter),
            ]
        )
        return pipeline.fit_predict(self.forecaster, transfer_from=transfer_from)