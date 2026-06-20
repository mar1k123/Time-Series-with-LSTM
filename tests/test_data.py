"""
Test suite for Time Series LSTM project.
Validates data loading, feature engineering, and model pipelines.
"""

import sys
import os
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd
import numpy as np

from time_series_with_lstm.config import (
    TEST_LENGTH,
    VALIDATION_LENGTH,
    FUTURE_DATES,
    METRICS,
    SEASONAL_PERIOD,
)
from time_series_with_lstm.dataset import load_csv, extract_series, aggregate_by_date
from time_series_with_lstm.features import gen_rnn_grid


# ===========================================================================
# 1. Configuration Tests
# ===========================================================================
class TestConfiguration(unittest.TestCase):
    """Test that configuration values are valid."""

    def test_test_length_positive(self):
        self.assertGreater(TEST_LENGTH, 0)

    def test_validation_length_positive(self):
        self.assertGreater(VALIDATION_LENGTH, 0)

    def test_future_dates_positive(self):
        self.assertGreater(FUTURE_DATES, 0)

    def test_metrics_is_list(self):
        self.assertIsInstance(METRICS, list)
        self.assertIn("rmse", METRICS)

    def test_seasonal_period_positive(self):
        self.assertGreater(SEASONAL_PERIOD, 0)


# ===========================================================================
# 2. Data Pipeline Tests
# ===========================================================================
class TestDataPipeline(unittest.TestCase):
    """Test data loading utilities."""

    def setUp(self):
        self.df = pd.DataFrame({
            "Date": pd.date_range("2020-01-01", periods=100),
            "Value": np.random.randn(100).cumsum() + 100,
        })

    def test_extract_series_by_name(self):
        series = extract_series(self.df, column="Value")
        self.assertEqual(len(series), 100)

    def test_extract_series_default(self):
        df_single = self.df[["Value"]]
        series = extract_series(df_single)
        self.assertEqual(len(series), 100)

    def test_aggregate_by_date(self):
        df = pd.DataFrame({
            "Date": ["2020-01-01", "2020-01-01", "2020-01-02"],
            "Sales": [10, 20, 30],
        })
        result = aggregate_by_date(df, "Date", "Sales", "sum")
        self.assertEqual(result.loc["2020-01-01"], 30)
        self.assertEqual(result.loc["2020-01-02"], 30)


# ===========================================================================
# 3. Feature Engineering Tests
# ===========================================================================
class TestFeatures(unittest.TestCase):
    """Test feature engineering utilities."""

    def test_gen_rnn_grid_default(self):
        grid = gen_rnn_grid(
            layer_tries=3,
            min_layer_size=1,
            max_layer_size=2,
            units_pool=[50],
            epochs=[10],
            dropout_pool=[0],
            random_seed=42,
        )
        self.assertIsNotNone(grid)

    def test_gen_rnn_grid_with_callbacks(self):
        try:
            from tensorflow.keras.callbacks import EarlyStopping
            es = EarlyStopping(monitor="val_loss", patience=2)
        except ImportError:
            es = None

        grid = gen_rnn_grid(
            layer_tries=2,
            units_pool=[32],
            epochs=[5],
            callbacks=es,
        )
        self.assertIsNotNone(grid)


# ===========================================================================
# 4. Model Instantiation Tests
# ===========================================================================
class TestModelInstantiation(unittest.TestCase):
    """Test that model classes can be instantiated."""

    def setUp(self):
        self.y = pd.Series(
            np.random.randn(100).cumsum() + 50,
            index=pd.date_range("2020-01-01", periods=100),
        )
        self.dates = self.y.index

    def test_univariate_forecaster_init(self):
        from time_series_with_lstm.modeling.train import LSTMUnivariateForecaster
        model = LSTMUnivariateForecaster(
            y=self.y,
            current_dates=self.dates,
            lags=5,
            units=16,
            epochs=2,
        )
        self.assertIsNotNone(model.forecaster)

    def test_multivariate_forecaster_init(self):
        from time_series_with_lstm.modeling.train import LSTMMultivariateForecaster
        model = LSTMMultivariateForecaster(
            y=self.y,
            current_dates=self.dates,
        )
        self.assertIsNotNone(model.forecaster)

    def test_probabilistic_forecaster_init(self):
        from time_series_with_lstm.modeling.train import LSTMProbabilisticForecaster
        model = LSTMProbabilisticForecaster(
            y=self.y,
            current_dates=self.dates,
        )
        self.assertIsNotNone(model.forecaster)

    def test_dynamic_forecaster_init(self):
        from time_series_with_lstm.modeling.train import LSTMDynamicProbabilisticForecaster
        model = LSTMDynamicProbabilisticForecaster(
            y=self.y,
            current_dates=self.dates,
        )
        self.assertIsNotNone(model.forecaster)

    def test_transfer_learner_init(self):
        from time_series_with_lstm.modeling.train import LSTMTransferLearner
        model = LSTMTransferLearner(
            y=self.y,
            current_dates=self.dates,
        )
        self.assertIsNotNone(model.forecaster)


# ===========================================================================
# Main
# ===========================================================================
if __name__ == "__main__":
    unittest.main(verbosity=2)