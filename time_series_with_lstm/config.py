"""Configuration and global settings for Time Series LSTM project."""

import torch

# Device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Paths
DATA_PATH = "data/raw"
PROCESSED_DATA_PATH = "data/processed"
MODEL_PATH = "models"

# Forecasting defaults
TEST_LENGTH = 13
VALIDATION_LENGTH = 13
FUTURE_DATES = 13
METRICS = ["rmse", "r2"]

# LSTM defaults
DEFAULT_LAGS = 18
DEFAULT_UNITS = 36
DEFAULT_EPOCHS = 200
DEFAULT_ACTIVATION = "tanh"
DEFAULT_DROPOUT = 0.0

# RNN Grid Search
RNN_GRID_CONFIG = {
    "layer_tries": 10,
    "min_layer_size": 1,
    "max_layer_size": 5,
    "units_pool": [100],
    "epochs": [50, 100],
    "dropout_pool": [0, 0.05],
    "validation_split": 0.2,
    "random_seed": 20,
}

# Early stopping
EARLY_STOPPING_PATIENCE = 3
EARLY_STOPPING_MONITOR = "val_loss"

# Cross-validation
CV_FOLDS = 3
CV_TEST_LENGTH = 24

# Probabilistic forecasting
CONFIDENCE_ALPHA = 0.1  # 90% intervals

# Seasonality
SEASONAL_PERIOD = 52

# Transfer learning
TRANSFER_MODEL = "rnn"
TRANSFER_MODEL_TYPE = "tf"
