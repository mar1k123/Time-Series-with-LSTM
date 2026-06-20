# Time Series with LSTM

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![scalecast](https://img.shields.io/badge/scalecast-0.18%2B-orange)](https://github.com/mikekeith52/scalecast)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

5-in-1 LSTM toolkit for time series: forecast, classify, detect anomalies, generate synthetic data, Seq2Seq prediction.

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Installation](#installation)
- [Usage](#usage)
  - [CLI](#cli)
  - [1. Univariate Forecasting](#1-univariate-forecasting)
  - [2. Multivariate Forecasting](#2-multivariate-forecasting)
  - [3. Probabilistic Forecasting](#3-probabilistic-forecasting)
  - [4. Dynamic Probabilistic Forecasting](#4-dynamic-probabilistic-forecasting)
  - [5. Transfer Learning](#5-transfer-learning)
- [Project Structure](#project-structure)
- [Configuration](#configuration)
- [Libraries Used](#libraries-used)
- [License](#license)

---

## Overview

LSTM (Long Short-Term Memory) networks are powerful for time series. This project demonstrates 5 practical applications:

| # | Application | Description |
|---|-------------|-------------|
| 1 | **Univariate** | Predict future values from a single series |
| 2 | **Multivariate** | Use multiple series to improve predictions |
| 3 | **Probabilistic** | Add confidence intervals to forecasts |
| 4 | **Dynamic Probabilistic** | Backtest-based interval calibration |
| 5 | **Transfer Learning** | Apply a trained model to new data |

---

## Features

- ✅ 5 forecasting modes in one toolkit
- ✅ OOP-based modular architecture
- ✅ Automatic hyperparameter tuning with grid search
- ✅ Optimal transformation discovery (detrend, deseason)
- ✅ Confidence intervals (static & dynamic)
- ✅ Transfer learning across time series
- ✅ CLI interface
- ✅ Jupyter notebook with step-by-step examples
- ✅ Unit tests

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/mar1k123/Time-Series-with-LSTM.git
cd Time-Series-with-LSTM
```

### 2. Create a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate    # macOS / Linux
venv\Scripts\activate       # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## Usage

### CLI

```bash
python cli.py univariate --lags 18 --epochs 200
python cli.py multivariate --data data/raw/avocado.csv
python cli.py probabilistic --future 13
python cli.py probabilistic --dynamic --future 13
python cli.py transfer --series CANWSCNDW01STSAM --future 24
```

### 1. Univariate Forecasting

Predict future values using only the series' own history.

```python
from time_series_with_lstm.modeling.predict import run_univariate_forecast

result = run_univariate_forecast(
    y=your_series,
    current_dates=your_dates,
    lags=18,
    units=36,
    epochs=200,
)
```

### 2. Multivariate Forecasting

Add exogenous variables to improve predictions.

```python
from time_series_with_lstm.modeling.predict import run_multivariate_forecast

result = run_multivariate_forecast(
    y=target_series,
    current_dates=dates,
    exogenous={"price": (price_series, 13)},
)
```

### 3. Probabilistic Forecasting

Forecast with 90% confidence intervals.

```python
from time_series_with_lstm.modeling.predict import run_probabilistic_forecast

result = run_probabilistic_forecast(
    y=your_series,
    current_dates=dates,
    future_dates=13,
)
```

### 4. Dynamic Probabilistic Forecasting

Backtest-based interval calibration for more realistic uncertainty.

```python
result = run_probabilistic_forecast(
    y=your_series,
    current_dates=dates,
    future_dates=13,
    dynamic=True,
)
```

### 5. Transfer Learning

Apply a trained US housing model to Canadian housing data.

```python
from time_series_with_lstm.modeling.predict import run_transfer_learning

result = run_transfer_learning(
    y_new=canada_series,
    current_dates_new=canada_dates,
    source_forecaster=trained_us_model,
    transformer=transformer,
    reverter=reverter,
)
```

---

## Project Structure

```
├── LICENSE            <- Open-source license if one is chosen
├── Makefile           <- Makefile with convenience commands like `make data` or `make train`
├── README.md          <- The top-level README for developers using this project.
├── cli.py             <- Command-line interface for all 5 forecasting modes
│
├── data
│   ├── external       <- Data from third party sources.
│   ├── interim        <- Intermediate data that has been transformed.
│   ├── processed      <- The final, canonical data sets for modeling.
│   └── raw            <- The original, immutable data dump.
│
├── docs               <- A default mkdocs project; see www.mkdocs.org for details
│
├── models             <- Trained and serialized models, model predictions, or model summaries
│
├── notebooks          <- Jupyter notebooks. Naming convention is a number (for ordering),
│                         the creator's initials, and a short `-` delimited description, e.g.
│                         `1.0-jqp-initial-data-exploration`.
│
├── pyproject.toml     <- Project configuration file with package metadata for 
│                         time_series_with_lstm and configuration for tools like black
│
├── references         <- Data dictionaries, manuals, and all other explanatory materials.
│
├── reports            <- Generated analysis as HTML, PDF, LaTeX, etc.
│   └── figures        <- Generated graphics and figures to be used in reporting
│
├── requirements.txt   <- The requirements file for reproducing the analysis environment, e.g.
│                         generated with `pip freeze > requirements.txt`
│
├── setup.cfg          <- Configuration file for flake8
│
├── tests              <- Unit tests
│   └── test_data.py   <- Tests for data, features, and models
│
└── time_series_with_lstm   <- Source code for use in this project.
    │
    ├── __init__.py             <- Makes time_series_with_lstm a Python module
    │
    ├── config.py               <- Store useful variables and configuration
    │
    ├── dataset.py              <- Scripts to download or generate data
    │
    ├── features.py             <- Code to create features for modeling
    │
    ├── modeling                
    │   ├── __init__.py 
    │   ├── predict.py          <- Code to run model inference with trained models          
    │   └── train.py            <- Code to train models
    │
    └── plots.py                <- Code to create visualizations
```

---

## Configuration

Settings in `time_series_with_lstm/config.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `TEST_LENGTH` | 13 | Test set size |
| `FUTURE_DATES` | 13 | Forecast horizon |
| `SEASONAL_PERIOD` | 52 | One seasonal cycle |
| `DEFAULT_LAGS` | 18 | AR lags for univariate |
| `DEFAULT_UNITS` | 36 | LSTM hidden units |
| `CV_FOLDS` | 3 | Cross-validation folds |
| `CONFIDENCE_ALPHA` | 0.1 | 90% intervals |

---

## Libraries Used

| Library | Purpose |
|---------|---------|
| `scalecast` | Forecasting framework |
| `pandas` | Data manipulation |
| `numpy` | Numerical operations |
| `matplotlib` | Visualization |
| `scikit-learn` | Metrics, preprocessing |
| `pandas-datareader` | FRED data loading |

---

## License

MIT License. See [LICENSE](LICENSE).