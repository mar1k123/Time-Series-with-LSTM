"""Data loading and preparation for Time Series LSTM project."""

import pandas as pd
import pandas_datareader.data as pdr
from typing import Optional, Tuple

from time_series_with_lstm.config import DATA_PATH


def load_csv(filepath: str, **kwargs) -> pd.DataFrame:
    """
    Load a CSV file into a DataFrame.

    Args:
        filepath: Path to the CSV file.
        **kwargs: Additional arguments for pd.read_csv.

    Returns:
        Loaded DataFrame.
    """
    return pd.read_csv(filepath, **kwargs)


def load_fred(series_id: str, start: str, end: str) -> pd.DataFrame:
    """
    Load economic data from FRED (Federal Reserve Economic Data).

    Args:
        series_id: FRED series identifier (e.g., 'CANWSCNDW01STSAM').
        start: Start date in 'YYYY-MM-DD' format.
        end: End date in 'YYYY-MM-DD' format.

    Returns:
        DataFrame with the requested series.
    """
    df = pdr.get_data_fred(series_id, start=start, end=end)
    return df


def extract_series(df: pd.DataFrame, column: Optional[str] = None) -> pd.Series:
    """
    Extract a time series from a DataFrame.

    Args:
        df: Source DataFrame.
        column: Column name. If None, uses the first column.

    Returns:
        pandas Series.
    """
    if column:
        return df[column]
    return df.iloc[:, 0]


def aggregate_by_date(df: pd.DataFrame, date_column: str, agg_column: str, agg_func: str = "sum") -> pd.Series:
    """
    Aggregate data by date.

    Args:
        df: Source DataFrame.
        date_column: Name of the date column.
        agg_column: Name of the column to aggregate.
        agg_func: Aggregation function ('sum', 'mean', etc.).

    Returns:
        Aggregated Series with DatetimeIndex.
    """
    return df.groupby(date_column)[agg_column].agg(agg_func)