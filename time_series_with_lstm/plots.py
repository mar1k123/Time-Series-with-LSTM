"""Visualization utilities for Time Series LSTM project."""

import matplotlib.pyplot as plt
from typing import Optional


def plot_forecast(f, ci: bool = False, title: Optional[str] = None):
    """
    Plot forecast results.

    Args:
        f: Forecaster object with results.
        ci: Whether to show confidence intervals.
        title: Plot title.
    """
    f.plot(ci=ci)
    if title:
        plt.title(title)
    plt.show()


def plot_test_set(f, order_by: str = "TestSetRMSE"):
    """
    Plot test set comparison ordered by a metric.

    Args:
        f: Forecaster object with results.
        order_by: Metric to sort by.
    """
    f.plot_test_set(order_by=order_by)
    plt.show()


def plot_losses(history: dict, title: str = "Training Loss"):
    """
    Plot training and validation loss.

    Args:
        history: Dictionary with 'loss' and 'val_loss' keys.
        title: Plot title.
    """
    plt.figure(figsize=(10, 5))
    plt.plot(history.get("loss", []), label="Training Loss")
    plt.plot(history.get("val_loss", []), label="Validation Loss")
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.show()