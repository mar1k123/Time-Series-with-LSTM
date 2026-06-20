"""Feature engineering and transformation utilities for Time Series LSTM project."""

from typing import List, Dict, Optional, Any
from scalecast.util import find_optimal_transformation


def build_transformer(
    detrend_kwargs: Optional[List[Dict[str, Any]]] = None,
    m: int = 52,
) -> tuple:
    """
    Create a Transformer object for detrending and deseasonalizing.

    Args:
        detrend_kwargs: List of kwargs for detrend methods.
        m: Seasonal period.

    Returns:
        Tuple of (transformer, reverter).
    """
    if detrend_kwargs is None:
        detrend_kwargs = [
            {"loess": True},
            {"poly_order": 1},
            {"ln_trend": True},
        ]

    transformer, reverter = find_optimal_transformation(
        detrend_kwargs=detrend_kwargs,
        m=m,
    )
    return transformer, reverter


def gen_rnn_grid(
    layer_tries: int = 10,
    min_layer_size: int = 1,
    max_layer_size: int = 5,
    units_pool: List[int] = None,
    epochs: List[int] = None,
    dropout_pool: List[float] = None,
    validation_split: float = 0.2,
    callbacks: Any = None,
    random_seed: int = 20,
) -> Dict:
    """
    Generate a hyperparameter grid for RNN tuning.

    Args:
        layer_tries: Number of layer configurations to try.
        min_layer_size: Minimum number of layers.
        max_layer_size: Maximum number of layers.
        units_pool: Pool of unit counts to sample from.
        epochs: List of epoch counts to try.
        dropout_pool: Pool of dropout rates.
        validation_split: Fraction of data for validation.
        callbacks: Keras callbacks (e.g., EarlyStopping).
        random_seed: Random seed for reproducibility.

    Returns:
        Dictionary with grid configuration.
    """
    if units_pool is None:
        units_pool = [100]
    if epochs is None:
        epochs = [50, 100]
    if dropout_pool is None:
        dropout_pool = [0, 0.05]

    from scalecast import GridGenerator

    grid = GridGenerator.gen_rnn_grid(
        layer_tries=layer_tries,
        min_layer_size=min_layer_size,
        max_layer_size=max_layer_size,
        units_pool=units_pool,
        epochs=epochs,
        dropout_pool=dropout_pool,
        validation_split=validation_split,
        callbacks=callbacks,
        random_seed=random_seed,
    )
    return grid


def get_early_stopping(monitor: str = "val_loss", patience: int = 3) -> Any:
    """
    Create an EarlyStopping callback for Keras.
    Will be used when running grid search with callbacks.
    """
    # TODO: Install tensorflow or keras to enable this
    # from tensorflow.keras.callbacks import EarlyStopping
    # return EarlyStopping(monitor=monitor, patience=patience)
    raise NotImplementedError("Install tensorflow to use EarlyStopping callbacks")