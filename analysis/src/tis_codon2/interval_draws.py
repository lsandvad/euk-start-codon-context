"""Helpers for posterior draw matrices used by bayesplot interval figures."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def write_draw_matrix(path: Path, columns: dict[str, np.ndarray]) -> None:
    """Write named posterior draw vectors as one CSV matrix.

    Parameters
    ----------
    path
        Output CSV path.
    columns
        Mapping from plotted parameter label to a one-dimensional draw vector.

    Output
    ------
    A CSV file with one posterior draw per row and one plotted parameter per
    column. All vectors must have the same length.
    """
    n_rows = {np.asarray(values).shape[0] for values in columns.values()}
    if len(n_rows) != 1:
        raise ValueError(f"Columns have inconsistent draw counts for {path}: {n_rows}")
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(
        {name: np.asarray(values, dtype=float).reshape(-1) for name, values in columns.items()}
    )
    frame.to_csv(path, index=False)
