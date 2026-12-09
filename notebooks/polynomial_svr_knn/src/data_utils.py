"""Data loading and the shared 80:20 train/test split."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import DATA_PATH, FEATURE_COLUMNS, RANDOM_STATE, TARGETS, TEST_SIZE


def load_raw_data(path=DATA_PATH) -> pd.DataFrame:
    """Load ENB2012_data.xlsx (768 rows: X1..X8, Y1, Y2)."""
    df = pd.read_excel(path)
    expected = FEATURE_COLUMNS + list(TARGETS.values())
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {missing}")
    return df[expected].copy()


def get_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return the shared feature matrix. Neither Y1 nor Y2 is ever included."""
    X = df[FEATURE_COLUMNS].copy()
    assert not set(X.columns) & set(TARGETS.values()), "Target leakage in X"
    return X


def split_data(df: pd.DataFrame):
    """Shared 80:20 split with random_state=42.

    The split is computed once from X alone, then both targets are indexed with
    the same train/test row indices, so the heating and cooling models see
    exactly the same rows. ``train_test_split(X, y, test_size=0.2,
    random_state=42)`` gives the identical partition for any y of equal length.

    Returns
    -------
    X_train, X_test, y_train, y_test
        ``y_train`` / ``y_test`` are dicts keyed by "heating" / "cooling".
    """
    X = get_features(df)
    X_train, X_test = train_test_split(
        X, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    y_train = {k: df.loc[X_train.index, col] for k, col in TARGETS.items()}
    y_test = {k: df.loc[X_test.index, col] for k, col in TARGETS.items()}

    # Sanity check: sklearn's own split of (X, y) yields the same rows.
    for key, col in TARGETS.items():
        _, Xt, _, _ = train_test_split(
            X, df[col], test_size=TEST_SIZE, random_state=RANDOM_STATE
        )
        assert np.array_equal(Xt.index.values, X_test.index.values)
    return X_train, X_test, y_train, y_test


def split_index_table(X_train: pd.DataFrame, X_test: pd.DataFrame) -> pd.DataFrame:
    """Row indices of the split, so teammates can verify identical partitions."""
    return pd.concat(
        [
            pd.DataFrame({"row_index": X_train.index, "set": "train"}),
            pd.DataFrame({"row_index": X_test.index, "set": "test"}),
        ],
        ignore_index=True,
    )
