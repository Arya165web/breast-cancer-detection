"""Data quality checks, stratified splitting and feature scaling."""

from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import config

Splits = Tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame,
    pd.Series, pd.Series, pd.Series,
]


def check_missing_values(X: pd.DataFrame) -> pd.Series:
    """Return the number of missing values in each feature column."""
    return X.isna().sum()


def class_distribution(y: pd.Series) -> pd.DataFrame:
    """Return the count and percentage of each class, labelled by name."""
    counts = y.value_counts().sort_index()
    return pd.DataFrame(
        {
            "count": counts.values,
            "percent": (counts / len(y) * 100).round(1).values,
        },
        index=[config.LABEL_NAMES[label] for label in counts.index],
    )


def split_data(X: pd.DataFrame, y: pd.Series) -> Splits:
    """Split the data into stratified train, validation and test sets.

    The test set is separated first so that it never influences model
    fitting, tuning or threshold selection. The validation set is then
    taken from the remainder. Sizes come from ``config.TEST_SIZE`` and
    ``config.VAL_SIZE``; the rest is the training set.

    Returns:
        ``X_train, X_val, X_test, y_train, y_val, y_test``.
    """
    X_rest, X_test, y_rest, y_test = train_test_split(
        X,
        y,
        test_size=config.TEST_SIZE,
        stratify=y,
        random_state=config.RANDOM_STATE,
    )
    val_fraction = config.VAL_SIZE / (1.0 - config.TEST_SIZE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_rest,
        y_rest,
        test_size=val_fraction,
        stratify=y_rest,
        random_state=config.RANDOM_STATE,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def build_preprocessor() -> StandardScaler:
    """Return the feature scaler used as the first pipeline step.

    It is placed inside a scikit-learn ``Pipeline`` (see ``models.py``) so
    that it is fitted on training folds only, which prevents data leakage
    during cross-validation.
    """
    return StandardScaler()
