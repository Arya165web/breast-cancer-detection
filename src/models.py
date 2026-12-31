"""Candidate models and their hyperparameter grids."""

from dataclasses import dataclass
from typing import Dict, List

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

import config
from src.preprocessing import build_preprocessor


@dataclass(frozen=True)
class ModelSpec:
    """A scaler + classifier pipeline with its GridSearchCV grid."""

    pipeline: Pipeline
    param_grid: Dict[str, List]


def _make_pipeline(classifier) -> Pipeline:
    """Chain the shared scaler with a classifier."""
    return Pipeline(
        [
            ("preprocessor", build_preprocessor()),
            ("classifier", classifier),
        ]
    )


def get_model_specs(y_train: pd.Series) -> Dict[str, ModelSpec]:
    """Build the three candidate models and their search grids.

    Class imbalance (about 63% benign / 37% malignant) is handled with
    class weights, so that no synthetic samples are needed and nothing
    leaks across cross-validation folds.

    Args:
        y_train: Training labels, used to compute the XGBoost class ratio.

    Returns:
        A mapping from model name to its ``ModelSpec``.
    """
    n_positive = int((y_train == config.MALIGNANT).sum())
    n_negative = int((y_train == config.BENIGN).sum())

    logistic_regression = LogisticRegression(
        max_iter=5000,
        class_weight="balanced",
        random_state=config.RANDOM_STATE,
    )
    random_forest = RandomForestClassifier(
        class_weight="balanced",
        random_state=config.RANDOM_STATE,
        n_jobs=1,
    )
    xgboost = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        scale_pos_weight=n_negative / n_positive,
        random_state=config.RANDOM_STATE,
        n_jobs=1,
    )

    return {
        "Logistic Regression": ModelSpec(
            pipeline=_make_pipeline(logistic_regression),
            param_grid={"classifier__C": [0.01, 0.1, 1, 10, 100]},
        ),
        "Random Forest": ModelSpec(
            pipeline=_make_pipeline(random_forest),
            param_grid={
                "classifier__n_estimators": [200, 400],
                "classifier__max_depth": [None, 5, 10],
                "classifier__min_samples_leaf": [1, 2, 4],
            },
        ),
        "XGBoost": ModelSpec(
            pipeline=_make_pipeline(xgboost),
            param_grid={
                "classifier__n_estimators": [100, 300],
                "classifier__max_depth": [2, 3, 4],
                "classifier__learning_rate": [0.05, 0.1],
                "classifier__subsample": [0.8, 1.0],
            },
        ),
    }
