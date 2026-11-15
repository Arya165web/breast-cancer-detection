"""Tune, compare, select and save the breast cancer detection models.

Run from the project root:

    python -m src.train
"""

import json
import sys
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

import config
from src.data_loader import load_wdbc
from src.evaluate import (
    build_report_figures,
    compute_metrics,
    explain_selection,
    markdown_results_table,
    predict_malignant_proba,
    save_figures,
    select_best_model,
    select_threshold,
)
from src.models import get_model_specs
from src.preprocessing import split_data

_PARAM_PREFIX = "classifier__"


def tune_models(
    X_train: pd.DataFrame, y_train: pd.Series
) -> Dict[str, GridSearchCV]:
    """Run GridSearchCV for every candidate model on the training set.

    Cross-validation is stratified, and the scaler sits inside each
    pipeline, so it is refitted on every training fold (no leakage).
    """
    cv = StratifiedKFold(
        n_splits=config.CV_FOLDS,
        shuffle=True,
        random_state=config.RANDOM_STATE,
    )
    searches = {}
    for name, spec in get_model_specs(y_train).items():
        print(f"Tuning {name} ...")
        search = GridSearchCV(
            spec.pipeline,
            spec.param_grid,
            scoring=config.GRID_SEARCH_SCORING,
            cv=cv,
            n_jobs=-1,
        )
        search.fit(X_train, y_train)
        searches[name] = search
    return searches


def _readable_params(params: Dict) -> str:
    """Return best parameters as JSON without the pipeline step prefix."""
    cleaned = {k.replace(_PARAM_PREFIX, ""): v for k, v in params.items()}
    return json.dumps(cleaned, default=str)


def evaluate_models(
    searches: Dict[str, GridSearchCV],
    X_val: pd.DataFrame,
    y_val: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> Tuple[pd.DataFrame, Dict[str, float], Dict[str, np.ndarray]]:
    """Evaluate every tuned model on the validation and test sets.

    The decision threshold is chosen on the validation set only. The test
    set is used afterwards, purely for reporting.

    Returns:
        A tuple ``(results, thresholds, test_probas)``. ``results`` has one
        row per model and split, ``thresholds`` maps model name to its
        chosen threshold and ``test_probas`` maps model name to its
        malignant probabilities on the test set.
    """
    rows = []
    thresholds = {}
    test_probas = {}
    for name, search in searches.items():
        model = search.best_estimator_
        val_proba = predict_malignant_proba(model, X_val)
        test_proba = predict_malignant_proba(model, X_test)
        threshold = select_threshold(y_val, val_proba)
        thresholds[name] = threshold
        test_probas[name] = test_proba

        for split, y_true, proba in (
            ("validation", y_val, val_proba),
            ("test", y_test, test_proba),
        ):
            rows.append(
                {
                    "model": name,
                    "split": split,
                    **compute_metrics(y_true, proba, threshold),
                    "cv_roc_auc": search.best_score_,
                    "best_params": _readable_params(search.best_params_),
                }
            )
    return pd.DataFrame(rows), thresholds, test_probas


def _feature_stats(X: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """Summarise each feature so the app can build sensible input ranges."""
    return {
        name: {
            "max": float(X[name].max()),
            "mean": float(X[name].mean()),
        }
        for name in X.columns
    }


def save_artifacts(
    pipeline: Pipeline,
    best_name: str,
    results: pd.DataFrame,
    threshold: float,
    X_train: pd.DataFrame,
) -> None:
    """Save the final pipeline, its metadata and the results table."""
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(pipeline, config.MODEL_PATH)

    test_row = results[
        (results["model"] == best_name) & (results["split"] == "test")
    ].iloc[0]
    metadata = {
        "model_name": best_name,
        "positive_class": config.LABEL_NAMES[config.MALIGNANT],
        "threshold": threshold,
        "target_recall": config.TARGET_RECALL,
        "feature_names": list(X_train.columns),
        "feature_stats": _feature_stats(X_train),
        "test_metrics": {
            key: float(test_row[key])
            for key in ("accuracy", "precision", "recall", "f1", "roc_auc")
        },
        "versions": {
            "python": sys.version.split()[0],
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
        },
    }
    config.METADATA_PATH.write_text(json.dumps(metadata, indent=2))

    results.to_csv(config.RESULTS_PATH, index=False)


def run_training() -> None:
    """Run the full pipeline from raw data to saved artifacts."""
    X, y = load_wdbc()
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)
    print(
        f"Split sizes: train={len(X_train)}, "
        f"validation={len(X_val)}, test={len(X_test)}"
    )

    searches = tune_models(X_train, y_train)
    results, thresholds, test_probas = evaluate_models(
        searches, X_val, y_val, X_test, y_test
    )

    best_name = select_best_model(results)
    best_pipeline = searches[best_name].best_estimator_
    save_artifacts(
        best_pipeline, best_name, results, thresholds[best_name], X_train
    )
    save_figures(build_report_figures(y_test, test_probas, thresholds))

    columns = ["model", "threshold", "accuracy", "precision", "recall",
               "f1", "roc_auc", "fn", "fp"]
    test_results = results[results["split"] == "test"]
    print("\nTest-set results:")
    print(test_results[columns].round(3).to_string(index=False))
    print(f"\n{explain_selection(results, best_name)}")
    print("\nREADME results table (test set):")
    print(markdown_results_table(results))
    print(f"\nSaved model to {config.MODEL_PATH}")


if __name__ == "__main__":
    run_training()
