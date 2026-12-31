"""Load the saved model and turn feature values into a prediction."""

import json
from pathlib import Path
from typing import Dict

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

import config


def load_model(path: Path = config.MODEL_PATH) -> Pipeline:
    """Load the saved pipeline (scaler + classifier).

    Raises:
        FileNotFoundError: If the model has not been trained yet.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"No trained model found at {path}. "
            "Run `python -m src.train` first."
        )
    return joblib.load(path)


def load_metadata(path: Path = config.METADATA_PATH) -> Dict:
    """Load the metadata saved next to the model (threshold, features)."""
    if not path.exists():
        raise FileNotFoundError(
            f"No model metadata found at {path}. "
            "Run `python -m src.train` first."
        )
    return json.loads(path.read_text())


def predict(
    model: Pipeline,
    features: Dict[str, float],
    threshold: float = config.DEFAULT_THRESHOLD,
) -> Dict:
    """Classify one tumour from its feature values.

    Args:
        model: The fitted pipeline returned by ``load_model``.
        features: Mapping from feature name to value, for all 30 features.
        threshold: Malignant probability at or above which the case is
            labelled malignant.

    Returns:
        A dictionary with the ``label`` ("Malignant" or "Benign"), the
        ``malignant_probability``, the ``confidence`` (probability of the
        predicted class) and the ``threshold`` used.
    """
    columns = list(model.feature_names_in_)
    X = pd.DataFrame([features])[columns]
    malignant_probability = float(
        model.predict_proba(X)[0, config.MALIGNANT]
    )

    is_malignant = malignant_probability >= threshold
    confidence = (
        malignant_probability if is_malignant else 1 - malignant_probability
    )
    label = config.LABEL_NAMES[
        config.MALIGNANT if is_malignant else config.BENIGN
    ]
    return {
        "label": label,
        "malignant_probability": malignant_probability,
        "confidence": confidence,
        "threshold": threshold,
    }
