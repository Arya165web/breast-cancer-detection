"""Load the Wisconsin Diagnostic Breast Cancer (WDBC) dataset."""

from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer

import config

# In scikit-learn's copy of WDBC, malignant is encoded as 0 and benign as 1.
_SKLEARN_MALIGNANT_CODE = 0


def load_wdbc() -> Tuple[pd.DataFrame, pd.Series]:
    """Return the WDBC features and the target with malignant as class 1.

    Returns:
        A tuple ``(X, y)`` where ``X`` holds the 30 numeric features and
        ``y`` is a binary series named ``malignant`` (1 = malignant,
        0 = benign).
    """
    bunch = load_breast_cancer(as_frame=True)
    features = bunch.data.copy()
    target = pd.Series(
        np.where(
            bunch.target == _SKLEARN_MALIGNANT_CODE,
            config.MALIGNANT,
            config.BENIGN,
        ),
        index=features.index,
        name="malignant",
    )
    return features, target
