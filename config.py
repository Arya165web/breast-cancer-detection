"""Central configuration for the breast cancer detection project.

Every module imports its constants from here so that results are
reproducible and paths are defined in exactly one place.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

MODEL_PATH = MODELS_DIR / "best_model.joblib"
METADATA_PATH = MODELS_DIR / "metadata.json"
RESULTS_PATH = REPORTS_DIR / "results.csv"

# ---------------------------------------------------------------------------
# Reproducibility and data splitting
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.15  # held out, used once for the final report
VAL_SIZE = 0.15   # used to choose the decision threshold
# The remaining 70% is the training set, used for GridSearchCV.

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
CV_FOLDS = 5
GRID_SEARCH_SCORING = "roc_auc"

# ---------------------------------------------------------------------------
# Medical-AI decision rule
# ---------------------------------------------------------------------------
# Missing a malignant case (false negative) is the costly error, so the
# decision threshold is chosen on the validation set as the highest value
# that still reaches this malignant-class recall.
TARGET_RECALL = 0.98
# The chosen threshold is capped at the default 0.5, so the system is never
# less sensitive to malignant cases than a standard classifier.
DEFAULT_THRESHOLD = 0.5
# The chosen threshold is never allowed to exceed the conventional 0.5, so
# the system is never less sensitive than a default classifier.
DEFAULT_THRESHOLD = 0.5

# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------
# sklearn's load_breast_cancer encodes malignant=0 and benign=1. The data
# loader flips this so that malignant is the positive class (1), which makes
# precision, recall and F1 describe the malignant class directly.
BENIGN = 0
MALIGNANT = 1
LABEL_NAMES = {BENIGN: "Benign", MALIGNANT: "Malignant"}
