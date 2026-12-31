"""Evaluation metrics, threshold selection, model ranking and plots."""

from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

import config


def predict_malignant_proba(model, X: pd.DataFrame) -> np.ndarray:
    """Return the predicted probability of the malignant class."""
    return model.predict_proba(X)[:, config.MALIGNANT]


def compute_metrics(
    y_true: pd.Series, y_proba: np.ndarray, threshold: float
) -> Dict[str, float]:
    """Compute classification metrics at a given decision threshold.

    Precision, recall and F1 describe the malignant (positive) class.
    ROC-AUC is threshold independent.
    """
    y_pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[config.BENIGN, config.MALIGNANT]
    ).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_proba),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def select_threshold(
    y_true: pd.Series,
    y_proba: np.ndarray,
    target_recall: float = config.TARGET_RECALL,
) -> float:
    """Pick the decision threshold that protects malignant recall.

    Returns the highest threshold whose recall on ``y_true`` still reaches
    ``target_recall``, which keeps false alarms as low as possible while
    meeting the recall requirement. The result is capped at
    ``config.DEFAULT_THRESHOLD`` so the system is never less sensitive than
    a default 0.5 classifier.
    """
    _, recall, thresholds = precision_recall_curve(y_true, y_proba)
    feasible = thresholds[recall[:-1] >= target_recall]
    best = float(feasible.max()) if feasible.size else float(thresholds.min())
    return min(best, config.DEFAULT_THRESHOLD)


def select_best_model(results: pd.DataFrame) -> str:
    """Choose the best model using validation results only.

    Models are ranked by malignant recall first, then precision (fewest
    false alarms), then ROC-AUC. Accuracy is deliberately not used,
    because a missed cancer is far more costly than a false alarm.
    """
    validation = results[results["split"] == "validation"].copy()
    validation["recall"] = validation["recall"].round(4)
    ranked = validation.sort_values(
        ["recall", "precision", "roc_auc"], ascending=False
    )
    return str(ranked.iloc[0]["model"])


def explain_selection(results: pd.DataFrame, best_name: str) -> str:
    """Return a plain-language justification of the selected model."""

    def row(model: str, split: str) -> pd.Series:
        mask = (results["model"] == model) & (results["split"] == split)
        return results[mask].iloc[0]

    val = row(best_name, "validation")
    test = row(best_name, "test")
    others = [
        f"{name}: {int(row(name, 'test')['fn'])} missed"
        for name in results["model"].unique()
        if name != best_name
    ]
    return (
        f"Selected model: {best_name}.\n"
        f"Models were ranked on the validation set, at the threshold that "
        f"reaches at least {config.TARGET_RECALL:.0%} malignant recall: "
        f"highest recall first, then highest precision (fewest false "
        f"alarms), then ROC-AUC. Accuracy was not used for ranking.\n"
        f"Validation: recall {val['recall']:.3f}, precision "
        f"{val['precision']:.3f}, ROC-AUC {val['roc_auc']:.3f}, "
        f"threshold {val['threshold']:.3f}.\n"
        f"Held-out test set: recall {test['recall']:.3f}, precision "
        f"{test['precision']:.3f}, F1 {test['f1']:.3f}, ROC-AUC "
        f"{test['roc_auc']:.3f}, with {int(test['fn'])} missed malignant "
        f"case(s) and {int(test['fp'])} false alarm(s).\n"
        f"Missed malignant cases on the test set for the other models: "
        f"{'; '.join(others)}."
    )


def markdown_results_table(results: pd.DataFrame) -> str:
    """Format the test-set results as a Markdown table for the README."""
    lines = [
        "| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |",
        "|---|---|---|---|---|---|",
    ]
    test = results[results["split"] == "test"]
    for _, row in test.iterrows():
        lines.append(
            f"| {row['model']} | {row['accuracy']:.3f} "
            f"| {row['precision']:.3f} | {row['recall']:.3f} "
            f"| {row['f1']:.3f} | {row['roc_auc']:.3f} |"
        )
    return "\n".join(lines)


def slugify(name: str) -> str:
    """Turn a model name into a file-name-friendly string."""
    return name.lower().replace(" ", "_")


def plot_confusion_matrix(
    y_true: pd.Series, y_proba: np.ndarray, threshold: float, title: str
) -> Figure:
    """Plot the confusion matrix at the given decision threshold."""
    y_pred = (y_proba >= threshold).astype(int)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        labels=[config.BENIGN, config.MALIGNANT],
        display_labels=[
            config.LABEL_NAMES[config.BENIGN],
            config.LABEL_NAMES[config.MALIGNANT],
        ],
        cmap="Blues",
        colorbar=False,
        ax=ax,
    )
    ax.set_title(f"{title}\n(threshold = {threshold:.2f})")
    fig.tight_layout()
    return fig


def plot_roc_curves(
    y_true: pd.Series,
    probas: Dict[str, np.ndarray],
    thresholds: Dict[str, float],
    title: str = "ROC curves (test set)",
) -> Figure:
    """Plot one ROC curve per model and mark each operating point."""
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, y_proba in probas.items():
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        auc = roc_auc_score(y_true, y_proba)
        (line,) = ax.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})")
        metrics = compute_metrics(y_true, y_proba, thresholds[name])
        op_fpr = metrics["fp"] / (metrics["fp"] + metrics["tn"])
        ax.scatter(
            op_fpr, metrics["recall"], color=line.get_color(),
            marker="o", s=60, zorder=3,
        )
    ax.plot([0, 1], [0, 1], "k--", label="Chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (malignant recall)")
    ax.set_title(f"{title}\nDots mark the chosen decision thresholds")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


def build_report_figures(
    y_true: pd.Series,
    probas: Dict[str, np.ndarray],
    thresholds: Dict[str, float],
) -> Dict[str, Figure]:
    """Build the confusion matrices and ROC curves, keyed by file name."""
    figures = {
        f"confusion_matrix_{slugify(name)}.png": plot_confusion_matrix(
            y_true, proba, thresholds[name], f"{name} (test set)"
        )
        for name, proba in probas.items()
    }
    figures["roc_curves_test.png"] = plot_roc_curves(
        y_true, probas, thresholds
    )
    return figures


def save_figures(
    figures: Dict[str, Figure],
    directory: Path = config.FIGURES_DIR,
    close: bool = True,
) -> None:
    """Save figures into ``directory`` and optionally close them."""
    directory.mkdir(parents=True, exist_ok=True)
    for filename, fig in figures.items():
        fig.savefig(directory / filename, dpi=150, bbox_inches="tight")
        if close:
            plt.close(fig)
