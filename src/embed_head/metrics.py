"""Held-out scores and a reliability diagram for probe predictions."""

from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    proba: np.ndarray | None,
    classes: np.ndarray,
) -> dict[str, float | None]:
    """Accuracy, F1, log loss, Brier, ROC AUC, and expected calibration error."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_pred.dtype == object:
        y_pred = np.asarray(y_pred.tolist())
    if y_true.dtype == object:
        y_true = np.asarray(y_true.tolist())
    classes = np.asarray(classes)
    scores: dict[str, float | None] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "log_loss": None,
        "brier": None,
        "roc_auc": None,
        "ece": None,
    }
    if proba is None:
        return scores
    proba = np.asarray(proba, dtype=np.float64)
    try:
        scores["log_loss"] = float(log_loss(y_true, proba, labels=list(classes)))
    except ValueError:
        scores["log_loss"] = None
    scores["brier"] = brier_score(y_true, proba, classes)
    scores["roc_auc"] = roc_auc(y_true, proba, classes)
    scores["ece"] = expected_calibration_error(y_true, proba, classes)
    return scores


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | None]:
    """RMSE, MAE, and R². R² is omitted when the labels do not vary."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    if np.unique(y_true).size < 2:
        r2 = None
    else:
        r2 = float(r2_score(y_true, y_pred))
    return {"rmse": rmse, "mae": mae, "r2": r2}


def brier_score(y_true: np.ndarray, proba: np.ndarray, classes: np.ndarray) -> float:
    """Binary Brier uses ``classes[1]``. Multiclass Brier sums squared error over classes."""
    classes = np.asarray(classes)
    proba = np.asarray(proba, dtype=np.float64)
    y_true = np.asarray(y_true)
    if len(classes) == 2:
        observed = (y_true == classes[1]).astype(np.float64)
        return float(np.mean((proba[:, 1] - observed) ** 2))
    one_hot = np.zeros_like(proba)
    index = {label: column for column, label in enumerate(classes.tolist())}
    for row, label in enumerate(y_true.tolist()):
        one_hot[row, index[label]] = 1.0
    return float(np.mean(np.sum((proba - one_hot) ** 2, axis=1)))


def roc_auc(y_true: np.ndarray, proba: np.ndarray, classes: np.ndarray) -> float | None:
    """Binary or weighted one-versus-rest AUC. ``None`` when a fold has one class."""
    y_true = np.asarray(y_true)
    if np.unique(y_true).size < 2:
        return None
    classes = np.asarray(classes)
    proba = np.asarray(proba, dtype=np.float64)
    try:
        if len(classes) == 2:
            score = roc_auc_score((y_true == classes[1]).astype(int), proba[:, 1])
        else:
            score = roc_auc_score(
                y_true,
                proba,
                labels=list(classes),
                multi_class="ovr",
                average="weighted",
            )
    except ValueError:
        return None
    return float(score)


def expected_calibration_error(
    y_true: np.ndarray,
    proba: np.ndarray,
    classes: np.ndarray,
    *,
    n_bins: int = 10,
) -> float:
    """Top-label ECE: weighted absolute gap between accuracy and confidence."""
    correct, confidence = _confidence(y_true, proba, classes)
    return _ece(correct, confidence, n_bins)


def reliability_diagram(
    y_true: np.ndarray,
    proba: np.ndarray,
    classes: np.ndarray,
    *,
    n_bins: int = 10,
) -> list[dict[str, float | int | None]]:
    """Equal-width bins of predicted confidence against observed accuracy."""
    correct, confidence = _confidence(y_true, proba, classes)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows: list[dict[str, float | int | None]] = []
    n = len(correct)
    for index in range(n_bins):
        low = float(edges[index])
        high = float(edges[index + 1])
        if index == n_bins - 1:
            mask = (confidence >= low) & (confidence <= high)
        else:
            mask = (confidence >= low) & (confidence < high)
        count = int(mask.sum())
        if count == 0:
            accuracy = None
            mean_confidence = None
        else:
            accuracy = float(correct[mask].mean())
            mean_confidence = float(confidence[mask].mean())
        rows.append(
            {
                "bin_lo": low,
                "bin_hi": high,
                "count": count,
                "fraction": count / n if n else 0.0,
                "accuracy": accuracy,
                "confidence": mean_confidence,
            }
        )
    return rows


def _confidence(
    y_true: np.ndarray,
    proba: np.ndarray,
    classes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    proba = np.asarray(proba, dtype=np.float64)
    classes = np.asarray(classes)
    chosen = np.argmax(proba, axis=1)
    predicted = classes[chosen]
    correct = (predicted == np.asarray(y_true)).astype(np.float64)
    confidence = proba[np.arange(len(chosen)), chosen]
    return correct, confidence


def _ece(correct: np.ndarray, confidence: np.ndarray, n_bins: int) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = len(correct)
    if total == 0:
        return math.nan
    error = 0.0
    for index in range(n_bins):
        low = edges[index]
        high = edges[index + 1]
        if index == n_bins - 1:
            mask = (confidence >= low) & (confidence <= high)
        else:
            mask = (confidence >= low) & (confidence < high)
        count = int(mask.sum())
        if count == 0:
            continue
        gap = abs(float(correct[mask].mean()) - float(confidence[mask].mean()))
        error += (count / total) * gap
    return float(error)
