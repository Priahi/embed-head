"""Platt and isotonic calibration of probe probabilities.

Calibration is fit on a block of rows the classifier did not train on.
Multiclass probabilities are one-versus-rest scores renormalized to sum to one.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.isotonic import IsotonicRegression

from embed_head._exhaustive import exhaustive
from embed_head.sklearn_compat import make_logistic


class ProbabilityCalibrator:
    """Map raw probabilities onto a held-out label set."""

    def __init__(self, method: str, *, seed: int = 0) -> None:
        if method not in ("sigmoid", "isotonic"):
            raise ValueError("calibration method must be sigmoid or isotonic")
        self.method = method
        self.seed = seed
        self.classes_: np.ndarray | None = None
        self._models: list[Any] = []

    def fit(self, proba: np.ndarray, y: np.ndarray, classes: np.ndarray) -> ProbabilityCalibrator:
        proba = _as_proba(proba)
        y = np.asarray(y)
        classes = np.asarray(classes)
        if proba.shape[1] != len(classes):
            raise ValueError(
                f"probabilities have {proba.shape[1]} columns for {len(classes)} classes"
            )
        if len(y) != len(proba):
            raise ValueError("calibration labels and probabilities have different lengths")
        if len(np.unique(y)) < 2:
            raise ValueError("calibration split has a single class")
        self.classes_ = classes
        self._models = []
        if len(classes) == 2:
            self._models.append(self._fit_binary(proba[:, 1], y == classes[1]))
            return self
        for index, label in enumerate(classes):
            target = y == label
            if target.min() == target.max():
                self._models.append(None)
            else:
                self._models.append(self._fit_binary(proba[:, index], target))
        if all(model is None for model in self._models):
            raise ValueError("calibration split could not fit any class")
        return self

    def transform(self, proba: np.ndarray) -> np.ndarray:
        if self.classes_ is None:
            raise ValueError("calibrator has not been fit")
        proba = _as_proba(proba)
        if proba.shape[1] != len(self.classes_):
            raise ValueError("probability width does not match the calibrator")
        if len(self.classes_) == 2:
            positive = self._apply(self._models[0], proba[:, 1])
            return np.column_stack([1.0 - positive, positive])
        columns = [
            proba[:, index] if model is None else self._apply(model, proba[:, index])
            for index, model in enumerate(self._models)
        ]
        stacked = np.clip(np.column_stack(columns), 1e-6, None)
        return stacked / stacked.sum(axis=1, keepdims=True)

    def _fit_binary(self, scores: np.ndarray, y_bin: np.ndarray) -> Any:
        target = np.asarray(y_bin, dtype=np.int64)
        if self.method == "sigmoid":
            model = make_logistic(unpenalized=False, seed=self.seed, max_iter=200)
            model.fit(_logit(scores).reshape(-1, 1), target)
            return model
        if self.method == "isotonic":
            model = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            model.fit(np.asarray(scores, dtype=np.float64), target)
            return model
        exhaustive(self.method)

    def _apply(self, model: Any, scores: np.ndarray) -> np.ndarray:
        if self.method == "sigmoid":
            predicted = model.predict_proba(_logit(scores).reshape(-1, 1))[:, 1]
            return np.asarray(predicted, dtype=np.float64)
        if self.method == "isotonic":
            return np.clip(np.asarray(model.predict(scores), dtype=np.float64), 0.0, 1.0)
        exhaustive(self.method)


def _logit(scores: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(scores, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(clipped / (1.0 - clipped))


def _as_proba(proba: np.ndarray) -> np.ndarray:
    array = np.asarray(proba, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] < 2:
        raise ValueError(f"probabilities must have shape (n, n_classes), got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError("probabilities contain NaN or infinite values")
    return array
