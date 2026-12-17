"""Fitted probe artifact. Persistence lives in :mod:`embed_head.serialize`."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.pipeline import Pipeline

from embed_head.calibration import ProbabilityCalibrator
from embed_head.heads import raw_proba


@dataclass
class ProbeModel:
    """A fitted head plus an optional probability calibrator.

    ``save_model`` writes numeric weights and JSON metadata into a ``.npz``
    file. Loading that file does not unpickle it.
    """

    head: str
    task: str
    pipeline: Pipeline
    classes_: np.ndarray | None
    calibrator: ProbabilityCalibrator | None
    n_features_: int
    source: str | None = None
    feature_names: list[str] | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    def predict(
        self,
        X: np.ndarray,
        feature_names: list[str] | None = None,
    ) -> np.ndarray:
        checked = self._validate(X, feature_names)
        if self.task == "classification" and self.calibrator is not None:
            probabilities = self._proba(checked)
            return np.asarray(self.classes_)[np.argmax(probabilities, axis=1)]
        return self.pipeline.predict(checked)

    def predict_proba(
        self,
        X: np.ndarray,
        feature_names: list[str] | None = None,
    ) -> np.ndarray:
        if self.task != "classification":
            raise ValueError("predict_proba is available for classification only")
        return self._proba(self._validate(X, feature_names))

    def _proba(self, X: np.ndarray) -> np.ndarray:
        probabilities = raw_proba(self.pipeline, X)
        if self.calibrator is None:
            return probabilities
        return self.calibrator.transform(probabilities)

    def _validate(self, X: np.ndarray, feature_names: list[str] | None) -> np.ndarray:
        array = np.asarray(X, dtype=np.float64)
        if array.ndim != 2:
            raise ValueError("embeddings must be a 2D array")
        if array.shape[1] != self.n_features_:
            raise ValueError(
                f"model expects {self.n_features_} features, got {array.shape[1]}"
            )
        if not np.isfinite(array).all():
            raise ValueError("embeddings contain NaN or infinite values")
        if feature_names is not None and self.feature_names is not None:
            names = [str(name) for name in feature_names]
            if names != list(self.feature_names):
                raise ValueError("embedding feature names do not match the fitted model")
        return array
