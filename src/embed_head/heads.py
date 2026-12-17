"""scikit-learn probe heads over a frozen embedding matrix."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import LinearRegression, Ridge, RidgeClassifier
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from embed_head._exhaustive import exhaustive
from embed_head.sklearn_compat import make_logistic

HEAD_NAMES = ("linear", "logistic", "ridge", "mlp", "knn")
TASK_NAMES = ("classification", "regression")

_ALLOWED: dict[str, set[str]] = {
    "linear": set(),
    "logistic": {"C", "alpha", "max_iter"},
    "ridge": {"alpha"},
    "mlp": {"hidden_layer_sizes", "alpha", "max_iter", "activation"},
    "knn": {"n_neighbors", "weights", "metric"},
}


def make_pipeline(
    head: str,
    task: str,
    *,
    n_samples: int,
    seed: int,
    scale: bool = True,
    head_params: dict[str, Any] | None = None,
) -> Pipeline:
    """Standardize (optional) and build a fresh estimator."""
    name = _check_head(head)
    kind = _check_task(task)
    params = dict(head_params or {})
    unknown = set(params) - _ALLOWED[name]
    if unknown:
        listed = ", ".join(sorted(unknown))
        raise ValueError(f"parameters {listed} are not valid for the {name} head")
    estimator = _build(name, kind, n_samples=n_samples, seed=seed, params=params)
    steps: list[tuple[str, Any]] = []
    if scale:
        steps.append(("scaler", StandardScaler()))
    steps.append(("head", estimator))
    return Pipeline(steps)


def raw_proba(pipeline: Pipeline, X: np.ndarray) -> np.ndarray:
    """Class probabilities, or a softmax of decision scores when that is all we have."""
    head = pipeline.named_steps["head"]
    if hasattr(head, "predict_proba"):
        return np.asarray(pipeline.predict_proba(X), dtype=np.float64)
    scores = np.asarray(pipeline.decision_function(X), dtype=np.float64)
    return scores_to_proba(scores)


def scores_to_proba(scores: np.ndarray) -> np.ndarray:
    """Map decision values to rows that sum to one. These are not calibrated."""
    if scores.ndim == 1:
        positive = 1.0 / (1.0 + np.exp(-np.clip(scores, -50, 50)))
        return np.column_stack([1.0 - positive, positive])
    if scores.ndim != 2:
        raise ValueError(f"decision scores must be 1D or 2D, got shape {scores.shape}")
    shifted = scores - scores.max(axis=1, keepdims=True)
    exp_scores = np.exp(shifted)
    return exp_scores / exp_scores.sum(axis=1, keepdims=True)


def _build(
    head: str,
    task: str,
    *,
    n_samples: int,
    seed: int,
    params: dict[str, Any],
) -> Any:
    if head == "linear":
        if task == "classification":
            return make_logistic(
                unpenalized=True,
                seed=seed,
                max_iter=int(params.get("max_iter", 1000)),
            )
        if task == "regression":
            return LinearRegression()
        exhaustive(task)
    if head == "logistic":
        if task != "classification":
            raise ValueError("the logistic head supports classification only")
        return make_logistic(
            unpenalized=False,
            seed=seed,
            max_iter=int(params.get("max_iter", 500)),
            C=_optional_float(params, "C"),
            alpha=_optional_float(params, "alpha"),
        )
    if head == "ridge":
        alpha = float(params.get("alpha", 1.0))
        if alpha < 0:
            raise ValueError("alpha must be >= 0")
        if task == "classification":
            return RidgeClassifier(alpha=alpha)
        if task == "regression":
            return Ridge(alpha=alpha)
        exhaustive(task)
    if head == "mlp":
        hidden = params.get("hidden_layer_sizes", (32,))
        if isinstance(hidden, int):
            hidden = (hidden,)
        hidden = tuple(int(size) for size in hidden)
        if not hidden or any(size <= 0 for size in hidden):
            raise ValueError("hidden_layer_sizes must be positive integers")
        activation = str(params.get("activation", "relu"))
        if activation not in {"identity", "logistic", "tanh", "relu"}:
            raise ValueError("activation must be identity, logistic, tanh, or relu")
        max_iter = int(params.get("max_iter", 200))
        alpha = float(params.get("alpha", 1e-4))
        solver = "lbfgs" if n_samples <= 5000 else "adam"
        common = dict(
            hidden_layer_sizes=hidden,
            activation=activation,
            solver=solver,
            alpha=alpha,
            max_iter=max_iter,
            random_state=seed,
        )
        if task == "classification":
            return MLPClassifier(**common)
        if task == "regression":
            return MLPRegressor(**common)
        exhaustive(task)
    if head == "knn":
        neighbors = int(params.get("n_neighbors", 5))
        if neighbors < 1:
            raise ValueError("n_neighbors must be at least 1")
        weights = str(params.get("weights", "uniform"))
        if weights not in {"uniform", "distance"}:
            raise ValueError("weights must be uniform or distance")
        metric = str(params.get("metric", "euclidean"))
        if task == "classification":
            return KNeighborsClassifier(
                n_neighbors=neighbors, weights=weights, metric=metric
            )
        if task == "regression":
            return KNeighborsRegressor(
                n_neighbors=neighbors, weights=weights, metric=metric
            )
        exhaustive(task)
    exhaustive(head)


def _check_head(head: str) -> str:
    name = head.strip().lower()
    if name not in HEAD_NAMES:
        choices = ", ".join(HEAD_NAMES)
        raise ValueError(f"unknown head {head!r}. Choose one of: {choices}")
    return name


def _check_task(task: str) -> str:
    name = task.strip().lower()
    if name not in TASK_NAMES:
        raise ValueError("task must be classification or regression")
    return name


def _optional_float(params: dict[str, Any], key: str) -> float | None:
    if key not in params or params[key] is None:
        return None
    return float(params[key])
