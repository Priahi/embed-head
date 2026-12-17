"""Fit a probe, score it under spatial block CV, and apply it to new rows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.model_selection import KFold

from embed_head._version import __version__
from embed_head.calibration import ProbabilityCalibrator
from embed_head.heads import make_pipeline, raw_proba
from embed_head.metrics import classification_metrics, regression_metrics, reliability_diagram
from embed_head.model import ProbeModel
from embed_head.report import FoldScore, ProbeReport, aggregate_folds
from embed_head.schema import EmbeddingTable, infer_task
from embed_head.serialize import load_model, save_model
from embed_head.sources import lookup_source
from embed_head.spatial import SpatialBlockSplitter, block_codes, choose_block_size

__all__ = [
    "FitResult",
    "Prediction",
    "ProbeModel",
    "evaluate",
    "fit_probe",
    "load_model",
    "predict",
    "save_model",
]

_CV_ALIASES = {
    "spatial-blocks": "spatial-blocks",
    "spatial": "spatial-blocks",
    "blocks": "spatial-blocks",
    "kfold": "kfold",
    "k-fold": "kfold",
    "none": "none",
    "resubstitution": "none",
}


@dataclass
class Prediction:
    """Rows predicted by a fitted probe."""

    prediction: np.ndarray
    proba: np.ndarray | None
    classes_: np.ndarray | None
    ids: np.ndarray | None


@dataclass
class FitResult:
    """Fitted artifact and the held-out report."""

    model: ProbeModel
    report: ProbeReport


def fit_probe(
    table: EmbeddingTable,
    *,
    head: str,
    task: str | None = None,
    cv: str = "spatial-blocks",
    n_splits: int = 5,
    block_size: float | None = None,
    buffer: float = 0.0,
    assignment: str = "systematic",
    calibrate: str | None = None,
    scale: bool = True,
    seed: int = 0,
    head_params: dict[str, Any] | None = None,
) -> FitResult:
    """Fit ``head`` and score it with the requested splitter.

    ``calibrate=None`` uses sigmoid calibration for classification and no
    calibration for regression. The saved model is refit for prediction; the
    report's pooled metrics are the out-of-fold scores, not the resubstitution
    score of that artifact, except when ``cv="none"``.
    """
    notes: list[str] = []
    labeled = _labeled(table, notes)
    if labeled.y is None:
        raise ValueError("fit needs labels")
    y = labeled.y
    resolved_task = _resolve_task(task, y)
    resolved_cv = _resolve_cv(cv)
    method = _resolve_calibration(calibrate, resolved_task)
    if resolved_cv != "spatial-blocks" and (block_size is not None or buffer > 0):
        raise ValueError("block size and buffer apply to spatial-blocks cross-validation only")
    if n_splits < 2 and resolved_cv != "none":
        raise ValueError("n_splits must be at least 2")
    if labeled.blocks is not None and resolved_cv != "spatial-blocks":
        notes.append("block ids were ignored because the split is not spatial-blocks")

    info = lookup_source(labeled.source)
    if info is not None and labeled.n_features != info.typical_dim:
        notes.append(
            f"{info.name} embeddings are typically {info.typical_dim}-dimensional; "
            f"this table has {labeled.n_features}."
        )
    if labeled.source and info is None and labeled.source != "synthetic":
        notes.append(
            f"source {labeled.source!r} has no licence recorded in embed-head. "
            "Record it before you share results."
        )
    if resolved_task == "classification" and head.strip().lower() == "ridge" and method is None:
        notes.append(
            "ridge probabilities are a softmax of decision values. "
            "Use sigmoid or isotonic calibration to fit them on held-out blocks."
        )

    params = dict(head_params or {})
    splitter: SpatialBlockSplitter | None = None
    codes: np.ndarray | None = None
    n_blocks: int | None = None
    if resolved_cv == "spatial-blocks":
        splitter = SpatialBlockSplitter(
            coords=labeled.coords,
            block_ids=labeled.blocks,
            n_splits=n_splits,
            block_size=block_size,
            buffer=buffer,
            assignment=assignment,
        )
        codes = splitter.codes
        n_blocks = splitter.n_blocks
        resolved_block_size = splitter.block_size
        if labeled.blocks is not None:
            notes.append("folds use the block id column")
        fold_iter = [
            (item.fold, item.train, item.test, item.n_removed_by_buffer) for item in splitter.folds()
        ]
    elif resolved_cv == "kfold":
        if labeled.n_samples < n_splits:
            raise ValueError(f"n_splits={n_splits} is larger than the number of rows")
        folder = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
        fold_iter = [
            (fold, train, test, 0)
            for fold, (train, test) in enumerate(folder.split(labeled.X))
        ]
        codes = _optional_block_codes(labeled, n_splits) if method else None
        resolved_block_size = None
    elif resolved_cv == "none":
        everything = np.arange(labeled.n_samples)
        fold_iter = [(0, everything, everything, 0)]
        codes = _optional_block_codes(labeled, max(n_splits, 2)) if method else None
        resolved_block_size = None
        notes.append(
            "Scores are resubstitution scores on the fitting rows, not held-out scores."
        )
    else:
        raise ValueError(f"unknown split {cv!r}")

    global_classes: np.ndarray | None
    oof_proba: np.ndarray | None
    if resolved_task == "classification":
        global_classes = np.unique(y)
        if len(global_classes) < 2:
            raise ValueError("classification needs at least two classes")
        # Keep the label dtype. An object array of class ids is "unknown" to
        # scikit-learn's metric type check.
        oof_pred: np.ndarray = np.empty(labeled.n_samples, dtype=np.asarray(y).dtype)
        oof_proba = np.zeros((labeled.n_samples, len(global_classes)), dtype=np.float64)
    elif resolved_task == "regression":
        global_classes = None
        oof_pred = np.full(labeled.n_samples, np.nan, dtype=np.float64)
        oof_proba = None
    else:
        raise ValueError("task must be classification or regression")

    fold_scores: list[FoldScore] = []
    for fold, train, test, removed in fold_iter:
        model, _used = _fit_slice(
            labeled.X,
            y,
            train,
            codes=codes,
            head=head,
            task=resolved_task,
            calibrate=method,
            scale=scale,
            seed=seed,
            head_params=params,
            source=labeled.source,
            feature_names=labeled.feature_names,
            notes=notes,
            note_prefix=f"fold {fold}: ",
        )
        pred = model.predict(labeled.X[test])
        oof_pred[test] = pred
        proba = None
        if resolved_task == "classification":
            if global_classes is None or oof_proba is None:
                raise ValueError("classification state is missing classes")
            proba = _align_proba(model.predict_proba(labeled.X[test]), model.classes_, global_classes)
            oof_proba[test] = proba
            metrics = classification_metrics(y[test], pred, proba, global_classes)
        else:
            metrics = regression_metrics(np.asarray(y[test], dtype=np.float64), pred)
        fold_scores.append(
            FoldScore(
                fold=fold,
                n_train=int(len(train)),
                n_test=int(len(test)),
                n_removed_by_buffer=int(removed),
                metrics=metrics,
            )
        )

    final, final_calibrated = _fit_slice(
        labeled.X,
        y,
        np.arange(labeled.n_samples),
        codes=codes,
        head=head,
        task=resolved_task,
        calibrate=method,
        scale=scale,
        seed=seed,
        head_params=params,
        source=labeled.source,
        feature_names=labeled.feature_names,
        notes=notes,
        note_prefix="final model: ",
    )
    fit_samples = _metadata_int(final.metadata, "fit_samples", labeled.n_samples)
    calibration_samples = _metadata_int(final.metadata, "calibration_samples", 0)
    final.metadata.update(
        {
            "embed_head_version": __version__,
            "cv": resolved_cv,
            "seed": seed,
            "scale": scale,
            "licence": None if info is None else info.licence,
            "attribution": None if info is None else info.attribution,
        }
    )

    if resolved_task == "classification":
        if global_classes is None or oof_proba is None:
            raise ValueError("classification state is missing classes")
        pooled = classification_metrics(y, oof_pred, oof_proba, global_classes)
        reliability = reliability_diagram(y, oof_proba, global_classes)
        classes: list[object] | None = global_classes.tolist()
    else:
        pooled = regression_metrics(np.asarray(y, dtype=np.float64), oof_pred)
        reliability = []
        classes = None
    means, stds = aggregate_folds(fold_scores)
    report = ProbeReport(
        head=final.head,
        task=resolved_task,
        cv=resolved_cv,
        source=labeled.source,
        licence=None if info is None else info.licence,
        attribution=None if info is None else info.attribution,
        n_samples=labeled.n_samples,
        n_features=labeled.n_features,
        n_splits=1 if resolved_cv == "none" else n_splits,
        block_size=resolved_block_size,
        buffer=float(buffer) if resolved_cv == "spatial-blocks" else 0.0,
        assignment=assignment if resolved_cv == "spatial-blocks" else None,
        calibration_method=method if final_calibrated else None,
        synthetic=bool(labeled.metadata.get("synthetic", False)),
        classes=classes,
        metrics_mean=means,
        metrics_std=stds,
        metrics_pooled=pooled,
        reliability=reliability,
        folds=fold_scores,
        warnings=_unique(notes),
        model_fit_samples=fit_samples,
        model_calibration_samples=calibration_samples,
        n_blocks=n_blocks,
    )
    return FitResult(model=final, report=report)


def predict(table: EmbeddingTable, model: ProbeModel) -> Prediction:
    """Predict labels for every row of ``table``."""
    predicted = model.predict(table.X, table.feature_names)
    probabilities = None
    if model.task == "classification":
        probabilities = model.predict_proba(table.X, table.feature_names)
    return Prediction(
        prediction=predicted,
        proba=probabilities,
        classes_=model.classes_,
        ids=table.ids,
    )


def evaluate(table: EmbeddingTable, model: ProbeModel) -> dict[str, object]:
    """Score ``model`` on a labeled table. This does not refit or cross-validate."""
    notes: list[str] = []
    labeled = _labeled(table, notes)
    if labeled.y is None:
        raise ValueError("evaluate needs labels")
    predicted = model.predict(labeled.X, labeled.feature_names)
    if model.task == "classification":
        if model.classes_ is None:
            raise ValueError("classification model is missing classes_")
        probabilities = model.predict_proba(labeled.X, labeled.feature_names)
        metrics = classification_metrics(labeled.y, predicted, probabilities, model.classes_)
    elif model.task == "regression":
        metrics = regression_metrics(np.asarray(labeled.y, dtype=np.float64), predicted)
    else:
        raise ValueError("model task must be classification or regression")
    return {
        "embed_head_version": __version__,
        "head": model.head,
        "task": model.task,
        "source": labeled.source,
        "n_samples": labeled.n_samples,
        "metrics": {key: _plain_float(value) for key, value in metrics.items()},
        "warnings": notes,
    }


def _fit_slice(
    X: np.ndarray,
    y: np.ndarray,
    rows: np.ndarray,
    *,
    codes: np.ndarray | None,
    head: str,
    task: str,
    calibrate: str | None,
    scale: bool,
    seed: int,
    head_params: dict[str, Any],
    source: str | None,
    feature_names: list[str] | None,
    notes: list[str],
    note_prefix: str,
) -> tuple[ProbeModel, bool]:
    X_rows = X[rows]
    y_rows = y[rows]
    row_codes = None if codes is None else codes[rows]
    classes: np.ndarray | None
    if calibrate:
        fit_idx, cal_idx = _calibration_indices(len(rows), row_codes, seed)
        if cal_idx is not None:
            try:
                pipeline = _new_pipeline(
                    head, task, len(fit_idx), seed, scale, head_params
                )
                pipeline.fit(X_rows[fit_idx], y_rows[fit_idx])
                classes = np.asarray(pipeline.named_steps["head"].classes_)
                calibrator = ProbabilityCalibrator(calibrate, seed=seed)
                calibrator.fit(raw_proba(pipeline, X_rows[cal_idx]), y_rows[cal_idx], classes)
                return (
                    _pack_model(
                        head,
                        task,
                        pipeline,
                        classes,
                        calibrator,
                        source,
                        feature_names,
                        fit_samples=int(len(fit_idx)),
                        calibration_samples=int(len(cal_idx)),
                    ),
                    True,
                )
            except ValueError as exc:
                notes.append(f"{note_prefix}calibration skipped ({exc})")
    pipeline = _new_pipeline(head, task, len(rows), seed, scale, head_params)
    pipeline.fit(X_rows, y_rows)
    classes = None
    if task == "classification":
        classes = np.asarray(pipeline.named_steps["head"].classes_)
    return (
        _pack_model(
            head,
            task,
            pipeline,
            classes,
            None,
            source,
            feature_names,
            fit_samples=int(len(rows)),
            calibration_samples=0,
        ),
        False,
    )


def _pack_model(
    head: str,
    task: str,
    pipeline: Any,
    classes: np.ndarray | None,
    calibrator: ProbabilityCalibrator | None,
    source: str | None,
    feature_names: list[str] | None,
    *,
    fit_samples: int,
    calibration_samples: int,
) -> ProbeModel:
    resolved = head.strip().lower()
    return ProbeModel(
        head=resolved,
        task=task,
        pipeline=pipeline,
        classes_=classes,
        calibrator=calibrator,
        n_features_=int(pipeline.n_features_in_),
        source=source,
        feature_names=None if feature_names is None else list(feature_names),
        metadata={
            "fit_samples": fit_samples,
            "calibration_samples": calibration_samples,
        },
    )


def _new_pipeline(
    head: str,
    task: str,
    n_samples: int,
    seed: int,
    scale: bool,
    head_params: dict[str, Any],
) -> Any:
    if head.strip().lower() == "knn":
        neighbors = int(head_params.get("n_neighbors", 5))
        if neighbors >= n_samples:
            raise ValueError(
                f"n_neighbors={neighbors} must be smaller than the training split "
                f"({n_samples} rows)"
            )
    return make_pipeline(
        head,
        task,
        n_samples=n_samples,
        seed=seed,
        scale=scale,
        head_params=head_params,
    )


def _calibration_indices(
    n: int,
    codes: np.ndarray | None,
    seed: int,
    fraction: float = 0.2,
) -> tuple[np.ndarray, np.ndarray | None]:
    if n < 8:
        return np.arange(n), None
    if codes is not None:
        unique = np.unique(codes)
        if len(unique) >= 2:
            n_cal = min(max(1, int(round(fraction * len(unique)))), len(unique) - 1)
            held = unique[-n_cal:]
            cal_mask = np.isin(codes, held)
            if cal_mask.any() and (~cal_mask).any():
                return np.flatnonzero(~cal_mask), np.flatnonzero(cal_mask)
    generator = np.random.default_rng(seed)
    order = generator.permutation(n)
    n_cal = min(max(1, int(round(fraction * n))), n - 2)
    return np.sort(order[n_cal:]), np.sort(order[:n_cal])


def _align_proba(
    proba: np.ndarray,
    model_classes: np.ndarray | None,
    global_classes: np.ndarray,
) -> np.ndarray:
    proba = np.asarray(proba, dtype=np.float64)
    if model_classes is None:
        raise ValueError("classification model is missing classes_")
    model_labels = [_plain(label) for label in np.asarray(model_classes).tolist()]
    global_labels = [_plain(label) for label in np.asarray(global_classes).tolist()]
    if model_labels == global_labels:
        return proba
    aligned = np.full((len(proba), len(global_labels)), 1e-6, dtype=np.float64)
    index = {label: column for column, label in enumerate(global_labels)}
    for column, label in enumerate(model_labels):
        aligned[:, index[label]] = proba[:, column]
    aligned /= aligned.sum(axis=1, keepdims=True)
    return aligned


def _labeled(table: EmbeddingTable, notes: list[str]) -> EmbeddingTable:
    mask = table.labeled_mask()
    if table.y is None or not bool(mask.any()):
        raise ValueError("a label column is required")
    dropped = int((~mask).sum())
    if dropped:
        notes.append(f"dropped {dropped} rows with missing labels")
        return table.subset(mask)
    return table


def _resolve_task(task: str | None, y: np.ndarray) -> str:
    if task is None or task == "auto":
        return infer_task(y)
    name = task.strip().lower()
    if name not in {"classification", "regression"}:
        raise ValueError("task must be classification, regression, or auto")
    return name


def _resolve_cv(cv: str) -> str:
    name = cv.strip().lower().replace("_", "-")
    resolved = _CV_ALIASES.get(name)
    if resolved is None:
        raise ValueError("cv must be spatial-blocks, kfold, or none")
    return resolved


def _resolve_calibration(calibrate: str | None, task: str) -> str | None:
    if calibrate is None or calibrate == "auto":
        return "sigmoid" if task == "classification" else None
    name = calibrate.strip().lower()
    if name == "none":
        return None
    if name not in {"sigmoid", "isotonic"}:
        raise ValueError("calibrate must be sigmoid, isotonic, none, or auto")
    if task != "classification":
        raise ValueError("calibration is for classification heads")
    return name


def _optional_block_codes(table: EmbeddingTable, n_splits: int) -> np.ndarray | None:
    if table.blocks is not None:
        _, inverse = np.unique(table.blocks, return_inverse=True)
        return inverse.astype(np.int64, copy=False)
    if table.coords is None:
        return None
    try:
        size = choose_block_size(table.coords, n_splits)
    except ValueError:
        return None
    return block_codes(table.coords, size)


def _metadata_int(metadata: dict[str, object], key: str, default: int) -> int:
    value = metadata.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    return int(value)


def _plain(value: object) -> object:
    if isinstance(value, np.generic):
        return value.item()
    return value


def _plain_float(value: float | None) -> float | None:
    if value is None:
        return None
    number = float(value)
    if np.isnan(number) or np.isinf(number):
        return None
    return number


def _unique(notes: list[str]) -> list[str]:
    seen: list[str] = []
    for note in notes:
        if note not in seen:
            seen.append(note)
    return seen
