"""Versioned ``.npz`` persistence for fitted probes.

The archive holds numeric arrays plus one JSON object (``meta``). Nothing in
the file is unpickled. ``np.load(..., allow_pickle=False)`` is the only reader.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.lib.npyio import NpzFile
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge, RidgeClassifier
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelBinarizer, StandardScaler

from embed_head._exhaustive import exhaustive
from embed_head._version import __version__
from embed_head.calibration import ProbabilityCalibrator
from embed_head.heads import HEAD_NAMES
from embed_head.model import ProbeModel

FORMAT = "embed-head.probe"
FORMAT_VERSION = 1
_PICKLE_SUFFIXES = {".joblib", ".pkl", ".pickle"}
_LINEAR_HEADS = {"linear", "logistic", "ridge"}


def save_model(model: ProbeModel, path: str | Path) -> None:
    """Write ``model`` as a versioned ``.npz`` weight file."""
    file = Path(path)
    if file.suffix.lower() in _PICKLE_SUFFIXES:
        raise ValueError(
            "refusing to write a pickle. Pass a .npz path. "
            "embed-head stores probe weights and JSON metadata."
        )
    meta, arrays = _export(model)
    blob = json.dumps(meta, separators=(",", ":"), allow_nan=False).encode("utf-8")
    arrays["meta"] = np.frombuffer(blob, dtype=np.uint8).copy()
    # NumPy's stub types **kwargs as bool. The values are arrays.
    np.savez_compressed(file, **arrays)  # type: ignore[arg-type]


def load_model(path: str | Path) -> ProbeModel:
    """Load a model written by :func:`save_model`."""
    file = Path(path)
    if not file.is_file():
        raise ValueError(f"file not found: {file}")
    if file.suffix.lower() in _PICKLE_SUFFIXES:
        raise ValueError(
            "refusing to load a pickle. embed-head reads .npz weight files "
            "written by save_model."
        )
    try:
        archive = np.load(file, allow_pickle=False)
    except (OSError, ValueError) as exc:
        raise ValueError(f"could not read model {file}") from exc
    try:
        return _import(file, archive)
    finally:
        archive.close()


def _export(model: ProbeModel) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    head = model.head
    if head not in HEAD_NAMES:
        exhaustive(head)
    meta: dict[str, Any] = {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "embed_head_version": __version__,
        "head": head,
        "task": model.task,
        "n_features": int(model.n_features_),
        "source": model.source,
        "feature_names": None if model.feature_names is None else list(model.feature_names),
        "classes": _class_list(model.classes_),
        "metadata": _json_object(model.metadata),
        "calibrator": _export_calibrator(model.calibrator),
    }
    arrays: dict[str, np.ndarray] = {}
    meta.update(_export_scaler(model.pipeline, arrays))
    estimator = model.pipeline.named_steps["head"]
    if head in _LINEAR_HEADS:
        meta["estimator"] = {"family": "linear"}
        arrays["coef"] = np.asarray(estimator.coef_, dtype=np.float64)
        arrays["intercept"] = np.asarray(estimator.intercept_, dtype=np.float64)
    elif head == "mlp":
        meta["estimator"] = _export_mlp(estimator, arrays)
    elif head == "knn":
        meta["estimator"] = _export_knn(model.task, estimator, arrays)
    else:
        exhaustive(head)
    return meta, arrays


def _export_scaler(pipeline: Pipeline, arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    if "scaler" not in pipeline.named_steps:
        return {"scaled": False}
    scaler = pipeline.named_steps["scaler"]
    if not isinstance(scaler, StandardScaler):
        raise ValueError("only StandardScaler can be stored in a weight file")
    arrays["scaler_mean"] = np.asarray(scaler.mean_, dtype=np.float64)
    arrays["scaler_scale"] = np.asarray(scaler.scale_, dtype=np.float64)
    arrays["scaler_var"] = np.asarray(scaler.var_, dtype=np.float64)
    seen = int(np.asarray(scaler.n_samples_seen_).reshape(-1)[0])
    return {"scaled": True, "scaler_n_samples_seen": seen}


def _export_mlp(estimator: Any, arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    coefs = [np.asarray(coef, dtype=np.float64) for coef in estimator.coefs_]
    intercepts = [np.asarray(bias, dtype=np.float64) for bias in estimator.intercepts_]
    for index, (coef, bias) in enumerate(zip(coefs, intercepts, strict=True)):
        arrays[f"mlp_coef_{index}"] = coef
        arrays[f"mlp_intercept_{index}"] = bias
    hidden = estimator.hidden_layer_sizes
    if isinstance(hidden, int):
        hidden_list = [int(hidden)]
    else:
        hidden_list = [int(size) for size in hidden]
    return {
        "family": "mlp",
        "activation": str(estimator.activation),
        "out_activation": str(estimator.out_activation_),
        "n_layers": int(estimator.n_layers_),
        "n_outputs": int(estimator.n_outputs_),
        "hidden_layer_sizes": hidden_list,
        "n_coefs": len(coefs),
    }


def _export_knn(task: str, estimator: Any, arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    weights = estimator.weights
    metric = estimator.metric
    if not isinstance(weights, str) or not isinstance(metric, str):
        raise ValueError(
            "k-NN weights and metric must be strings. Callable metrics are not stored."
        )
    arrays["knn_X"] = np.asarray(estimator._fit_X, dtype=np.float64)
    spec: dict[str, Any] = {
        "family": "knn",
        "n_neighbors": int(estimator.n_neighbors),
        "weights": weights,
        "metric": metric,
    }
    if task == "classification":
        codes = np.asarray(estimator._y)
        if not np.issubdtype(codes.dtype, np.integer):
            raise ValueError("k-NN classification codes are not integers")
        arrays["knn_codes"] = codes.astype(np.int64, copy=False)
        spec["target"] = "codes"
    elif task == "regression":
        arrays["knn_y"] = np.asarray(estimator._y, dtype=np.float64)
        spec["target"] = "values"
    else:
        raise ValueError("model task must be classification or regression")
    return spec


def _export_calibrator(calibrator: ProbabilityCalibrator | None) -> dict[str, Any] | None:
    if calibrator is None:
        return None
    if calibrator.classes_ is None:
        raise ValueError("calibrator has not been fit")
    models: list[dict[str, Any] | None] = []
    if calibrator.method == "sigmoid":
        for model in calibrator._models:
            if model is None:
                models.append(None)
                continue
            coef = np.asarray(model.coef_, dtype=np.float64).reshape(-1)
            intercept = np.asarray(model.intercept_, dtype=np.float64).reshape(-1)
            models.append({"coef": float(coef[0]), "intercept": float(intercept[0])})
    elif calibrator.method == "isotonic":
        for model in calibrator._models:
            if model is None:
                models.append(None)
                continue
            x_thresholds = np.asarray(model.X_thresholds_, dtype=np.float64)
            y_thresholds = np.asarray(model.y_thresholds_, dtype=np.float64)
            models.append(
                {
                    "x": x_thresholds.tolist(),
                    "y": y_thresholds.tolist(),
                    "x_min": float(model.X_min_),
                    "x_max": float(model.X_max_),
                }
            )
    else:
        exhaustive(calibrator.method)
    return {
        "method": calibrator.method,
        "seed": int(calibrator.seed),
        "classes": _class_list(calibrator.classes_),
        "models": models,
    }


def _import(path: Path, archive: NpzFile) -> ProbeModel:
    if "meta" not in archive.files:
        raise ValueError(f"file is not an embed-head model: {path}")
    try:
        meta = json.loads(np.asarray(archive["meta"], dtype=np.uint8).tobytes().decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"model metadata is not JSON: {path}") from exc
    if not isinstance(meta, dict):
        raise ValueError(f"model metadata is not an object: {path}")
    if meta.get("format") != FORMAT:
        raise ValueError(f"file is not an embed-head model: {path}")
    version = meta.get("format_version")
    if version != FORMAT_VERSION:
        raise ValueError(
            f"model format version {version!r} is not supported by embed-head {__version__}"
        )
    head = meta.get("head")
    task = meta.get("task")
    if head not in HEAD_NAMES:
        raise ValueError(f"model head {head!r} is not supported")
    if task not in {"classification", "regression"}:
        raise ValueError("model task must be classification or regression")
    n_features = int(meta["n_features"])
    classes = _classes_array(meta.get("classes"))
    if task == "classification" and classes is None:
        raise ValueError("classification model is missing classes")
    estimator_spec = meta.get("estimator")
    if not isinstance(estimator_spec, dict):
        raise ValueError("model file is missing the estimator record")
    family = estimator_spec.get("family")
    expected = "mlp" if head == "mlp" else "knn" if head == "knn" else "linear"
    if family != expected:
        raise ValueError("model head does not match the stored estimator")
    try:
        estimator = _restore_estimator(head, task, n_features, classes, estimator_spec, archive)
        scaler = _restore_scaler(meta, n_features, archive)
    except (KeyError, ValueError, IndexError) as exc:
        raise ValueError(f"model file is incomplete or inconsistent: {path}") from exc
    steps: list[tuple[str, Any]] = []
    if scaler is not None:
        steps.append(("scaler", scaler))
    steps.append(("head", estimator))
    feature_names = meta.get("feature_names")
    names = None if feature_names is None else [str(name) for name in feature_names]
    metadata = meta.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}
    return ProbeModel(
        head=str(head),
        task=str(task),
        pipeline=Pipeline(steps),
        classes_=classes,
        calibrator=_restore_calibrator(meta.get("calibrator")),
        n_features_=n_features,
        source=None if meta.get("source") is None else str(meta["source"]),
        feature_names=names,
        metadata={str(key): value for key, value in metadata.items()},
    )


def _restore_estimator(
    head: str,
    task: str,
    n_features: int,
    classes: np.ndarray | None,
    spec: dict[str, Any],
    archive: NpzFile,
) -> Any:
    if head in _LINEAR_HEADS:
        return _restore_linear(head, task, n_features, classes, archive)
    if head == "mlp":
        return _restore_mlp(task, n_features, classes, spec, archive)
    if head == "knn":
        return _restore_knn(task, classes, spec, archive)
    exhaustive(head)


def _restore_linear(
    head: str,
    task: str,
    n_features: int,
    classes: np.ndarray | None,
    archive: NpzFile,
) -> Any:
    coef = _array(archive, "coef")
    intercept = _array(archive, "intercept")
    if head == "logistic" or (head == "linear" and task == "classification"):
        estimator: Any = LogisticRegression()
    elif head == "linear" and task == "regression":
        estimator = LinearRegression()
    elif head == "ridge" and task == "classification":
        estimator = RidgeClassifier()
    elif head == "ridge" and task == "regression":
        estimator = Ridge()
    else:
        exhaustive(head)
    estimator.coef_ = coef
    estimator.intercept_ = intercept
    estimator.n_features_in_ = n_features
    if task == "classification":
        estimator.classes_ = classes
    if isinstance(estimator, RidgeClassifier):
        binarizer = LabelBinarizer(pos_label=1, neg_label=-1)
        binarizer.fit(classes)
        estimator._label_binarizer = binarizer
    return estimator


def _restore_mlp(
    task: str,
    n_features: int,
    classes: np.ndarray | None,
    spec: dict[str, Any],
    archive: NpzFile,
) -> Any:
    hidden = tuple(int(size) for size in spec["hidden_layer_sizes"])
    if task == "classification":
        estimator: Any = MLPClassifier(hidden_layer_sizes=hidden, activation=str(spec["activation"]))
    elif task == "regression":
        estimator = MLPRegressor(hidden_layer_sizes=hidden, activation=str(spec["activation"]))
    else:
        raise ValueError("model task must be classification or regression")
    n_coefs = int(spec["n_coefs"])
    estimator.coefs_ = [_array(archive, f"mlp_coef_{index}") for index in range(n_coefs)]
    estimator.intercepts_ = [_array(archive, f"mlp_intercept_{index}") for index in range(n_coefs)]
    estimator.n_layers_ = int(spec["n_layers"])
    estimator.n_outputs_ = int(spec["n_outputs"])
    estimator.out_activation_ = str(spec["out_activation"])
    estimator.n_features_in_ = n_features
    if task == "classification":
        estimator.classes_ = classes
        binarizer = LabelBinarizer()
        binarizer.fit(classes)
        estimator._label_binarizer = binarizer
    return estimator


def _restore_knn(
    task: str,
    classes: np.ndarray | None,
    spec: dict[str, Any],
    archive: NpzFile,
) -> Any:
    neighbors = int(spec["n_neighbors"])
    weights = str(spec["weights"])
    metric = str(spec["metric"])
    train_x = _array(archive, "knn_X")
    if task == "classification":
        if classes is None:
            raise ValueError("classification model is missing classes")
        codes = _array(archive, "knn_codes", dtype=np.int64)
        labels = np.asarray(classes)[codes]
        estimator: Any = KNeighborsClassifier(
            n_neighbors=neighbors, weights=weights, metric=metric
        )
        estimator.fit(train_x, labels)
        return estimator
    if task == "regression":
        train_y = _array(archive, "knn_y")
        estimator = KNeighborsRegressor(n_neighbors=neighbors, weights=weights, metric=metric)
        estimator.fit(train_x, train_y)
        return estimator
    raise ValueError("model task must be classification or regression")


def _restore_scaler(meta: dict[str, Any], n_features: int, archive: NpzFile) -> StandardScaler | None:
    if not meta.get("scaled"):
        return None
    scaler = StandardScaler()
    scaler.mean_ = _array(archive, "scaler_mean")
    scaler.scale_ = _array(archive, "scaler_scale")
    scaler.var_ = _array(archive, "scaler_var")
    scaler.n_features_in_ = n_features
    scaler.n_samples_seen_ = int(meta["scaler_n_samples_seen"])
    return scaler


def _restore_calibrator(payload: object) -> ProbabilityCalibrator | None:
    if payload is None:
        return None
    if not isinstance(payload, dict):
        raise ValueError("calibrator record is not an object")
    method = payload.get("method")
    if method not in {"sigmoid", "isotonic"}:
        raise ValueError("calibration method must be sigmoid or isotonic")
    calibrator = ProbabilityCalibrator(str(method), seed=int(payload.get("seed", 0)))
    calibrator.classes_ = _classes_array(payload.get("classes"))
    models = payload.get("models")
    if not isinstance(models, list):
        raise ValueError("calibrator record is missing models")
    restored: list[Any] = []
    for model in models:
        if model is None:
            restored.append(None)
            continue
        if not isinstance(model, dict):
            raise ValueError("calibrator model is not an object")
        if method == "sigmoid":
            restored.append(_restore_sigmoid(model))
        else:
            restored.append(_restore_isotonic(model))
    calibrator._models = restored
    return calibrator


def _restore_sigmoid(model: dict[str, Any]) -> LogisticRegression:
    estimator = LogisticRegression()
    estimator.coef_ = np.array([[float(model["coef"])]], dtype=np.float64)
    estimator.intercept_ = np.array([float(model["intercept"])], dtype=np.float64)
    estimator.classes_ = np.array([0, 1], dtype=np.int64)
    estimator.n_features_in_ = 1
    return estimator


def _restore_isotonic(model: dict[str, Any]) -> IsotonicRegression:
    estimator = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    x_thresholds = np.asarray(model["x"], dtype=np.float64)
    y_thresholds = np.asarray(model["y"], dtype=np.float64)
    estimator.X_thresholds_ = x_thresholds
    estimator.y_thresholds_ = y_thresholds
    estimator.X_min_ = float(model["x_min"])
    estimator.X_max_ = float(model["x_max"])
    estimator.increasing_ = True
    estimator._build_f(x_thresholds, y_thresholds)
    return estimator


def _array(archive: NpzFile, key: str, *, dtype: type[Any] | None = np.float64) -> np.ndarray:
    if key not in archive.files:
        raise ValueError(f"model file is missing {key}")
    if dtype is None:
        return np.array(archive[key], copy=True)
    return np.array(archive[key], dtype=dtype, copy=True)


def _class_list(classes: np.ndarray | None) -> list[object] | None:
    if classes is None:
        return None
    return [_plain(value) for value in np.asarray(classes).tolist()]


def _classes_array(values: object) -> np.ndarray | None:
    if values is None:
        return None
    if not isinstance(values, list):
        raise ValueError("classes must be a list")
    if all(isinstance(value, bool) for value in values):
        return np.asarray(values, dtype=bool)
    if all(isinstance(value, int) and not isinstance(value, bool) for value in values):
        return np.asarray(values, dtype=np.int64)
    if all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in values):
        return np.asarray(values, dtype=np.float64)
    if all(isinstance(value, str) for value in values):
        return np.asarray(values)
    return np.asarray(values, dtype=object)


def _plain(value: object) -> object:
    if isinstance(value, np.generic):
        return value.item()
    return value


def _json_object(value: dict[str, object]) -> dict[str, object]:
    return {str(key): _json_value(item) for key, item in value.items()}


def _json_value(value: object) -> object:
    if isinstance(value, bool) or value is None or isinstance(value, (str, int, float)):
        if isinstance(value, float) and not np.isfinite(value):
            raise ValueError("model metadata contains a non-finite number")
        return value
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    raise ValueError(f"model metadata value of type {type(value).__name__} is not JSON")
