"""Heads, calibration, metrics, and the fit/predict loop."""

import json
import pickle
import warnings

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning

from embed_head.calibration import ProbabilityCalibrator
from embed_head.metrics import brier_score, expected_calibration_error, roc_auc
from embed_head.probe import fit_probe, load_model, predict, save_model
from embed_head.schema import EmbeddingTable
from embed_head.synthetic import make_table


@pytest.mark.parametrize("head", ["linear", "logistic", "ridge", "mlp", "knn"])
def test_classification_heads_predict_known_labels(head: str) -> None:
    table = make_table(n=80, d=6, seed=4, flip=0.0, noise=0.2)
    params = {"hidden_layer_sizes": (8,), "max_iter": 40} if head == "mlp" else {}
    if head == "knn":
        params = {"n_neighbors": 3}
    result = fit_probe(
        table,
        head=head,
        cv="none",
        calibrate="none",
        head_params=params,
        seed=0,
    )
    predicted = result.model.predict(table.X)
    assert predicted.shape == (table.n_samples,)
    assert set(predicted.tolist()).issubset({0, 1})
    probabilities = result.model.predict_proba(table.X)
    assert probabilities.shape == (table.n_samples, 2)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-6)


@pytest.mark.parametrize("head", ["linear", "ridge", "mlp", "knn"])
def test_regression_heads_predict_finite_values(head: str) -> None:
    table = make_table(n=64, d=4, task="regression", seed=5, noise=0.2)
    params = {"hidden_layer_sizes": (8,), "max_iter": 80} if head == "mlp" else {}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        result = fit_probe(
            table,
            head=head,
            task="regression",
            cv="none",
            head_params=params,
            seed=0,
        )
    predicted = result.model.predict(table.X)
    assert predicted.shape == (table.n_samples,)
    assert np.isfinite(predicted).all()
    assert result.report.metrics_pooled["r2"] is not None


def test_string_labels_round_trip_through_metrics() -> None:
    generator = np.random.default_rng(0)
    n = 48
    coords = np.column_stack([np.linspace(0, 90, n), np.zeros(n)])
    embeddings = generator.normal(size=(n, 4))
    embeddings[:, 0] += np.where(np.arange(n) < n / 2, 2.0, -2.0)
    labels = np.array(["water" if i < n / 2 else "forest" for i in range(n)])
    table = EmbeddingTable(
        X=embeddings,
        y=labels,
        coords=coords,
        source="synthetic",
        metadata={"synthetic": True},
    )
    result = fit_probe(table, head="logistic", cv="none", calibrate="none", seed=0)
    assert result.report.metrics_pooled["accuracy"] > 0.9
    assert set(result.model.predict(embeddings).tolist()) == {"water", "forest"}


def test_logistic_head_rejects_regression() -> None:
    table = make_table(n=32, d=4, task="regression", seed=1)
    with pytest.raises(ValueError, match="classification only"):
        fit_probe(table, head="logistic", task="regression", cv="none")


def test_spatial_logistic_beats_chance() -> None:
    table = make_table(n=256, d=8, seed=0, flip=0.05, noise=0.3)
    result = fit_probe(
        table,
        head="logistic",
        cv="spatial-blocks",
        n_splits=4,
        block_size=250,
        calibrate="sigmoid",
        seed=0,
    )
    assert result.report.cv == "spatial-blocks"
    assert result.report.synthetic is True
    accuracy = result.report.metrics_pooled["accuracy"]
    assert accuracy is not None and accuracy > 0.75
    assert result.report.metrics_pooled["ece"] is not None
    assert result.model.calibrator is not None
    spatial = result.report.spatial_summary()
    assert spatial is not None
    assert spatial["n_blocks"] >= 4
    assert spatial["block_rule"] == "a test point never shares a block with a training point"
    assert "Spatial blocks" in result.report.to_markdown()


def test_spatial_ridge_regression_recovers_signal() -> None:
    table = make_table(n=256, d=8, task="regression", seed=2, noise=0.25)
    result = fit_probe(
        table,
        head="ridge",
        task="regression",
        cv="spatial-blocks",
        n_splits=4,
        block_size=250,
        seed=0,
    )
    r2 = result.report.metrics_pooled["r2"]
    assert r2 is not None and r2 > 0.5


def test_repeat_fits_match() -> None:
    table = make_table(n=100, d=5, task="regression", seed=7)
    first = fit_probe(table, head="ridge", task="regression", cv="spatial-blocks", n_splits=4, seed=1)
    second = fit_probe(table, head="ridge", task="regression", cv="spatial-blocks", n_splits=4, seed=1)
    np.testing.assert_allclose(first.model.predict(table.X), second.model.predict(table.X))


def test_knn_spatial_blocks_block_neighbor_leakage() -> None:
    generator = np.random.default_rng(0)
    n_side = 6
    points = 6
    block_label = generator.integers(0, 2, size=(n_side, n_side))
    coords = []
    labels = []
    for i in range(n_side):
        for j in range(n_side):
            local = generator.uniform(0.15, 0.85, size=(points, 2))
            coords.append(local + np.array([i, j]))
            labels.append(np.full(points, block_label[i, j]))
    table = EmbeddingTable(
        X=np.vstack(coords),
        y=np.concatenate(labels).astype(np.int64),
        coords=np.vstack(coords),
        source="synthetic",
        metadata={"synthetic": True},
    )
    common = dict(head="knn", calibrate="none", head_params={"n_neighbors": 3}, seed=0)
    spatial = fit_probe(table, cv="spatial-blocks", n_splits=5, block_size=1.0, **common)
    shuffled = fit_probe(table, cv="kfold", n_splits=5, **common)
    spatial_acc = spatial.report.metrics_pooled["accuracy"]
    shuffled_acc = shuffled.report.metrics_pooled["accuracy"]
    assert shuffled_acc is not None and shuffled_acc > 0.9
    assert spatial_acc is not None and spatial_acc < 0.7
    assert shuffled_acc - spatial_acc > 0.25


def test_platt_moves_overconfident_scores_toward_the_base_rate() -> None:
    scores = np.linspace(0.7, 0.95, 200)
    labels = np.zeros(200, dtype=np.int64)
    labels[150:] = 1
    proba = np.column_stack([1.0 - scores, scores])
    calibrator = ProbabilityCalibrator("sigmoid", seed=0)
    calibrator.fit(proba, labels, classes=np.array([0, 1]))
    calibrated = calibrator.transform(proba)
    np.testing.assert_allclose(calibrated.sum(axis=1), 1.0, atol=1e-6)
    assert calibrated[:, 1].mean() < scores.mean() - 0.2


def test_isotonic_probabilities_are_monotone() -> None:
    scores = np.linspace(0.05, 0.95, 80)
    labels = (scores > 0.4).astype(np.int64)
    proba = np.column_stack([1.0 - scores, scores])
    calibrator = ProbabilityCalibrator("isotonic", seed=0)
    calibrator.fit(proba, labels, classes=np.array([0, 1]))
    grid = np.linspace(0.05, 0.95, 20)
    transformed = calibrator.transform(np.column_stack([1.0 - grid, grid]))
    assert np.all(np.diff(transformed[:, 1]) >= -1e-8)


def test_ece_and_brier_have_known_values() -> None:
    labels = np.array([0, 1] * 5)
    proba = np.zeros((10, 2))
    for index, label in enumerate(labels):
        predicted = label if index < 5 else 1 - label
        proba[index, predicted] = 0.8
        proba[index, 1 - predicted] = 0.2
    classes = np.array([0, 1])
    assert expected_calibration_error(labels, proba, classes) == pytest.approx(0.3)
    perfect = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [1.0, 0.0]])
    assert brier_score(np.array([0, 1, 1, 0]), perfect, classes) == pytest.approx(0.0)
    assert roc_auc(np.array([1, 1, 1]), np.tile([0.2, 0.8], (3, 1)), classes) is None


def test_model_roundtrip_and_feature_checks(tmp_path) -> None:
    table = make_table(n=48, d=4, seed=9, flip=0.0)
    result = fit_probe(table, head="knn", cv="none", calibrate="none", head_params={"n_neighbors": 3})
    path = tmp_path / "model.npz"
    save_model(result.model, path)
    loaded = load_model(path)
    np.testing.assert_allclose(loaded.predict_proba(table.X), result.model.predict_proba(table.X))
    with pytest.raises(ValueError, match="features"):
        loaded.predict(table.X[:, :2])
    renamed = EmbeddingTable(X=table.X, y=table.y, feature_names=["a", "b", "c", "d"])
    mismatch = fit_probe(renamed, head="logistic", cv="none", calibrate="none")
    with pytest.raises(ValueError, match="feature names"):
        mismatch.model.predict(table.X, feature_names=["d", "c", "b", "a"])
    output = predict(table, loaded)
    assert output.prediction.shape == (table.n_samples,)
    archive = np.load(path, allow_pickle=False)
    try:
        assert "meta" in archive.files
        assert archive["meta"].dtype == np.uint8
    finally:
        archive.close()


@pytest.mark.parametrize(
    ("head", "task", "calibrate"),
    [
        ("logistic", "classification", "none"),
        ("logistic", "classification", "sigmoid"),
        ("logistic", "classification", "isotonic"),
        ("linear", "classification", "sigmoid"),
        ("ridge", "classification", "none"),
        ("ridge", "regression", "none"),
        ("linear", "regression", "none"),
        ("knn", "classification", "none"),
        ("mlp", "classification", "none"),
        ("mlp", "regression", "none"),
    ],
)
def test_weight_file_matches_the_fitted_probe(tmp_path, head: str, task: str, calibrate: str) -> None:
    table = make_table(n=48, d=4, seed=9, task=task, flip=0.0, noise=0.2)
    params: dict[str, object] = {}
    if head == "mlp":
        params = {"hidden_layer_sizes": (8,), "max_iter": 50}
    if head == "knn":
        params = {"n_neighbors": 3}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        result = fit_probe(
            table,
            head=head,
            task=task,
            cv="none",
            calibrate=calibrate,
            head_params=params,
            seed=0,
        )
    path = tmp_path / "model.npz"
    save_model(result.model, path)
    loaded = load_model(path)
    np.testing.assert_array_equal(loaded.predict(table.X), result.model.predict(table.X))
    if task == "classification":
        np.testing.assert_allclose(
            loaded.predict_proba(table.X),
            result.model.predict_proba(table.X),
            atol=1e-6,
        )


def test_string_labels_survive_the_weight_file(tmp_path) -> None:
    generator = np.random.default_rng(1)
    n = 40
    embeddings = generator.normal(size=(n, 3))
    embeddings[:, 0] += np.where(np.arange(n) < n / 2, 2.0, -2.0)
    labels = np.array(["water" if i < n / 2 else "forest" for i in range(n)])
    table = EmbeddingTable(X=embeddings, y=labels, metadata={"synthetic": True})
    result = fit_probe(table, head="logistic", cv="none", calibrate="sigmoid", seed=0)
    path = tmp_path / "model.npz"
    save_model(result.model, path)
    loaded = load_model(path)
    assert loaded.predict(embeddings).tolist() == result.model.predict(embeddings).tolist()


_PICKLE_EXECUTED = False


def _note_pickle_execution() -> object:
    global _PICKLE_EXECUTED
    _PICKLE_EXECUTED = True
    return _note_pickle_execution


def test_pickle_files_are_refused(tmp_path) -> None:
    global _PICKLE_EXECUTED
    _PICKLE_EXECUTED = False

    class _Evil:
        def __reduce__(self) -> tuple[object, tuple[object, ...]]:
            return (_note_pickle_execution, ())

    payload = pickle.dumps(_Evil())
    joblib_path = tmp_path / "model.joblib"
    joblib_path.write_bytes(payload)
    disguised = tmp_path / "model.npz"
    disguised.write_bytes(payload)
    with pytest.raises(ValueError, match="pickle"):
        load_model(joblib_path)
    with pytest.raises(ValueError, match="could not read"):
        load_model(disguised)
    assert _PICKLE_EXECUTED is False

    table = make_table(n=32, d=4, seed=2)
    result = fit_probe(table, head="logistic", cv="none", calibrate="none")
    with pytest.raises(ValueError, match="pickle"):
        save_model(result.model, tmp_path / "out.joblib")


def test_loader_passes_allow_pickle_false(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    table = make_table(n=32, d=4, seed=3)
    result = fit_probe(table, head="ridge", cv="none", calibrate="none")
    path = tmp_path / "model.npz"
    save_model(result.model, path)
    real = np.load
    seen: dict[str, object] = {}

    def _wrapped(*args: object, **kwargs: object) -> object:
        seen["allow_pickle"] = kwargs.get("allow_pickle", "missing")
        return real(*args, **kwargs)

    monkeypatch.setattr("embed_head.serialize.np.load", _wrapped)
    load_model(path)
    assert seen["allow_pickle"] is False


def test_newer_weight_format_is_rejected(tmp_path) -> None:
    meta = {"format": "embed-head.probe", "format_version": 99}
    raw = np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8).copy()
    path = tmp_path / "future.npz"
    np.savez(path, meta=raw)
    with pytest.raises(ValueError, match="format version"):
        load_model(path)


def test_alphaearth_attribution_and_unknown_source() -> None:
    table = make_table(n=40, d=4, seed=3, source="alphaearth")
    result = fit_probe(table, head="logistic", cv="none", calibrate="none")
    text = result.report.to_markdown()
    assert (
        "The AlphaEarth Foundations Satellite Embedding dataset is produced "
        "by Google and Google DeepMind."
    ) in text
    assert any("64-dimensional" in note for note in result.report.warnings)
    unknown = make_table(n=40, d=4, seed=3, source="field-sensor")
    warned = fit_probe(unknown, head="logistic", cv="none", calibrate="none")
    assert any("no licence recorded" in note for note in warned.report.warnings)


def test_report_json_uses_null_for_missing_metrics() -> None:
    table = make_table(n=36, d=4, seed=1)
    result = fit_probe(table, head="logistic", cv="kfold", n_splits=3, calibrate="none")
    payload = result.report.to_dict()
    assert payload["cv"] == "kfold"
    assert payload["spatial"] is None
    assert "accuracy" in payload["metrics_pooled"]
    text = result.report.to_markdown()
    assert text.startswith("# embed-head report")
    assert "Shuffled folds" in text
